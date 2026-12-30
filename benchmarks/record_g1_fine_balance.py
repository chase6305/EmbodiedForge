"""Replay measured wrist updates and an audited shot for the G1 balance film.

The native contact solver runs on each saved training pulse. The two ONNX
rollouts on the physical court start from reset. In both cases the force
under a frame belongs to that incoming state, before its integration step.
"""

import json
from dataclasses import dataclass

import audit_g1_fine_balance as court
import compare_g1_fine_balance as paired
import g1_fine_balance as stance
import g1_substep_release as release
import numpy as np
from g1_lift_storage import bundle_identity, verify_samples

from embodiedforge.basketball.contact_tangent import ContactPrograms, ContactTangent
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import Spot, place
from embodiedforge.basketball.replay import actuator_demand
from embodiedforge.runtime.hashing import file_sha256


@dataclass(frozen=True)
class Trace:
    poses: np.ndarray
    pair: np.ndarray
    feet: np.ndarray
    demand: np.ndarray
    report: dict

    def __post_init__(self):
        n = len(self.demand)
        if (
            not n
            or self.poses.shape != (n + 1, 43)
            or self.demand.shape != (n, 29)
            or self.pair.shape != (n, 2)
            or self.feet.shape != (n, 2)
            or not all(
                np.isfinite(a).all()
                for a in (self.poses, self.pair, self.feet, self.demand)
            )
            or np.any(self.pair < 0)
            or np.any(self.feet < 0)
            or np.any(self.demand < 0)
        ):
            raise ValueError("Invalid native force or pose history")


@dataclass(frozen=True)
class Example:
    stage: str
    factor: int
    spot: Spot
    radius: float
    start_ms: float
    trials: tuple
    identifiers: dict

    @property
    def ms(self):
        return 2 / self.factor

    def time(self, index):
        return self.start_ms + index * self.ms


def snapshot(folder, stage, actors, rows, programs):
    """Start with the largest pre-clipping request in that training set."""
    history = folder / "history" / stage
    scores = (
        folder / "reproduction/scores" / ("stance" if stage == "first" else "first")
    )
    desc = paired.load(scores / "run.json")
    verify_samples(scores / "peaks.npy", desc["peaks"])
    peaks = np.load(scores / "peaks.npy", allow_pickle=False)
    choices = []
    for i, key, slots in paired.load(history / "samples.json")["rows"]:
        if key != desc["cases"][i] or list(rows[i][0]) != key or key[2] != "train":
            raise ValueError("Unmatched training profile")
        choices.extend((abs(peaks[i, j, 0]), i, j) for j in slots)
    _, i, j = max(choices)
    key, group = rows[i]
    factor = key[-1]
    row = group[j]
    x, y = row["target"]
    spot = Spot("training", np.hypot(x, y), 0.0, np.degrees(np.arctan2(y, x)))
    source = folder / "deploy/court.xml"
    old, new = actors
    data = group[[j]]
    a = release.Release(source, old, data, np.ones(1), factor, programs)
    sim = a.sim
    pad = ContactTangent(sim, friction=True, compact=True, programs=programs)
    # The stance fit updated only the six leg drives. They did not change
    # between the two wrist passes. Read those exact float32 targets from
    # the tested policy and keep the original ONNX upper body.
    base = a.commands[0].astype(np.float64)
    after = release.commands(new, data)[0]
    base[:, :12] = after[:, :12]
    final_wave = np.load(folder / "history/second/pulses.npy", allow_pickle=False)[-1]
    stance.verify_change(base[None], after[None], final_wave)
    steps = paired.load(history / "history.json")["history"]
    pulses = np.load(history / "pulses.npy", allow_pickle=False)
    motions = []
    for index, (wave, entry) in enumerate(zip(pulses, steps, strict=True)):
        release.validate_pulse(wave)
        if entry.get("update", 0) != index:
            raise ValueError("Incorrect update order")
        command = (base + wave).repeat(factor, axis=0)
        tr = sim.forward(row["state"][1:], command)
        c = pad.measure(tr)
        u = (
            abs(actuator_demand(sim.model, tr.states, command))
            / sim.model.actuator_forcerange[:, 1]
        )
        if u.max() > entry["max_demand"] + 1e-8:
            raise ArithmeticError("The comparison exceeds recorded peak demand")
        if index == 0:
            np.testing.assert_allclose(u.max(), entry["max_demand"], atol=1e-8, rtol=0)
        poses = np.stack([place(q[:43], spot) for q in tr.states])
        motions.append(Trace(poses, c.tip_normal_n[:, 1, :2], c.foot_n, u, entry))
    return Example(
        stage,
        factor,
        spot,
        float(sim.model.geom("ball").size[0]),
        float(row["state"][0]) * 1000,
        tuple(motions),
        dict(profile=i, case=key, slot=j),
    )


def physical(parent, folder, manifest, actors):
    """Repeat the first matched boundary case with two left-foot unloads."""
    series = "comparison"
    before = paired.previous(parent, actors[0], series, manifest)
    after = paired.recorded(folder, manifest, series)
    key = "4"

    def sample():
        for a, b in zip(before, after, strict=True):
            if any(a[k] != b[k] for k in ("trial", "label", "index")):
                raise ValueError("Reordered deployment comparison")
            left, right = [z["factors"][key] for z in (a, b)]
            if len(left["settle"]["unload"]) >= 2 and not right["settle"]["unload"]:
                return a, b
        raise ValueError("No matching support example")

    records = sample()
    spot, cfg = court.audit.parameters(records[0]["trial"])

    def with_rest(m, d, issued, delay, substeps, track):
        return track, court.hold(m, d, issued, delay, substeps, track)

    motions = []
    for actor, s in zip(actors, records, strict=True):
        result, (trace, rest) = court.audit.shoot(
            actor, s["trial"], int(key), record=True, continuation=with_rest
        )
        if actor is actors[0]:
            rest = dict(label=s["label"], index=s["index"], **rest)
        if dict(shot=result, settle=rest) != s["factors"][key]:
            raise ValueError("Unmatched physical shot")
        # Native distal sensors use middle, index, ring. ContactTangent
        # above uses index, middle, ring. Use index, middle in the film.
        motions.append(
            Trace(
                trace.states[:, :43],
                trace.distal_n[:, 1][:, [1, 0]],
                trace.feet,
                trace.demand,
                result,
            )
        )
    sample_id = {k: records[0][k] for k in ("label", "index", "trial")}
    return Example(
        "court", int(key), spot, float(cfg["radius"]), 0.0, tuple(motions), sample_id
    )


def collect(finger):
    parent = finger / "finer"
    folder = finger / "balance"
    frozen = folder / "frozen.json"
    config = json.loads(frozen.read_bytes())
    if (
        config["parent"] != file_sha256(parent / "frozen.json")
        or config["deploy"] != bundle_identity(folder / "deploy")
        or config["teacher"] != bundle_identity(parent / "deploy")
    ):
        raise ValueError("Different policy or checkpoint")
    for key, digest in config["history"].items():
        verify_samples(folder / "history" / key, digest)
    actors = tuple(Deployment(p / "deploy") for p in (parent, folder))
    rows = stance.launch_data(parent)
    programs = ContactPrograms()
    first, second = (
        snapshot(folder, k, actors, rows, programs) for k in ("first", "second")
    )
    pair = physical(parent, folder, config, actors)
    return (first, second, pair), file_sha256(frozen)
