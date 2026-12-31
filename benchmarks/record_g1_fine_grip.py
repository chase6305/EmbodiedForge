"""Collect native-clock training and court data for the G1 clearance film.

Incoming poses and loads share one solver index. The training clip replays
each saved update on the measured optimization window. Every other clip
uses a deployed ONNX controller on a continuous physical court trajectory.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N, longest_ms
from embodiedforge.basketball.hand_geometry import TIPS
from embodiedforge.basketball.motion import Spot, place
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


@dataclass(frozen=True)
class Capture:
    poses: np.ndarray
    load: np.ndarray
    summary: dict
    factor: int
    trial: dict
    start_ms: float
    details: dict

    def __post_init__(self):
        n = len(self.poses)
        if (
            self.factor not in (2, 4)
            or self.poses.shape != (n, 43)
            or self.load.shape[:2] != (n, 2)
            or self.load.shape[-1] not in (3, 5)
            or not np.isfinite(self.poses).all()
            or not np.isfinite(self.load).all()
            or (self.load < 0).any()
        ):
            raise ValueError("Invalid native pose and force series")

    @property
    def spot(self):
        return Spot(**self.trial["spot"])

    @property
    def radius(self):
        return self.trial["radius"]

    @property
    def ms(self):
        return 2 / self.factor

    def time(self, index):
        return self.start_ms + index * self.ms

    def at(self, tick):
        """Map the motor tick to the incoming pose on the original queue."""
        return round((2 * (tick + self.trial["delay"]) - self.start_ms) / self.ms)


def training_clips(folder, keys, index=0):
    import audit_g1_fine_grip_surface as surface
    import audit_g1_substeps as court
    import g1_fine_grip_apg as apg
    import g1_fine_grip_cases as cases
    import g1_fine_grip_recipe as recipe
    import g1_fine_grip_training as training

    from embodiedforge.basketball.contact_tangent import ContactPrograms
    from embodiedforge.basketball.wrist_clearance import CARRY_START, CARRY_STOP

    # Stage two of the support fit is independent of this first pass.
    inputs = folder / "inputs"
    source = folder / "deploy/court.xml"
    data = cases.read(inputs / "carry.json")["cases"]
    a, b = training.indices(data, keys)
    i, j = int(a[index]), int(b[index])
    key = keys[i]
    trial = surface.condition(key, j)
    spot, _ = court.parameters(trial)
    tag = dict(index=i, slot=j, case=key)
    with np.load(inputs / "carry.npz", allow_pickle=False) as z:
        state = {k: v[index] for k, v in z.items()}
    row = state["launch"]
    np.testing.assert_allclose(spot.target, row["target"], rtol=0.0, atol=1e-12)
    if row["lag"] != trial["delay"] or state["factor"] != key[-1]:
        raise ValueError("Different APG motor delay or solver")
    world = apg.Pickup(source, state, ContactPrograms(), None)
    f = world.factor
    sim = world.sim
    start = 1000 * state["state"][0]
    if abs(start - (CARRY_START + trial["delay"]) * 2) > 1.0e-7:
        raise ValueError("Shifted pickup window")
    np.testing.assert_allclose(
        sim.model.geom("ball").size[0], trial["radius"], rtol=0.0, atol=1e-12
    )
    history = folder / "history"
    reports = cases.read(history / "carry/history.json")["history"]
    groups = []
    for k, (wave, record) in enumerate(
        zip(recipe.pulses(history, "carry"), reports, strict=True)
    ):
        if wave.shape != (CARRY_STOP - CARRY_START, 29) or wave[:, :15].any():
            raise ValueError("Invalid finger support waveform")
        path = sim.forward(world.x, (world.ctrl + wave).repeat(f, axis=0))
        force = world.pad.measure(path).tip_normal_n
        if k == 0:
            np.testing.assert_allclose(
                force, state["tips"][: len(force)], rtol=1.0e-6, atol=1.0e-6
            )
        weak = force.min(axis=(1, 2))
        floors = np.lib.stride_tricks.sliding_window_view(weak, 75 * f).min(1)
        if floors.max() < record["min_six"] - 1.0e-5:
            raise ArithmeticError("Subwindow does not match the training record")
        poses = np.stack([place(v[:43], spot) for v in path.states[:-1]])
        meta = dict(
            **tag,
            stage="carry",
            update=k,
            loss=record["loss"],
            weak=record["weak"],
            size=len(a),
            six_longest_ms=float(longest_ms(weak > THRESHOLD_N) / f),
            six_n=float(floors.max()),
        )
        # The movie always uses the order of the physical court.
        normal = force[..., [SUPPORT.index(name) for name in list(TIPS)[:3]]]
        groups.append(Capture(poses, normal, meta, f, trial, float(start), {}))
    return groups


def physical(actor, trial, f, asset, meshes, tag):
    import audit_g1_fine_grip_surface as surface
    import g1_wrist_mesh as wrist

    result, trace = surface.shot(actor, trial, f)
    proximal = {}
    rows, closest = asset.measure(
        trace, f, radius=trial["radius"], distances_mm=proximal
    )
    stop = int(trace.release)
    centers = wrist.from_poses(asset.m, trace.states[:stop])
    for side, mesh in enumerate(meshes):
        values, _ = mesh.nearest(centers[None, :, side], trial["radius"], full=True)
        proximal[SIDES[side] + "_shell"] = values[0]
    points = np.full((stop, 2, len(TIPS), 2), np.nan)
    t = np.rint(rows[:, 0] * f / 2).astype(int)
    i, j = rows[:, 1].astype(int), rows[:, 2].astype(int)
    np.testing.assert_array_equal(trace.distal_n[t, i, j], rows[:, 3])
    points[t, i, j] = rows[:, 4:]
    item = dict(
        **tag,
        release=stop,
        closest_mm=closest,
        shot=result,
        shell_mm={side: float(proximal[side + "_shell"].min()) for side in SIDES},
    )
    return Capture(
        trace.states[:-1, :43],
        trace.distal_n,
        item,
        f,
        trial,
        0.0,
        dict(
            **proximal,
            points=points,
            regions=trace.regions,
            demand=trace.demand.max(axis=1),
        ),
    )


def collect(finger, folder, *, g1=None):
    import audit_g1_fine_grip_surface as surface
    import g1_fine_grip_cases as cases
    import g1_wrist_mesh as wrist
    from fit_g1_fine_contact import hashes
    from g1_lift_storage import bundle_identity

    from embodiedforge.basketball.deploy import Deployment

    previous = finger / "balance"
    cfg = cases.read(folder / "frozen.json")
    if (
        file_sha256(previous / "frozen.json") != cfg["parent"]
        or bundle_identity(previous / "deploy") != cfg["teacher"]
        or bundle_identity(folder / "deploy") != cfg["deploy"]
        or hashes(folder / "history") != cfg["history"]
        or hashes(folder / "inputs") != cfg["inputs"]
    ):
        raise ValueError("Changed pressure experiment")
    keys = cases.schedule(finger / "finer", "development")
    actors = [Deployment(p / "deploy") for p in (previous, folder)]
    asset = surface.Surfaces(actors[-1].model(), g1)
    meshes = [wrist.Wrist(asset.m, s) for s in SIDES]
    clips = {"carry": training_clips(folder, keys)}
    for name, i, j in (
        ("hold", 7, 8),
        ("wrist", 1465, 8),
        ("shoot", 1339, 13),
        ("guide", 657, 8),
        ("rim", 1345, 25),
    ):
        key = keys[i]
        trial = surface.condition(key, j)
        tag = dict(index=i, case=key, slot=j)
        clips[name] = [
            physical(
                actor, trial, key[-1], asset, meshes, dict(**tag, controller=label)
            )
            for actor, label in zip(actors, ("balance", "clearance"), strict=True)
        ]
        print(name, [v.summary["shot"]["swish"] for v in clips[name]], flush=True)
    doc = cases.read(folder / "surface/nominal/run.json")
    if doc["frozen"] != file_sha256(folder / "frozen.json"):
        raise ValueError("Wrong mesh audit")
    entry = min(
        (x for x in doc["records"] if x["factor"] == 4),
        key=lambda x: (
            abs(x["trial"]["spot"]["distance"] - 2.6)
            + abs(x["trial"]["spot"]["angle"]) * 0.01
        ),
    )
    clip = physical(
        actors[-1], entry["trial"], 4, asset, meshes, dict(controller="clearance")
    )
    if (
        clip.summary["shot"] != entry["shot"]
        or clip.summary["closest_mm"] != entry["closest_mm"]
    ):
        raise ArithmeticError("The filmed shot differs from its audit")
    clips["nominal"] = [clip]
    return clips


def save(finger, output, *, model=None, g1=None):
    folder = finger / "clearance" if model is None else model
    sha = file_sha256(folder / "frozen.json")
    clips = collect(finger, folder, g1=g1)
    output.mkdir(exist_ok=False, parents=True)
    groups = {}
    for key, items in clips.items():
        rows = []
        for i, c in enumerate(items):
            p = output / f"{key}-{i}.npz"
            np.savez_compressed(p, poses=c.poses, load=c.load, **c.details)
            rows.append(
                dict(
                    summary=c.summary,
                    factor=c.factor,
                    start_ms=c.start_ms,
                    trial=c.trial,
                    sha256=file_sha256(p),
                )
            )
        groups[key] = rows
    if file_sha256(folder / "frozen.json") != sha:
        raise ValueError("Changed model during recording")
    write_json(
        output / "run.json",
        dict(
            kind="g1-fine-grip-recording",
            simulation_only=True,
            frozen=sha,
            parts=list(TIPS),
            sides=list(SIDES),
            clips=groups,
        ),
    )


def load(folder):
    doc = json.loads((folder / "run.json").read_bytes())
    if (
        doc.get("kind") != "g1-fine-grip-recording"
        or doc.get("simulation_only") is not True
        or doc.get("parts") != list(TIPS)
        or doc.get("sides") != list(SIDES)
    ):
        raise ValueError("Not a verified native recording")
    clips = {}
    for key, rows in doc["clips"].items():
        if key not in {"carry", "nominal", "rim", "guide", "hold", "wrist", "shoot"}:
            raise ValueError("Unrecognized recording")
        group = []
        for i, row in enumerate(rows):
            p = folder / f"{key}-{i}.npz"
            if file_sha256(p) != row["sha256"]:
                raise ValueError("Changed recording")
            with np.load(p, allow_pickle=False) as z:
                data = dict(z)
            group.append(
                Capture(
                    data.pop("poses"),
                    data.pop("load"),
                    row["summary"],
                    row["factor"],
                    row["trial"],
                    row["start_ms"],
                    data,
                )
            )
        if any(
            (q.trial, q.factor, q.start_ms, len(q.load))
            != (group[0].trial, group[0].factor, group[0].start_ms, len(group[0].load))
            for q in group[1:]
        ):
            raise ValueError("Misaligned training or evaluation clips")
        clips[key] = group
    return clips, doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("finger", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--g1", type=Path)
    save(**vars(p.parse_args()))
