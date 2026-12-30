"""Re-simulate a trained arm pulse and matched whole-body ONNX replays.

The APG snapshots are double-precision rollouts on the original optimization
samples before aim calibration. The full-court segments run from reset with
no launch-state injection. They must reproduce the stored integration audits.
"""

import json
from dataclasses import dataclass

import numpy as np
from audit_g1_substeps import shoot
from compare_g1_substeps import paired, read
from fit_g1_substep_release import activation, load_release
from g1_substep_release import Release
from g1_substep_trials import CYCLE, load, measure

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import PAIR, PUSH
from embodiedforge.basketball.hand_geometry import has_middle_capsule
from embodiedforge.basketball.motion import Spot, place
from embodiedforge.basketball.replay import actuator_demand
from embodiedforge.basketball.scene import DISTAL_COURTS, DT
from embodiedforge.runtime.hashing import file_sha256


@dataclass(frozen=True)
class Motion:
    label: str
    poses: np.ndarray
    pair: np.ndarray
    effort: np.ndarray
    feet: np.ndarray
    metrics: dict


@dataclass(frozen=True)
class Comparison:
    kind: str
    factor: int
    spot: Spot
    radius: float
    start_ms: float
    motions: tuple
    info: dict

    @property
    def ms(self):
        return 1000 * DT / self.factor


def peak_sample(data, report):
    """Find the actual worst motor request inside the fitting set."""
    split = report["teacher"]["training_profiles"]
    candidates = []
    for case in report["selected"]:
        i = case["profile"]
        if not 0 <= i < split or CYCLE[i % len(CYCLE)] != case["factor"]:
            raise ValueError("Incorrect training profile or clock")
        for j in case["slots"]:
            if not 0 <= j < data.shape[1]:
                raise ValueError("Incorrect reset index")
            candidates.append((data[i, j]["demand"].max(), i, j))
    peak, i, j = max(candidates)
    np.testing.assert_allclose(
        peak, report["history"][0]["max_demand"], atol=1e-8, rtol=0
    )
    return i, j


def snapshots(initial, teacher, trials, release):
    data, source = load(teacher, trials)
    updated, _, report = load_release(release, source, data)
    waves = np.load(release / "waves.npy", allow_pickle=False)
    i, j = peak_sample(data, report)
    factors = np.resize(CYCLE, len(data))
    gate = activation(data, source["training_profiles"], factors)[i, j]
    factor = int(factors[i])
    row = data[i, j]
    world = Release(
        initial / "deploy/court.xml",
        teacher,
        data[i, [j]],
        np.array([gate]),
        factor,
        ContactPrograms(),
    )
    model = world.sim.model
    x, y = row["target"]
    spot = Spot("training", np.hypot(x, y), 0.0, np.degrees(np.arctan2(y, x)))
    offset = round(row["state"][0] * 1000)
    if offset != round((grip.START + row["lag"]) * DT * 1000):
        raise ValueError("Incorrect release queue time")
    push = slice(*(factor * (tick - grip.START) for tick in PUSH))
    traces = []
    for update, (wave, step) in enumerate(zip(waves, report["history"], strict=True)):
        if update != step["update"]:
            raise ValueError("Incomplete update history")
        command = world.commands[0] + gate * wave
        held = command.repeat(factor, axis=0)
        trace = world.sim.forward(row["state"][1:], held)
        contact = world.tangent.measure(trace)
        demand = abs(actuator_demand(model, trace.states, held))
        ratio = demand / model.actuator_forcerange[:, 1]
        pair = contact.region_n[:, 1][:, PAIR]
        if (
            ratio.max() > step["max_demand"] + 1e-8
            or pair[push].min() < step["min_push_n"] - 1e-7
        ):
            raise ValueError("Replayed release disagrees with training extrema")
        if update in (0, len(waves) - 1):
            # Recheck the stored launch labels at the precision used for the
            # subsequent fit. The APG trajectory itself stays double precision.
            batch = data[i, [j]].copy()
            result = measure(
                model, batch["state"], command.astype(np.float32)[None], factor, batch
            )[0]
            target = row if not update else updated.reshape(data.shape)[i, j]
            for field in updated.dtype.names:
                np.testing.assert_allclose(
                    result[field], target[field], atol=1e-9, rtol=0
                )
        poses = np.stack([place(q[: model.nq], spot) for q in trace.states])
        traces.append(
            Motion(
                f"第 {update:02d} 次更新" if update else "更新前",
                poses,
                pair,
                ratio.max(axis=1),
                contact.foot_n,
                dict(
                    update=update,
                    peak_demand_fraction=float(ratio.max()),
                    weaker_n=float(pair[push].min()),
                    peak_digit_n=float(pair[push].max()),
                    training=step,
                ),
            )
        )
    return Comparison(
        "apg",
        factor,
        spot,
        float(model.geom("ball").size[0]),
        offset,
        tuple(traces),
        dict(profile=i, slot=j, gate=float(gate), teacher=source),
    )


def examples(before, aim, after):
    """Select extremes in both directions. Prefer a lost swish over a near miss."""
    changes = paired(before, after)["4"]
    paired(aim, after)
    original = [s["factors"]["4"] for s in before]
    middle = [s["factors"]["4"] for s in aim]
    current = [s["factors"]["4"] for s in after]
    shots = range(len(original))

    def error(i):
        return current[i]["free_radial_cm"] - original[i]["free_radial_cm"]

    yield "effort", max(shots, key=lambda i: original[i]["peak_demand_fraction"])
    if changes["gained_swishes"]:
        yield "swish", min(changes["gained_swishes"], key=error)
    else:
        yield "aim", min(shots, key=error)
    yield (
        "stance",
        max(
            shots,
            key=lambda i: current[i]["min_foot_load_n"] - middle[i]["min_foot_load_n"],
        ),
    )
    yield "limit", max(changes["lost_swishes"] or shots, key=error)


def replay(actor, sample, label):
    trial = sample["trial"]
    result, track = shoot(actor, trial, 4, record=True)
    if result != sample["factors"]["4"]:
        raise ValueError("Film cannot reproduce the audited ONNX shot")
    return Motion(
        label,
        track.states[:, : actor.model().nq],
        track.regions[:, 1][:, PAIR],
        track.demand.max(axis=1),
        track.feet,
        result,
    )


def collect(initial, trials, release, aim, refined, *, development=None):
    """Keep film cases separate from the final policy's held-out audits."""
    sample = "boundary"
    roots = (initial, aim, refined)
    if development is None:
        checkpoints = (aim / "train", refined / "train")
        arm = aim
        audits = [root / "integration" / sample for root in roots]
    else:
        checkpoints = (aim, refined / "train")
        arm = development
        audits = [development / sub for sub in ("teacher", "arm", "policy")]
    actors = [Deployment(root / "deploy") for root in (initial, arm, refined)]
    meta = [json.loads((p / "run.json").read_bytes()) for p in checkpoints]
    release_hash = file_sha256(release / "run.json")
    first = actors[0].manifest
    for info, actor in zip(meta, actors[1:], strict=True):
        if (
            info["kind"] != "g1-substep-correction"
            or info["release_sha256"] != release_hash
            or info["checkpoint_sha256"] != actor.manifest["checkpoint_sha256"]
            or actor.manifest["court_sha256"] != first["court_sha256"]
            or info["teacher"]["policy_sha256"] != first["policy_sha256"]
        ):
            raise ValueError("Expected the same court, release and audited checkpoints")
    if meta[1]["stance"]["initial_sha256"] != file_sha256(checkpoints[0] / "run.json"):
        raise ValueError("Stance must be fitted on the supplied aim policy")
    pulse = snapshots(initial, actors[0], trials, release)
    runs = [
        read(folder, actor, sample)
        for folder, actor in zip(audits, actors, strict=True)
    ]
    records, reports = zip(*runs, strict=True)
    if len({r["seed"] for r in reports}) != 1:
        raise ValueError("Expected a single development stream")
    if any(pulse.info["teacher"] != r["teacher"] for r in meta):
        raise ValueError("Different lift observations for the release and aim fit")
    clips = [pulse]
    names = ("原策略", "手臂与瞄准更新后", "手臂、瞄准与支撑更新后")
    for kind, i in examples(*records):
        stance = kind == "stance"
        left = int(stance)
        trial = records[left][i]["trial"]
        pair = tuple(replay(actors[j], records[j][i], names[j]) for j in (left, 2))
        if stance:
            a, b = pair
            np.testing.assert_array_equal(a.pair, b.pair)
            np.testing.assert_array_equal(
                a.poses[: 4 * grip.RECOVERY + 1], b.poses[: 4 * grip.RECOVERY + 1]
            )
            np.testing.assert_array_equal(a.poses[:, 36:39], b.poses[:, 36:39])
        clips.append(
            Comparison(
                kind,
                4,
                Spot(**trial["spot"]),
                trial["radius"],
                0,
                pair,
                dict(index=i, trial=trial),
            )
        )
    info = dict(
        kind="g1-substep-training-film",
        integration=reports,
        middle_capsule=has_middle_capsule(actors[0].model()),
        distal_capsules=DISTAL_COURTS.get(first["court_sha256"], False),
        court_sha256=first["court_sha256"],
        wrist=meta[0].get("wrist"),
        release_sha256=release_hash,
        stance_sha256=file_sha256(refined / "train/run.json"),
        sample=sample,
    )
    return clips, info
