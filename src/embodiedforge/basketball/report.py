"""Self-contained browser analysis of the recorded trajectory and evaluation."""

import json
import shutil
from importlib.resources import files
from pathlib import Path

import mujoco as mj
import numpy as np

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from .court import CORDS
from .deploy import Deployment
from .motion import SPOTS, STEPS, rotation
from .recording import load_recording
from .recovery import FOLLOW
from .scene import BALL_RADIUS, DT, RIM_HEIGHT, RIM_RADIUS, TUBE_RADIUS

# Body locations for a schematic side view. The browser never needs a robot SDK.
POSE_STRIDE = 5
_LINKS = (
    "pelvis",
    "right_knee_link",
    "right_ankle_roll_link",
    "right_shoulder_pitch_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
_SITES = ("head_collision", "right_hand_collision", "right_sole0_0", "right_sole1_0")
_GUIDE = ("left_shoulder_pitch_link", "left_elbow_link", "left_wrist_yaw_link")


def _curves(model, data, states, spot, net=None):
    axis = rotation(spot.yaw)
    ball = states[:, 36:39].copy()
    ball[:, :2] = (ball[:, :2] - spot.origin) @ axis
    heights = ball[:, 2] - RIM_HEIGHT
    crossings = np.flatnonzero((heights[:-1] > 0) & (heights[1:] <= 0))
    points = []
    for t in crossings:
        fraction = heights[t] / (heights[t] - heights[t + 1])
        p = (1 - fraction) * ball[t, :2] + fraction * ball[t + 1, :2] - spot.target
        points.append([float(t + fraction), *p.tolist()])
    links = [model.body(name).id for name in _LINKS]
    sites = [model.geom(name).id for name in _SITES]
    guide = [model.body(name).id for name in _GUIDE]
    left = model.geom("left_hand_collision").id
    frames = []
    for state in states[::POSE_STRIDE]:
        data.qpos[:] = state[: model.nq]
        mj.mj_fwdPosition(model, data)
        xyz = np.concatenate(
            (
                data.xpos[links],
                data.geom_xpos[sites],
                data.xpos[guide],
                data.geom_xpos[[left]],
            )
        )
        frames.append(
            np.column_stack(((xyz[:, :2] - spot.origin) @ axis[:, 0], xyz[:, 2]))
        )

    def millimeters(array):
        return np.rint(np.asarray(array) * 1000).astype(np.int32).tolist()

    result = {
        "ball": millimeters(ball[:, [0, 2]]),
        "pose": millimeters(frames),
        "crossings": points,
    }
    if net is not None:
        nodes = net[::POSE_STRIDE]
        forward = (nodes[..., :2] - spot.origin) @ axis[:, 0]
        result["net"] = millimeters(np.stack([forward, nodes[..., 2]], axis=2))
    return result


def _comparison(path, run):
    """Only compare matching policy, physics, random trials and perturbations."""
    if path is None:
        return {}
    base = json.loads((Path(path) / "run.json").read_text(encoding="utf-8"))
    if (
        base.get("status") != "complete"
        or base.get("encoders_sha256") is not None
        or run.get("encoders_sha256") is not None
        or base.get("correction_sha256") is not None
        or base.get("bias_estimator_sha256") is not None
        or base.get("recovery_sha256") != run.get("recovery_sha256")
        or base.get("steering_sha256") is not None
        or base.get("world_sha256") != run.get("world_sha256")
        or any(
            base.get(key) != run[key]
            for key in ("kind", "policy_sha256", "court_sha256", "seed", "trials")
        )
    ):
        raise ValueError("Expected a paired --first-pass-only evaluation")
    from .evaluation import Scenario

    defaults = Scenario("")
    groups = {}
    for name, other in base["summaries"].items():
        current = run["summaries"].get(name)
        if not current:
            continue
        if any(other.get(k, v) != current.get(k, v) for k, v in vars(defaults).items()):
            raise ValueError(f"Different perturbation settings in {name}")
        groups[name] = other
    return groups


def _film(source, dest, run):
    root = Path(source)
    record = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if (
        record.get("status") != "complete"
        or record.get("recordings") != run["recordings"]
        or record.get("video") != "replay.mp4"
        or record.get("poster") != "poster.png"
        or record.get("video_sha256") != file_sha256(root / "replay.mp4")
    ):
        raise ValueError("Expected a completed film of the same evaluation")
    for key in ("video", "poster"):
        shutil.copyfile(root / record[key], dest / record[key])
    return record["video_sha256"]


def _mode(policy, model, data, trained, baseline):
    policy.feedback_for(trained.run)
    meta = trained.run
    joint_only = meta.get("encoders_sha256") is not None
    steering = (
        policy.manifest["steering"]["contract"] if meta.get("steering_sha256") else {}
    )
    follow = policy.recovery is not None and policy.recovery.follow is not None
    return {
        "form": policy.form,
        "recovery": policy.recovery is not None,
        "returnStart": policy.recovery.contract["first_tick"]
        if policy.recovery
        else None,
        "followFrom": FOLLOW if follow else None,
        "adjustmentTicks": steering.get("observed_through", []),
        "noisyTicks": steering.get("high_jitter", {}).get("observed_through", []),
        "steering": bool(trained.run.get("steering_sha256")),
        "current": meta["summaries"],
        "versions": meta["versions"],
        "inference": meta["inference"],
        "correction": meta.get("correction_inference"),
        "hold": meta.get("hold_inference"),
        "grip": meta.get("grip_inference"),
        "range": meta.get("range_inference"),
        "encoderOnly": joint_only,
        "earlyHold": joint_only
        and policy.form != "overhead"
        and policy.encoders.hold_maps is not None,
        "calibrated": meta.get("bias_estimator_sha256") is not None,
        "shots": [
            [
                {
                    "metrics": r.shots[i],
                    **_curves(
                        model,
                        data,
                        r.states[i],
                        spot,
                        r.net[i] if r is trained and r.net is not None else None,
                    ),
                }
                for r in (trained, baseline)
            ]
            for i, spot in enumerate(SPOTS)
        ],
    }


def _paired_encoders(path, primary):
    joint = load_recording(path)
    if (
        primary.get("encoders_sha256") is not None
        or joint.run.get("encoders_sha256") is None
        or primary.get("recovery_sha256") != joint.run.get("recovery_sha256")
        or primary.get("steering_sha256") != joint.run.get("steering_sha256")
        or primary.get("world_sha256") != joint.run.get("world_sha256")
        or any(
            primary[key] != joint.run[key]
            for key in ("policy_sha256", "court_sha256", "seed", "trials")
        )
        or primary["recordings"]["reference"] != joint.run["recordings"]["reference"]
        or primary["summaries"]["reference"] != joint.run["summaries"]["reference"]
    ):
        raise ValueError("Expected a paired --encoder-only evaluation")
    return joint


def report(bundle, evaluation, output, *, compare=None, film=None, encoders=None):
    """Write local files only. No listener, network assets or browser runtime dependencies."""
    policy = Deployment(bundle)
    trained = load_recording(evaluation)
    baseline = load_recording(evaluation, reference=True)
    model = policy.model()
    data = mj.MjData(model)
    other = _comparison(compare, trained.run)
    values = {
        "dt": DT,
        "steps": STEPS,
        "poseStride": POSE_STRIDE,
        "cords": CORDS.tolist() if trained.net is not None else None,
        "height": RIM_HEIGHT,
        "ballRadius": BALL_RADIUS,
        "rimRadius": RIM_RADIUS,
        "tube": TUBE_RADIUS,
        "hasVideo": film is not None,
        "firstPass": other,
        "seed": trained.run["seed"],
        **_mode(policy, model, data, trained, baseline),
    }
    meta = {
        "kind": "basketball-report",
        "evaluation": str(evaluation),
        "policy_sha256": trained.run["policy_sha256"],
        "world_sha256": trained.run.get("world_sha256"),
        "court": trained.run.get("court", "original"),
        "recordings": trained.run["recordings"],
    }
    if encoders is not None:
        joint = _paired_encoders(encoders, trained.run)
        values["jointMode"] = _mode(policy, model, data, joint, baseline)
        meta.update(
            encoder_evaluation=str(encoders),
            encoder_recordings=joint.run["recordings"],
            encoders_sha256=joint.run["encoders_sha256"],
        )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    with managed_run(
        root, run_identity("basketball", "report", "g1-basketball"), metadata=meta
    ) as run:
        if film is not None:
            run["video_sha256"] = _film(film, root, trained.run)
        template = (
            files(__package__).joinpath("inspection.html").read_text(encoding="utf-8")
        )
        # No unescaped run content can close the JSON script element.
        raw = json.dumps(values, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        )
        path = root / "index.html"
        path.write_text(template.replace("__SHOT_DATA__", raw), encoding="utf-8")
        run.update(report=path.name, sha256=file_sha256(path))
    return path
