"""Collect free-flight labels while varying only the solver clock.

The ONNX teacher receives joint windows at 500 Hz. Trial parameters, solver
rate and true crossings are supervision and diagnostics, never observations.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from g1_ball_trials import SHOTS, deployed_lift, unpack
from g1_contact_trials import trial_model
from g1_lift_storage import check_readings, verify_samples, write_trials
from g1_pad_trials import DTYPE, sample
from mujoco import rollout

from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT, SPEED
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# An odd cycle crosses both boundary modes. Allocate more examples to the
# two refined clocks. At 2 ms the objective is to preserve the existing aim.
CYCLE = (2, 4, 2, 1, 4)
FIRST_PROFILE = 589824
NOISE_RAD = 6e-5
FORMAT = np.dtype(
    [(key, DTYPE.fields[key][0]) for key in DTYPE.names if key != "state"]
    + [
        ("crossing", "<f8", (2,)),
        ("apex_m", "<f8"),
        ("horizontal_velocity", "<f8", (2,)),
    ]
)
# Optional native states start at the moment the first adaptive command
# reaches the motor. They are used only for differentiating release pulses.
LAUNCH_FORMAT = np.dtype(
    [
        *FORMAT.descr,
        ("state", "<f8", (85,)),
        ("demand", "<f8", (29,)),
        ("speed", "<f8"),
    ]
)


def basis(angles, factors, components):
    """Separate the mean shift from within-group variations of the lift."""
    from g1_ball_readout import whitening

    white = whitening()
    if (
        angles.shape != (len(factors), len(white))
        or not 1 <= components <= len(white)
        or set(np.unique(factors)) != set(CYCLE)
    ):
        raise ValueError("Expected all solver groups and a valid projection width")
    means = [angles[factors == k].mean(axis=0) for k in (1, 2, 4)]
    center = means[0]
    obs = (means[1] - center) @ white
    cov = np.zeros_like(white)
    for k, ref in zip((1, 2, 4), means, strict=True):
        x = (angles[factors == k] - ref) @ white
        cov += x.T @ x
    cov /= len(factors)
    unit = np.linalg.solve(cov + np.eye(len(obs)) * NOISE_RAD**2, obs)
    if not np.isfinite(unit).all() or obs @ unit < 1e-9:
        raise ValueError("Cannot identify the shifted grip from joint readings")
    sensor = white @ (unit / (obs @ unit))
    values, vectors = np.linalg.eigh(cov)
    v = vectors[:, ::-1][:, :components]
    peaks = np.argmax(abs(v), axis=0)
    v *= np.sign(v[peaks, np.arange(components)])
    projection = (white @ v) / np.sqrt(values[::-1][:components] + NOISE_RAD**2)
    return center, sensor, projection


def draw(index):
    rows, sigma, seed = sample(index + FIRST_PROFILE, boundary=index % 4 in (0, 3))
    # Include clean drives and a subset of quiet sensors at every resolution.
    if index % 19 == 0:
        rows["dynamic"] = (0.605, 0.9, 1, 1, 1, 1, 0)
        rows["shift"] = 0
        rows["lag"][:8] = 0
        rows["offset"][:8] = 0
    if not index % 19 or not index % 7:
        sigma = 0.0
    return rows, sigma, seed


def crossing(path, factor):
    """Free symplectic arc from a MuJoCo rollout including its time column."""
    dt = DT / factor
    if (
        path.ndim != 3
        or path.shape[1] < 3
        or path.shape[2] != 85
        or not np.isfinite(path[:, -3:]).all()
        or np.max(abs(np.diff(path[:, -3:, -6:-3], axis=1) + [0, 0, dt * GRAVITY]))
        > 1e-7
    ):
        raise ValueError("Expected a detached ball and two free integration steps")
    xyz, v = path[:, -1, 37:40], path[:, -1, -6:-3]
    up = v[:, 2] - 0.5 * dt * GRAVITY
    disc = up**2 + 2 * GRAVITY * (xyz[:, 2] - RIM_HEIGHT)
    if (up <= 0).any() or (disc <= 0).any():
        raise ValueError("No rising arc through the hoop plane")
    flight = (up + np.sqrt(disc)) / GRAVITY
    return xyz[:, :2] + v[:, :2] * flight[:, None]


def measure(model, state, commands, factor, result):
    """Record the actual release and peak PD requests at each native step."""
    if model.opt.timestep != DT / factor or factor not in CYCLE:
        raise ValueError("Mismatched solver clock")
    control = commands.repeat(factor, axis=1)
    path = rollout.rollout(model, mj.MjData(model), state, control)[0]
    return annotate(model, state, control, path, factor, result)


def annotate(model, state, control, path, factor, result):
    """Share launch labels across bare and force-instrumented simulations."""
    if (
        model.opt.timestep != DT / factor
        or factor not in CYCLE
        or path.shape[:2] != control.shape[:2]
        or len(result) != len(state)
        or len(path) != len(state)
    ):
        raise ValueError("Mismatched release samples or solver clock")
    result["crossing"] = crossing(path, factor)
    result["horizontal_velocity"] = path[:, -1, -6:-4]
    up = path[:, -1, -4] - 0.5 * DT / factor * GRAVITY
    result["apex_m"] = path[:, -1, 39] + up**2 / (2 * GRAVITY)
    if "state" in result.dtype.names:
        result["state"] = state
        # Pre-step states including time. Clipping the request would mask
        # torque saturation exactly where the release needs improvement.
        initial = np.concatenate((state[:, None], path[:, :-1]), axis=1)
        velocity = initial[..., 50:79]
        requested = (control - initial[..., 8:37]) * model.actuator_gainprm[
            :, 0
        ] + velocity * model.actuator_biasprm[:, 2]
        result["demand"] = (
            np.abs(requested).max(axis=1) / model.actuator_forcerange[:, 1]
        )
        result["speed"] = (np.abs(velocity) / SPEED).max(axis=(1, 2))
    return result


def collect(source, teacher, index, *, record_launch=False):
    factor = CYCLE[index % len(CYCLE)]
    rows, sigma, seed = draw(index)
    model = trial_model(source, unpack(rows["dynamic"][0]), rows["shift"][0])
    initial, base = _initial(model, rows["offset"])
    model.opt.timestep = DT / factor
    angles, state = deployed_lift(
        model,
        initial,
        base,
        rows["lag"].astype(int),
        teacher,
        sigma=sigma,
        seed=seed,
        substeps=factor,
    )
    obs = np.column_stack((rows["target"], angles))
    commands = np.stack([teacher(x) for x in obs])
    result = np.empty(SHOTS, dtype=LAUNCH_FORMAT if record_launch else FORMAT)
    for key in DTYPE.names:
        if key not in ("state", "angles"):
            result[key] = rows[key]
    result["angles"] = angles
    measure(model, state, commands, factor, result)
    if not np.isfinite(result.view(np.float64)).all():
        raise ValueError(f"Invalid release for profile {index}")
    return result


def lineage(teacher):
    return dict(
        kind="g1-substep-trials",
        mujoco=mj.__version__,
        policy_sha256=teacher.manifest["policy_sha256"],
        checkpoint_sha256=teacher.manifest["checkpoint_sha256"],
        court_sha256=teacher.manifest["court_sha256"],
        control_dt_s=DT,
        first_profile=FIRST_PROFILE,
        factors=list(CYCLE),
        shots_per_profile=SHOTS,
    )


def generate(source, bundle, output, profiles=2400, workers=1, record_launch=False):
    if workers < 1 or profiles < 25 or profiles % 25:
        raise ValueError(
            "Choose a positive worker count and at least 25 complete profiles in multiples of 25"
        )
    teacher = Deployment(bundle)
    if teacher.support_feedback is None or (
        teacher.manifest["court_sha256"] != file_sha256(source)
    ):
        raise ValueError("Expected a three-decision policy on the same court")
    output.mkdir(parents=True, exist_ok=False)

    def batches():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, profiles, 40):
                end = min(start + 40, profiles)
                for batch in pool.map(
                    lambda i: collect(source, teacher, i, record_launch=record_launch),
                    range(start, end),
                ):
                    yield batch[None]
                print("substep launches", end, profiles, flush=True)

    fmt = LAUNCH_FORMAT if record_launch else FORMAT
    digest = write_trials(output / "launches.npy", fmt, (profiles, SHOTS), batches())
    write_json(
        output / "run.json",
        dict(
            **lineage(teacher),
            profiles=profiles,
            training_profiles=4 * profiles // 5,
            record_launch=record_launch,
            data_sha256=digest,
        ),
    )


def load(teacher, directory):
    info = json.loads((directory / "run.json").read_bytes())
    if (
        any(info.get(k) != v for k, v in lineage(teacher).items())
        or info.get("profiles", 0) < 25
        or info["profiles"] % 25
        or info["training_profiles"] != 4 * info["profiles"] // 5
    ):
        raise ValueError("Incompatible ONNX teacher or integration profiles")
    path = directory / "launches.npy"
    verify_samples(path, info["data_sha256"])
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    fmt = LAUNCH_FORMAT if info.get("record_launch", False) else FORMAT
    if rows.shape != (info["profiles"], SHOTS) or rows.dtype != fmt:
        raise ValueError("Unexpected substep examples")
    check_readings(rows)
    return rows, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bundle", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profiles", type=int, default=2400)
    parser.add_argument(
        "--record-launch",
        action="store_true",
        help="Keep the native launch states for release APG",
    )
    generate(**vars(parser.parse_args()))
