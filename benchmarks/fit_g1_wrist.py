"""Fit G1 wrist clearance, then align the lift and launch encoder histories.

On a fresh pickup, supervision comes from a second run of the frozen parent
under identical conditions. The deployable actor has no parent invocation.
It must reconstruct both measurements from its own delayed noisy history.
"""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import fit_g1_wrist_gate as gate
import g1_wrist_motion as motion
import g1_wrist_trials as trials
import mujoco as mj
import numpy as np
import torch
from g1_ball_trials import delayed_lift, unpack
from g1_contact_trials import trial_model
from g1_lift_storage import verify_samples
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.policy import checkpoint
from embodiedforge.basketball.wrist_feedback import OFF_MM
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

KIND = "g1-wrist-clearance"
RIDGE = 12.0


def teacher_and_actor(initial, estimate):
    teacher = trials.parent(initial)
    actor = gate.actor_for(initial, teacher)
    info = gate.load(estimate, teacher, actor)
    return teacher, actor, info


def fit_pulse(initial, estimate, output, *, workers=1):
    teacher, actor, info = teacher_and_actor(initial, estimate)
    wave, report = motion.fit(
        initial / "deploy/court.xml", teacher, actor, workers=workers
    )
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "wave.npy", wave, allow_pickle=False)
    write_json(
        output / "run.json",
        dict(
            kind=KIND,
            policy_sha256=teacher.manifest["policy_sha256"],
            predictor_sha256=info["predictor_sha256"],
            wave_sha256=file_sha256(output / "wave.npy"),
            mujoco=mj.__version__,
            **report,
        ),
    )


def verify_motion(meta):
    """Validate both the inherited plate trajectory and any mesh refinement."""
    if "origin" not in meta:
        start = np.zeros(motion.design().shape[-1])
        return motion.pulse(verify_updates(meta, motion.CASES, motion.STAGES, start))

    import g1_wrist_surface as surface

    origin = meta["origin"]
    if "origin" in origin or any(
        origin[key] != meta[key]
        for key in ("kind", "policy_sha256", "predictor_sha256", "mujoco")
    ):
        raise ValueError("Unrelated wrist calibration")
    wave = verify_motion(origin)
    buf = io.BytesIO()
    np.save(buf, wave, allow_pickle=False)
    if (
        hashlib.sha256(buf.getvalue()).hexdigest() != origin["wave_sha256"]
        or meta["mesh_sha256"] != surface.shell.identity(surface.shell.library())
        or tuple(tuple(map(tuple, b)) for b in meta["bands"]) != surface.BANDS
    ):
        raise ValueError("Different initial motion or visible wrist surface")
    z = surface.extend(origin["history"][-1]["parameters"], wave)
    probes = len(motion.PROFILES) + len(surface.PROBES)
    end = verify_updates(meta, surface.CASES, surface.STAGES, z, probes=probes)
    for row in meta["history"]:
        if not (
            np.isfinite(row["min_shell_mm"])
            and 0 <= row["overlaps"] <= row["shots"]
            and (row["overlaps"] == 0) == (row["min_shell_mm"] > 0)
        ):
            raise ValueError("Invalid wrist mesh record")
    if meta["history"][-1]["overlaps"]:
        raise ValueError("Visible wrist surface still overlaps the ball")
    return surface.pulse(end)


def verify_updates(meta, cases, stages, previous, *, probes=None):
    """Check the sequence of accepted APG steps before using its final pulse."""
    if (
        tuple(map(tuple, meta["cases"])) != cases
        or tuple(map(tuple, meta["stages"])) != stages
    ):
        raise ValueError("Different wrist training population or schedule")
    history = iter(meta["history"])
    for stage, (steps, limit, _) in enumerate(stages):
        best = np.inf
        for k in range(steps + 1):
            row = next(history, None)
            if (
                row is None
                or row["stage"] != stage
                or row["step"] != k
                or row["shots"] != len(cases)
            ):
                raise ValueError("Missing or reordered wrist updates")
            params = np.asarray(row["parameters"])
            if (
                params.shape != previous.shape
                or not np.isfinite(params).all()
                or np.max(abs(params)) > limit + 1.0e-12
                or (
                    k == 0
                    and (not np.array_equal(params, previous) or row["scale"] != 0)
                )
                or (k > 0 and not 0 < row["scale"] <= 1)
                or not 0 <= row["loss"] < best
            ):
                raise ValueError("Invalid APG step or transition between wrist stages")
            previous = params
            best = row["loss"]
    if next(history, None) is not None:
        raise ValueError("Unexpected extra wrist updates")
    last = meta["history"][-1]
    if (
        last["contacts"]
        or last["weak"]
        or not last["max_demand"] < 1
        or not last["min_gap_mm"] > 0
        or not last["min_six_n"] > THRESHOLD_N
        or not last["max_delta_rad"] <= motion.LIMIT_RAD + 1.0e-12
    ):
        raise ValueError("Pickup constraints failed")
    for where in ("before", "after"):
        checks = meta["checks"][where]
        if len(checks) != 2:
            raise ValueError("Incomplete wrist derivative checks")
        for v in checks:
            d, f = v["analytic"], v["native"]
            error = abs(d - f) / max(abs(d), abs(f), 1)
            if probes is None:
                valid = 0 < v["step"] <= 3.0e-8
            else:
                from g1_wrist_surface import STEPS

                valid = len(v["steps"]) == probes and all(
                    h in STEPS for h in v["steps"]
                )
            if not 0 <= error <= 3.0e-4 or error != v["relative_error"] or not valid:
                raise ValueError("Unverified wrist derivative")
    return previous


def install_pulse(actor, info, pulse):
    meta = json.loads((pulse / "run.json").read_bytes())
    if (
        meta["kind"] != KIND
        or meta["policy_sha256"] != info["policy_sha256"]
        or meta["predictor_sha256"] != info["predictor_sha256"]
        or meta["mujoco"] != mj.__version__
    ):
        raise ValueError("Wrist trajectory and predictor have different sources")
    expected = verify_motion(meta)
    path = pulse / "wave.npy"
    verify_samples(path, meta["wave_sha256"])
    wave = np.load(path, allow_pickle=False)
    if not np.array_equal(wave, expected):
        raise ValueError("Unexpected arm targets")
    actor.wrist_feedback.wave.copy_(torch.from_numpy(wave))
    actor.wrist_feedback.validate()
    return meta


def selected(data, teacher, actor, *, development=False):
    """Screen every focused profile with the frozen sensor model."""
    jobs = []
    digests = {}
    counts = {}
    for name in trials.FOCUSED:
        ids = trials.profiles(name, development=development)
        rows, digests[name] = trials.load(data, teacher, name, development=development)
        total = active = contacts = missed = 0
        for start in range(0, len(ids), 128):
            batch = rows[start : start + 128]
            q = batch["angles"] * grip.RESOLUTION_RAD
            scores = gate.prediction(actor, q.reshape(-1, grip.WRIST.width)).reshape(
                batch.shape
            )
            enabled = scores < OFF_MM
            touched = (batch["gap"] <= 0) | (batch["guard"] > 1.0e-6)
            total += batch.size
            active += int(enabled.sum())
            contacts += int(touched.sum())
            missed += int((~enabled & touched).sum())
            # Include close negatives in the independent check.
            mask = enabled | (batch["gap"] < (0.08 if development else 0.02)) | touched
            for i in np.flatnonzero(mask.any(1)):
                slots = np.flatnonzero(mask[i])
                jobs.append((name, ids[start + i], slots, q[i, slots]))
        counts[name] = dict(
            shots=total, active=active, contacts=contacts, missed=missed
        )
    return jobs, digests, counts


def sensor(trial, slots):
    noise = (
        trial.sigma
        * grip.encoder_noise((len(trial.delay),), deepcopy(trial.seed))[slots]
    )

    def read(path, windows):
        first = grip.FIRST - 1
        length = grip.SAMPLES * windows
        joints = path[:, first : first + length, 8:37][:, :, grip.JOINTS]
        return grip.means(joints + noise[:, :length], windows=windows)

    return read


def replay(source, teacher, actor, job):
    name, i, slots, prefix = job
    trial = trials.reset(name, i)
    read = sensor(trial, slots)
    model = trial_model(source, unpack(trial.dynamics), trial.shift)
    sim = mj.MjData(model)
    initial, base = _initial(model, trial.positions[slots])
    lag = trial.delay[slots]
    support = np.stack(
        [teacher.support_action(x[: teacher.support_window.width]) for x in prefix]
    )[:, :, 12:]
    offsets = torch.from_numpy(prefix) - actor.center[:, : grip.WRIST.width]
    amount = actor.wrist_feedback.gain(offsets, actor.support_feedback).detach().numpy()
    pulse = actor.wrist_feedback.targets().detach().numpy()[:, 12:]
    wrist = (amount[:, :, None] * pulse).astype(np.float32)

    def path(update, lift=None):
        cmd = delayed_lift(base, lag, lift, support=support, wrist=update)
        if lift is None:
            cmd = cmd[:, : grip.LIFT.readout]
        return rollout.rollout(model, sim, initial, cmd)[0]

    # Freeze only the teacher's lift command during this paired data pass.
    # The two encoder mappings are tested together in a fresh closed loop.
    early = read(path(None), grip.LIFT.windows)
    lift = np.stack([teacher.early_action(x) for x in early])[:, :, 12:]
    before = read(path(None, lift), grip.WINDOWS)
    after = read(path(wrist, lift), grip.WINDOWS)
    if (
        not np.array_equal(early, before[:, : grip.EARLY_WIDTH])
        or not np.array_equal(prefix, early[:, : grip.WRIST.width])
        or not np.array_equal(prefix, after[:, : grip.WRIST.width])
    ):
        raise ArithmeticError("Different encoder history before wrist correction")
    return before, after, amount.ravel()


def alignment(center, before, after, strength):
    width = grip.WRIST.width
    if (
        before.shape != after.shape
        or before.ndim != 2
        or before.shape[1] not in (grip.EARLY_WIDTH, grip.WIDTH)
        or strength.shape != (len(after),)
        or not np.isfinite(strength).all()
        or not (0 <= strength.min() <= strength.max() <= 1)
        or not np.array_equal(before[:, :width], after[:, :width])
    ):
        raise ValueError(
            "Expected paired encoder prefixes and one bounded gain per shot"
        )
    q = (after - center) * 1000
    design = (
        np.column_stack((np.ones(len(after)), strength, q, q * strength[:, None]))
        * strength[:, None]
    )
    ridge = np.full(design.shape[1], RIDGE)
    ridge[:2] *= 0.01
    target = (after[:, width:] - before[:, width:]) * 1000
    weights = np.linalg.solve(design.T @ design + np.diag(ridge), design.T @ target)
    residual = target - design @ weights
    if not np.isfinite(residual).all():
        raise ArithmeticError("Invalid alignment")
    return weights, dict(
        raw_rms_urad=float(np.sqrt(np.mean(target**2)) * 1000),
        residual_rms_urad=float(np.sqrt(np.mean(residual**2)) * 1000),
    )


def calibrate(initial, estimate, data, pulse, output, *, workers=1):
    teacher, actor, info = teacher_and_actor(initial, estimate)
    pulse_info = install_pulse(actor, info, pulse)
    jobs, digests, counts = selected(data, teacher, actor)
    if any(info["data"][k] != digests[k] for k in ("extra", "normal")):
        raise ValueError("Different pickup data")
    source = initial / "deploy/court.xml"

    def one(job):
        return replay(source, teacher, actor, job)

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j in range(0, len(jobs), 128):
            results.extend(pool.map(one, jobs[j : j + 128]))
            if j % 512 == 0:
                print(j, len(jobs), flush=True)
    before, after, strength = map(np.concatenate, zip(*results, strict=True))
    del results
    history = {}
    view = actor.wrist_feedback
    for name, n in (("early", grip.EARLY_WIDTH), ("launch", grip.WIDTH)):
        weights, history[name] = alignment(
            actor.center.numpy()[:, :n], before[:, :n], after[:, :n], strength
        )
        getattr(view, name).copy_(torch.from_numpy(weights))
    model = teacher.model()
    bounds = actor.command_margin(model)
    if bounds["min_margin_rad"] <= 0:
        raise ArithmeticError("Wrist targets exceed joint limits")
    for name, h in digests.items():
        verify_samples(data / (name + ".npy"), h)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    write_json(
        output / "run.json",
        dict(
            kind=KIND,
            policy_sha256=info["policy_sha256"],
            court_sha256=teacher.manifest["court_sha256"],
            checkpoint_sha256=file_sha256(path),
            predictor_sha256=info["predictor_sha256"],
            wave_sha256=pulse_info["wave_sha256"],
            command_bounds=bounds,
            data=digests,
            screen=counts,
            shots=len(strength),
            ridge=RIDGE,
            calibration=history,
            paired_sha256={
                k: hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
                for k, x in (
                    ("previous", before),
                    ("current", after),
                    ("strength", strength),
                )
            },
        ),
    )
    print(history, bounds, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="command", required=True)
    for name, action in (("pulse", fit_pulse), ("calibrate", calibrate)):
        stage = steps.add_parser(name)
        for key in (
            "initial",
            "estimate",
            *(("data", "pulse") if name == "calibrate" else ()),
            "output",
        ):
            stage.add_argument(key, type=Path)
        stage.add_argument("--workers", type=int, default=1)
        stage.set_defaults(func=action)
    options = vars(parser.parse_args())
    options.pop("command")
    options.pop("func")(**options)
