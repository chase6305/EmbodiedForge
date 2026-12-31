"""Cross-check early slip on native MuJoCo contacts before filming a pickup."""

from types import SimpleNamespace

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
import record_g1_prepared as progress
from g1_ball_trials import paired
from g1_early_loss import support_span
from g1_lift_storage import verify_samples
from g1_prepared_support import WINDOW
from g1_support_sensors import GROUPS, TIPS, patch_forces, tip_motion
from render_g1_rise_progress import read

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.hashing import file_sha256

PATH = "early_span_loaded_travel_mm"
SPEED = "early_span_loaded_speed_mm_s"
WEIGHTED = "early_span_weighted_mm_s"


def select(samples):
    """Show the worst initial and remaining loaded paths, including regressions."""
    if samples.ndim != 2 or len(samples) < 3 or PATH not in samples.dtype.names:
        raise ValueError("Remeasure the accepted steps with --sliding")
    start, end = samples[1][PATH], samples[-1][PATH]
    if len(end) < 2 or not np.isfinite([start, end]).all() or end.max() <= 0:
        raise ValueError("Expected multiple measured sliding cases")
    first = int(start.argmax())
    last = int(end.argmax())
    if last == first:
        # The same worst throw does not require two identical slow motions.
        # Show where the improvement was smallest among the remaining shots.
        last = int(
            np.where(np.arange(len(end)) == first, -np.inf, end - start).argmax()
        )
        return dict(initial=first, change=last)
    return dict(initial=first, final=last)


def verify_contact(model, inputs, motor, side, finger, load, velocity):
    """Compare two independent measurements on the same incoming sample.

    Frame sensors evaluate relative velocity using the analytic lever arms.
    Check the vector against the active solver rows of the actual contact.
    """
    data = mj.MjData(model)
    tip = model.geom(contact_name(SIDES[side], SUPPORT[finger])).id
    ball = model.geom("ball").id
    measured = np.zeros_like(load)
    speed = np.zeros_like(velocity)
    force = np.empty(6)
    for step, (x, u) in enumerate(zip(inputs, motor, strict=True)):
        data.qpos[:] = x[1 : 1 + model.nq]
        data.qvel[:] = x[1 + model.nq : 1 + model.nq + model.nv]
        data.ctrl[:] = u
        mj.mj_forward(model, data)
        if data.warning.number.any():
            raise ArithmeticError("MuJoCo warning on the incoming grip")
        for j, c in enumerate(data.contact):
            a, b = c.geom
            if {a, b} != {tip, ball} or c.efc_address < 0:
                continue
            mj.mj_contactForce(model, data, j, force)
            if force[0] <= 1e-6:
                continue
            if measured[step] or c.dim < 3:
                raise ValueError("Expected one frictional contact per pad")
            measured[step] = force[0]
            first = c.efc_address + 1
            tangent = c.frame.reshape(3, 3)[1:]
            sign = 1 if b == ball else -1
            speed[step] = sign * (tangent.T @ data.efc_vel[first : first + 2])
    np.testing.assert_allclose(measured, load, rtol=2e-6, atol=3e-6)
    keep = load > THRESHOLD_N
    error = np.linalg.norm(speed[keep] - velocity[keep], axis=-1)
    if not np.isfinite(error).all() or error.max(initial=0) > 1e-8:
        raise ArithmeticError("Contact velocities and frame sensor readings differ")
    return float(error.max(initial=0))


def trace(source, weights, case, slot, expected, *, initial):
    """Reconstruct every accepted update and follow one fixed pad throughout."""
    if case["kind"] == "paired":
        i = case["profile"]
        rows = paired(source, i, lift=weights[0])
        trial = cases.paired_group(rows, i, nominal=case["nominal"])
        label = "标称" if case["nominal"] else "变径"
    else:
        trial = cases.training_trial(None, case)
        label = {"corner": "边界", "supplement": "补充", "center": "标准"}[case["kind"]]
    factor, delay = case["substeps"], int(trial.delay[slot])
    steps = np.arange(WINDOW.start * factor, grip.LIFT.start * factor) + delay * factor
    recordings = []

    def capture(model, lag, command, path, raw):
        if int(lag[0]) != delay:
            raise ValueError("The actuator delay changed")
        recordings.append(
            (model, path[0, steps - 1], command[0, steps // factor], raw[0, steps])
        )

    data = progress.measure(
        source,
        trial,
        [slot],
        weights,
        factor=factor,
        observer=capture,
        continuous=True,
        sliding=True,
        retain_support="early_min_retained_n" in expected.dtype.names,
        guard_lift="early_min_lift_guard_mm" in expected.dtype.names,
        shell_clearance="early_min_shell_mm" in expected.dtype.names,
    )
    for key in expected.dtype.names:
        np.testing.assert_allclose(data[key][:, 0], expected[key], rtol=1e-8, atol=1e-6)
    model = recordings[0][0]
    x, u, sensors = [np.stack([item[i] for item in recordings]) for i in (1, 2, 3)]
    pads = patch_forces(sensors)
    regions = pads[1, ..., : len(PATCHES)] @ GROUPS
    z = support_span(regions[..., :3], factor, continuous=True)
    tips = pads[:, z, :, :][..., TIPS]
    velocity, gaps = tip_motion(model, sensors[:, z])
    speeds = np.linalg.norm(velocity, axis=-1) * 1000
    slide = np.where(tips > THRESHOLD_N, speeds, 0)
    path = np.cumsum(slide, axis=1) * DT / factor
    end = path[:, -1]
    np.testing.assert_allclose(end.max(axis=(1, 2)), expected[PATH], atol=1e-7, rtol=0)
    k = 1 if initial else len(weights) - 1
    hand, digit = map(int, np.unravel_index(end[k].argmax(), end[k].shape))
    pad = (slice(None), slice(None), hand, digit)
    load = tips[pad]
    error = max(
        verify_contact(model, x[j, z], u[j, z], hand, digit, load[j], velocity[pad][j])
        for j in range(1, len(weights))
    )
    return SimpleNamespace(
        factor=factor,
        start=int(steps[z.start]),
        label=f"{label} {case['profile']:04d} / {slot:02d}",
        radius=float(model.geom("ball").size[0]),
        poses=x[:, z, 1 : 1 + model.nq],
        tips=tips,
        side=hand,
        digit=digit,
        force=load,
        velocity=velocity[pad],
        gap_mm=1000 * gaps[pad],
        speed=slide[pad],
        path=path[pad],
        peak=int(slide[pad][k].argmax()),
        error=error,
        change_mm=float(expected[PATH][-1] - expected[PATH][1]),
    )


def load(initial, folder, measured):
    """Read the verified early correction independently of the release model."""
    source = initial / "deploy/court.xml"
    train = read(initial / "train/run.json")
    weights, fit, config = progress.snapshots(folder, source, train["lift_sha256"])
    report = read(measured / "run.json")
    if (
        report["kind"] != "g1-prepared-progress"
        or report["population"] != "training"
        or not fit.get("continuous_span")
        or report["teacher_policy_sha256"]
        != file_sha256(initial / "deploy/policy.onnx")
        or report["court_sha256"] != file_sha256(source)
        or report["update_sha256"] != file_sha256(folder / "updates/run.json")
        or report["pairs_sha256"] != train["pairs_sha256"]
        or report["dt"] != DT
        or report["threshold_n"] != THRESHOLD_N
        or report["mujoco"] != mj.__version__
        or any(
            report[k] != config[k]
            for k in ("court_sha256", "teacher_policy_sha256", "pairs_sha256")
        )
    ):
        raise ValueError("Inconsistent pickup replay or timing")
    verify_samples(measured / "metrics.npy", report["metrics_sha256"])
    samples = np.load(measured / "metrics.npy", allow_pickle=False)
    selected = select(samples)
    if progress.epochs(samples, fit) != report["history"]:
        raise ValueError("Inconsistent early slip measurements")
    shots = [(c, i) for c in fit["cases"] for i in c["slots"]]
    clips = {
        key: trace(source, weights, *shots[n], samples[:, n], initial=key == "initial")
        for key, n in selected.items()
    }
    return report, clips


def visible_gaps(clip, g1=None, *, include_first=False):
    """Check both surfaces at every native sample, including omitted substeps."""
    from audit_g1_hands import Surface
    from audit_g1_patches import radial_gap

    from embodiedforge.basketball.arena import visual_model

    model = visual_model(
        g1, 80, 60, form="adaptive", middle_capsule=True, ball_radius=clip.radius
    )
    data = mj.MjData(model)
    side = SIDES[clip.side]
    hand = Surface(model, side).geom
    tip = model.geom(contact_name(side, SUPPORT[clip.digit])).id
    sphere = model.geom("ball").id
    visible = np.full_like(clip.gap_mm, np.nan)
    # Most pickup films omit the policy preceding the warm start.
    for j in range(0 if include_first else 1, len(clip.poses)):
        for tick, pose in enumerate(clip.poses[j]):
            data.qpos[:] = pose
            mj.mj_fwdPosition(model, data)
            direct = 1000 * mj.mj_geomDistance(model, data, sphere, tip, 10, None)
            if abs(direct - clip.gap_mm[j, tick]) > 1e-5:
                raise ArithmeticError("Contact sensor and visual collider disagree")
            loaded = clip.force[j, tick] > 1e-6
            gap = radial_gap(
                model,
                data,
                hand,
                tip,
                data.geom_xpos[sphere],
                ball_radius=clip.radius,
                allow_occluded=not loaded,
            )
            if gap is not None:
                if not np.isfinite(gap) or (loaded and max(direct, gap) > 1e-4):
                    raise ArithmeticError("Loaded fingertip is separated from the ball")
                visible[j, tick] = gap
    return visible
