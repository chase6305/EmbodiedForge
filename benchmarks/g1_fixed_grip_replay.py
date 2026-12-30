"""Identify and replay every lost six-tip interval of the specified baseline."""

from types import SimpleNamespace

import audit_g1_fixed_grip as audit
import g1_rise_cases as cases
import mujoco as mj
import numpy as np
import record_g1_prepared as progress
from g1_ball_trials import paired
from g1_lift_storage import verify_samples
from g1_pickup_slip import verify_contact, visible_gaps
from g1_prepared_support import load_prepared
from g1_support_sensors import TIPS, patch_forces, tip_motion
from render_g1_rise import NAMES
from render_g1_rise_progress import read

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.hashing import file_sha256


def trial_for(source, base, case):
    if case["kind"] == "paired":
        i = case["profile"]
        rows = paired(source, i, lift=base)
        return cases.paired_group(rows, i, nominal=case["nominal"]), (
            "标称" if case["nominal"] else "变径"
        )
    return cases.training_trial(None, case), {
        "corner": "边界",
        "supplement": "补充",
        "center": "标准",
    }[case["kind"]]


def clip_for(source, weights, case, slot, index, metrics, events, *, g1=None):
    offset = events[2, index]
    hand, digit = int(offset["hand"]), int(offset["tip"])
    trial, kind = trial_for(source, weights[0], case)
    factor = case["substeps"]
    ms = 1000 * DT / factor
    focus = round(offset["at_ms"] / ms)
    first = focus - 6 * factor
    ticks = np.arange(first, focus + 9 * factor + 1)
    samples = []

    def collect(model, lag, u, x, s):
        if ticks[0] < 1 or ticks[-1] >= s.shape[1]:
            raise ValueError("Probe extends outside the pickup")
        samples.append((model, x[0, ticks - 1], u[0, ticks // factor], s[0, ticks]))

    scores, extrema = audit.fixed(
        source, trial, [slot], weights, factor, observer=collect
    )
    for observed, expected in ((scores, metrics), (extrema, events)):
        if observed.dtype != expected.dtype:
            raise ValueError("Grip audit uses different metrics")
        for name in observed.dtype.names:
            np.testing.assert_allclose(
                observed[:, 0][name], expected[:, index][name], atol=1e-6, rtol=1e-8
            )
    # Use the fitted anchor as a third trace for scale and threshold checks.
    model = samples[-1][0]
    x, u, sensor = [np.stack([v[k] for v in samples[-3:]]) for k in (1, 2, 3)]
    tips = patch_forces(sensor)[..., TIPS]
    velocity, gaps = tip_motion(model, sensor)
    loads = tips[:, :, hand, digit]
    speed = velocity[:, :, hand, digit]
    errors = [
        verify_contact(model, x[j], u[j], hand, digit, loads[j], speed[j])
        for j in range(3)
    ]
    start = float(offset["start_ms"])
    label = ("左" if hand == 0 else "右") + NAMES[digit]
    clip = SimpleNamespace(
        poses=x[..., 1 : model.nq + 1],
        tips=tips,
        force=loads,
        velocity=speed,
        side=hand,
        digit=digit,
        gap_mm=1000 * gaps[:, :, hand, digit],
        radius=float(model.geom("ball").size[0]),
        step_ms=ms,
        clock=ticks * ms,
        focus=focus - first,
        start=start,
        index=index,
        name=f"{kind} {case['profile']:04d} / {slot:02d}",
        finger=label,
        lost_ms=events[2:, index]["interrupted_ms"].tolist(),
        floor_n=events[2:, index]["floor_n"].tolist(),
        displacement_mm=metrics[2:, index]["early_span_loaded_travel_mm"].tolist(),
        max_error=max(errors),
    )
    clip.mesh_mm = visible_gaps(clip, g1)
    t = clip.focus
    if not (
        clip.clock[t] == offset["at_ms"]
        and start <= clip.clock[t] < start + 150
        and clip.force[1, t] <= THRESHOLD_N < clip.force[0, t]
        and np.isfinite(clip.mesh_mm[1:, t]).all()
    ):
        raise ValueError("Lost fingertip or visible surface not reproduced")
    np.testing.assert_allclose(clip.force[1, t], offset["floor_n"], rtol=0, atol=1e-6)
    return clip


def order(events):
    """Start with the largest deficit, then the largest on another digit."""
    reference, early = events[1:3]
    mask = (reference["floor_n"] > THRESHOLD_N) & (early["floor_n"] <= THRESHOLD_N)
    result = np.flatnonzero(mask).tolist()
    result.sort(key=lambda i: early[i]["floor_n"])
    if not result:
        raise ValueError("No loss on these fixed spans")
    for j, i in enumerate(result):
        if early["tip"][i] != early["tip"][result[0]]:
            result.insert(1, result.pop(j))
            break
    return result


def inputs(initial, anchor, before, after, measured):
    """Verify both candidate fits and their common reference timeline."""
    source = initial / "deploy/court.xml"
    train = read(initial / "train/run.json")
    original, fit, config = progress.snapshots(anchor, source, train["lift_sha256"])
    report = read(measured / "run.json")
    files = [anchor / "updates", before, after]
    if (
        report["kind"] != "g1-fixed-grip"
        or report["development"] is not True
        or report["mujoco"] != mj.__version__
        or report["dt"] != DT
        or report["threshold_n"] != THRESHOLD_N
        or report["span_ms"] != 150
        or report["hands"] != list(SIDES)
        or report["tips"] != list(SUPPORT)
        or report["cases"] != fit["cases"]
        or report["shots"] != fit["shots"]
        or report["update_hashes"] != [file_sha256(p / "run.json") for p in files]
        or report["support_run_sha256"] != file_sha256(anchor / "support/run.json")
        or report["teacher_policy_sha256"]
        != file_sha256(initial / "deploy/policy.onnx")
        or any(
            report[k] != config[k]
            for k in ("teacher_policy_sha256", "pairs_sha256", "court_sha256")
        )
    ):
        raise ValueError("Mismatched fixed-span audit, fit or teacher")
    weights = [original[0], original[1], original[-1]]
    for update in (before, after):
        (_, w), params = load_prepared(update, source, train["lift_sha256"])
        if any(
            params[k] != config[k]
            for k in ("teacher_policy_sha256", "pairs_sha256", "rise_run_sha256")
        ):
            raise ValueError("Different teacher or rise")
        weights.append(w)

    def array(name):
        path = measured / (name + ".npy")
        verify_samples(path, report[name + "_sha256"])
        return np.load(path, allow_pickle=False)

    values, events = array("metrics"), array("extrema")
    if (
        values.shape != events.shape
        or values.shape != (4, report["shots"])
        or report["scores"] != [audit.compare(a, values[1]) for a in values]
    ):
        raise ValueError("Incomplete or changed grip metrics")
    items = [(c, s) for c in fit["cases"] for s in c["slots"]]
    return source, weights, report, values, events, items


def load(initial, anchor, before, after, measured, *, g1=None):
    source, weights, report, values, events, items = inputs(
        initial, anchor, before, after, measured
    )
    ids = order(events)
    if sorted(ids) != report["scores"][2]["lost_fixed"]:
        raise ValueError("Different list of interrupted reference intervals")
    result = [
        clip_for(source, weights, *items[i], i, values, events, g1=g1) for i in ids
    ]
    return report, result


def describe(c):
    rows = []
    for t, ms in enumerate(c.clock):
        values = []
        for j in (1, 2):
            gap = c.mesh_mm[j, t]
            values.append(
                dict(
                    finger_n=float(c.force[j, t]),
                    min_tip_n=float(c.tips[j, t].min()),
                    normal_mm=float(gap) if np.isfinite(gap) else None,
                    collider_mm=float(c.gap_mm[j, t]),
                    speed_mm_s=float(np.linalg.norm(c.velocity[j, t]) * 1000),
                )
            )
        rows.append(dict(ms=float(ms), values=values))
    return dict(
        name=c.name,
        index=c.index,
        finger=c.finger,
        start_ms=c.start,
        step_ms=c.step_ms,
        radius_m=c.radius,
        focus=c.focus,
        lost_ms=c.lost_ms,
        floor_n=c.floor_n,
        displacement_mm=c.displacement_mm,
        max_error_m_s=c.max_error,
        rows=rows,
    )
