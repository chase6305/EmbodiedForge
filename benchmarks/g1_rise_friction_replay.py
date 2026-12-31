"""Bind film observations to native contact rows on all three solver clocks."""

import json
from types import SimpleNamespace

import audit_g1_rise_friction as audit
import mujoco as mj
import numpy as np
from g1_lift_storage import verify_samples
from g1_pickup_slip import verify_contact, visible_gaps
from g1_support_sensors import TIPS, patch_forces, tip_motion
from render_g1_rise import NAMES

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.hashing import file_sha256


def unpack(measured, report):
    path = measured / "readings.npy"
    verify_samples(path, report["readings_sha256"])
    data = np.load(path, allow_pickle=False)
    start = 0
    blocks = []
    cases = []
    for i in range(21):
        for f in (1, 2, 4):
            end = start + f * (audit.END - audit.START)
            cases.append(dict(profile=i, substeps=f, slot=i % 3, start=start, stop=end))
            blocks.append((data[start:end], f))
            start = end
    if (
        data.shape != (start, len(report["update_hashes"]), len(SIDES), len(SUPPORT))
        or data.dtype != audit.TYPE
        or cases != report["cases"]
        or audit.summary(blocks) != report["first"]
        or audit.summary(blocks, full=True) != report["full"]
    ):
        raise ValueError("Incomplete friction replay, changed slots or statistics")
    return blocks


def segments(blocks):
    """Report the acceleration and release approach separately with equal reset weights."""
    summaries = []
    for early in (True, False):
        pieces = []
        for a, f in blocks:
            cut = (audit.SPLIT - audit.START) * f
            pieces.append((a[:cut] if early else a[cut:], f))
        stats = audit.summary(pieces, full=True)
        summaries.append([stats[0], stats[-1]])
    return summaries


# Compare all four load transfers, including the later phase where switching
# fingers sooner can increase friction utilization.
SECTIONS = ((0, 1, 2), (0, 0, 0), (1, 1, 0), (1, 0, 2), (1, 1, 1))


def extract(model, samples, data, phase, hand, digit, g1):
    split = audit.SPLIT - audit.START
    indices = slice(0, split) if phase == 0 else slice(split, None)
    x, u, raw = [np.stack([v[k][indices] for v in samples]) for k in (0, 1, 2)]
    tips = patch_forces(raw)[..., TIPS]
    motion, gap = tip_motion(model, raw)
    vel = motion[:, :, hand, digit]
    load = tips[:, :, hand, digit]
    evidence = data[indices][:, [0, -1], hand, digit].T
    np.testing.assert_allclose(evidence["normal_n"], load, rtol=1e-6, atol=1e-5)
    active = load > THRESHOLD_N
    speed = np.linalg.norm(vel, axis=-1) * 1000
    np.testing.assert_allclose(
        evidence["speed_mm_s"][active], speed[active], atol=1e-6, rtol=1e-6
    )
    errors = [
        verify_contact(model, x[j], u[j], hand, digit, load[j], vel[j])
        for j in range(2)
    ]
    clip = SimpleNamespace(
        phase=phase,
        side=hand,
        digit=digit,
        finger=("左" if not hand else "右") + NAMES[digit],
        poses=x[:, :, 1 : 1 + model.nq],
        radius=float(model.geom("ball").size[0]),
        tips=tips,
        force=load,
        velocity=vel,
        gap_mm=gap[:, :, hand, digit] * 1000,
        time=np.arange(audit.START, audit.END)[indices] * DT * 1000,
        speed=np.where(active, speed, 0.0),
        utilization=evidence["utilization"],
        shear=evidence["shear_n"],
        max_error=max(errors),
    )
    clip.mesh_mm = visible_gaps(clip, g1, include_first=True)
    clip.travel = np.cumsum(clip.speed, axis=1) * DT
    # Freeze at each run's fastest sample, keeping both sides synchronized.
    clip.peaks = clip.speed.argmax(axis=1).tolist()
    return clip


def load(initial, folder, *, g1=None):
    root = folder / "friction"
    report = json.loads((root / "run.json").read_bytes())
    paths = [folder / "updates", folder / "tail"]
    if len(report["update_hashes"]) == 3:
        paths.insert(1, initial / "rise_transfer/tail")
    source, weights, hashes = audit.load(initial, paths)
    for p in paths[1:]:
        parent = json.loads((p / "run.json").read_bytes())["tail"]["parent_run_sha256"]
        if parent != hashes[0]:
            raise ValueError("Different initial pickup for this late control fit")
    if (
        report["kind"] != "g1-rise-friction"
        or not report["development"]
        or report["population"] != "center"
        or report["mujoco"] != mj.__version__
        or report["dt"] != DT
        or report["near_limit"] != audit.NEAR_LIMIT
        or report["threshold_n"] != THRESHOLD_N
        or report["start"] != audit.START
        or report["stop"] != audit.END
        or report["split"] != audit.SPLIT
        or report["tips"] != list(SUPPORT)
        or report["hands"] != list(SIDES)
        or report["teacher_policy_sha256"] != file_sha256(source.parent / "policy.onnx")
        or report["court_sha256"] != file_sha256(source)
        or hashes != report["update_hashes"]
    ):
        raise ValueError(
            "Expected the same lift, launch teacher and centered friction audit"
        )
    blocks = unpack(root, report)
    samples = []

    def observe(model, x, u, s, a):
        samples.append((x, u, s, model))

    native = audit.matched(source, [weights[0], weights[-1]], 0, 1, observer=observe)
    for key in audit.TYPE.names:
        np.testing.assert_allclose(
            native[key], blocks[0][0][key][:, [0, -1]], rtol=1e-6, atol=1e-6
        )
    clips = [extract(samples[0][-1], samples, native, *spec, g1) for spec in SECTIONS]
    return report, segments(blocks), clips
