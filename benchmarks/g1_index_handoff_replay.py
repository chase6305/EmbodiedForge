"""Select and physically reconstruct both gains and losses at the handoff."""

import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import record_g1_index_handoff as measure
import torch
from g1_lift_storage import verify_samples
from g1_pickup_slip import visible_gaps

from embodiedforge.basketball.finger_loads import PUSH, SUPPORT, THRESHOLD_N
from embodiedforge.basketball.motion import SPOTS, Spot
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.hashing import file_sha256


def select(table):
    """First cover a standard shot. Vary force onset and retain an adverse case."""
    stats = measure.scores(table)
    reference = len(SPOTS)
    if table.ndim != 4 or len(table) < reference or table.shape[1] < 2:
        raise ValueError("Missing reference spots or pressure checkpoints")
    gain = np.diff(stats["lead_ms"][:, [0, -1]], axis=1).ravel()
    peak = stats["index_peak_mm_s"]
    first = int(peak[:reference, 0].argmax())
    picks = [(first, "初始食指滑速峰值最高的标准球")]
    if len(table) == reference:
        return picks
    varied = np.arange(reference, len(table))
    faster = peak[:, 0] - peak[:, -1]
    # Prefer a longer uninterrupted lead, then lower surface speed.
    best = int(varied[np.lexsort((-faster[varied], -gain[varied]))[0]])
    label = "双指更早接力" if gain[best] > 0 else "扰动下的接力"
    picks.append((best, label))
    left = varied[varied != best]
    if not len(left):
        return picks
    shorter = stats["push_ms"][:, 0] - stats["push_ms"][:, -1]
    path = stats["push_path_mm"][:, -1] - stats["push_path_mm"][:, 0]
    for change, title in (
        (shorter, "后续双指推球时间缩短"),
        (-gain, "连续接力时间缩短"),
        (-faster, "食指滑速峰值升高"),
        (path, "推球时两指滑程增加"),
    ):
        i = int(left[change[left].argmax()])
        if change[i] > 0:
            picks.append((i, title))
            break
    else:
        i = int(left[peak[left, -1].argmax()])
        picks.append((i, "复查剩余的高速接触"))
    return picks


def focus(rows):
    """Prefer the first differing pair state, then the largest speed change."""
    start = measure.TAKE.start
    pair = rows[[0, -1], measure.TAKE, :2]
    active = pair["normal_n"] > THRESHOLD_N
    differs = np.flatnonzero(active.all(-1)[0] != active.all(-1)[1])
    if len(differs):
        return start + int(differs[0])
    speed = pair["speed_mm_s"] * active
    return start + int(np.abs(speed[1, :, 0] - speed[0, :, 0]).argmax())


def clip(index, label, actors, run, expected, g1):
    trial = run["trials"][index]
    samples, outcomes, poses = measure.sequence(actors, trial, capture=True)
    np.testing.assert_array_equal(samples, expected)
    if outcomes != run["outcomes"][index]:
        raise ValueError("Pressure replay outcome changed")
    c = SimpleNamespace(
        name=trial["spot"]["name"],
        index=index,
        title=label,
        focus=focus(samples),
        delay=trial["delay"],
        radius=trial["radius"],
        spot=Spot(**trial["spot"]),
        side=1,
        poses=poses,
        samples=samples,
        tips=samples["normal_n"],
        gaps=samples["gap_mm"],
        speed=samples["speed_mm_s"],
        clock=measure.FRAME_MS
        * (np.arange(measure.FIRST, measure.STOP) + trial["delay"]),
        scores=measure.scores(samples),
    )
    # Evaluate both real hand meshes on each fingertip normal and every
    # pulse update. Do not fill in a missing, occluded ray during flight.
    c.mesh = np.empty_like(c.gaps[..., :2])
    for digit in (0, 1):
        detail = SimpleNamespace(
            radius=c.radius,
            poses=poses,
            side=1,
            digit=digit,
            gap_mm=c.gaps[..., digit],
            force=c.tips[..., digit],
        )
        c.mesh[..., digit] = visible_gaps(detail, g1, include_first=True)
    if not np.isfinite(c.mesh[:, c.focus]).all():
        raise ValueError("Missing original mesh at the contact comparison")
    return c


def load(teacher, pulses, measured, deployment=None, *, g1=None):
    torch.set_num_threads(1)
    meta = measured / "run.json"
    digest = file_sha256(meta)
    run = json.loads(meta.read_bytes())
    if (
        run.get("kind") != "g1-index-handoff"
        or run["development"] is not True
        or run["mujoco"] != mj.__version__
        or run["first"] != measure.FIRST
        or run["stop"] != measure.STOP
        or run["push"] != list(PUSH)
        or run["dt"] != DT
        or run["threshold_n"] != THRESHOLD_N
        or run["tips"] != list(SUPPORT)
        or json.loads(json.dumps(list(measure.resets(run["seed"], run["count"]))))
        != run["trials"]
    ):
        raise ValueError("Expected a matching pressure replay and native clocks")
    verify_samples(pulses / "run.json", run["pulses_sha256"])
    actors, spec = measure.snapshots(teacher, pulses, deployment)
    if any(run[k] != v for k, v in spec.items()):
        raise ValueError("The pressure checkpoints or deployment changed")
    path = measured / "samples.npy"
    verify_samples(path, run["samples_sha256"])
    data = np.load(path, allow_pickle=False)
    rows = run["outcomes"]
    expected = (
        len(run["trials"]),
        len(actors),
        measure.STOP - measure.FIRST,
        len(SUPPORT),
    )
    if data.shape != expected or data.dtype != measure.SAMPLE or len(rows) != len(data):
        raise ValueError("Missing pressure replays or fingertips")
    split = len(SPOTS)
    groups = dict(reference=measure.summarize(data[:split], rows[:split]))
    if len(data) > split:
        groups["varied"] = measure.summarize(data[split:], rows[split:])
    if groups != run["groups"]:
        raise ValueError("Inconsistent finger load or slip summary")
    clips = [clip(i, label, actors, run, data[i], g1) for i, label in select(data)]
    verify_samples(meta, digest)
    return run, clips
