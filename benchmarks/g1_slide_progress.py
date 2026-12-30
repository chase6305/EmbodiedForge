"""Measure sliding at every pickup checkpoint on the same developer grid."""

import numpy as np
from g1_support_cases import COUNT
from g1_support_continuity import QUICK_UPDATES

from embodiedforge.basketball.finger_loads import THRESHOLD_N, sustained
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.tip_motion import path_stats
from embodiedforge.runtime.hashing import file_sha256

START = len(QUICK_UPDATES)
FIELDS = (
    "loaded_tip_samples",
    "sliding_mean_mm_s",
    "sliding_weighted_mm_s",
    "sliding_peak_mm_s",
    "longest_tip_path_mm",
    "right_index_path_mm",
    "longest_ms",
    "longest_over_half_n_ms",
    "longest_over_one_n_ms",
    "best_150ms_floor_n",
)


def measures(tips, velocity):
    """Reduce actual distal contacts, independently of phalanx loads."""
    columns = path_stats(tips, velocity)
    columns.update(sustained(tips.min(axis=(-1, -2))))
    speed = np.linalg.norm(velocity[..., 1, 0, :], axis=-1) * 1000
    columns["right_index_path_mm"] = (speed * (tips[..., 1, 0] > THRESHOLD_N)).sum(
        axis=-1
    ) * DT
    return np.stack([columns[key] for key in FIELDS], axis=-1)


def describe(data, versions):
    """Select a typical change and two difficult cases, prior to rendering.

    Compare the last quick pickup with the last sliding pass. Neither
    includes the subsequent launch correction. Keep the last two rows
    of each trial (complete pickups) separate in the summary.
    """
    if (
        data.shape != (COUNT, len(versions), len(FIELDS))
        or len(versions) - 3 <= START
        or not np.isfinite(data).all()
        or (data < 0).any()
    ):
        raise ValueError("Expected the full sliding checkpoint grid")
    previous = data[:, START]
    current = data[:, -3]
    delta = current - previous
    j = FIELDS.index("sliding_weighted_mm_s")
    k = FIELDS.index("longest_ms")
    selected = dict(
        typical=int(np.argmin(abs(delta[:, j] - np.median(delta[:, j])))),
        fastest=int(np.argmax(current[:, j])),
        shortest=int(np.argmin(current[:, k])),
    )
    stats = {}
    for name, columns in zip(versions, data.transpose(1, 2, 0), strict=True):
        stats[name] = {
            key: dict(
                mean=float(values.mean()),
                min=float(values.min()),
                max=float(values.max()),
                median=float(np.median(values)),
                p95=float(np.percentile(values, 95)),
            )
            for key, values in zip(FIELDS, columns, strict=True)
        }
    return dict(
        fields=list(FIELDS),
        summary=stats,
        selected=selected,
        comparison=[versions[START], versions[-3]],
        slower=int((delta[:, j] < 0).sum()),
        shorter=int((delta[:, k] < 0).sum()),
        slower_and_at_least_as_long=int(((delta[:, j] < 0) & (delta[:, k] >= 0)).sum()),
    )


def verify(folder, report):
    path = folder / "sliding.npy"
    info = report["sliding"]
    if file_sha256(path) != info["sha256"]:
        raise ValueError("Modified checkpoint sliding series")
    data = np.load(path, allow_pickle=False)
    if info != {"sha256": info["sha256"], **describe(data, report["versions"])}:
        raise ValueError("Inconsistent checkpoint sliding summaries")
    return data
