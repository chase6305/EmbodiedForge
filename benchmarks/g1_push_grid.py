"""Select synchronized right-hand releases and verify every displayed push."""

import numpy as np

from embodiedforge.basketball.finger_loads import PUSH, THRESHOLD_N
from embodiedforge.basketball.scene import DT

COUNT = 16
FIRST, END = PUSH
MS = round(DT * 1000)
DURATION = (END - FIRST) * MS


def weakest(scores):
    """Lock the initial ranking even if different cases become weak later."""
    if len(scores) < COUNT:
        raise ValueError("Expected at least sixteen pressure trials")

    def key(i):
        shot = scores[i]
        return (
            shot["push_pair_ms"],
            shot["min_weaker_finger_n"],
            -shot["right_peak_digit_n"],
            i,
        )

    return sorted(range(len(scores)), key=key)[:COUNT]


def steps(last):
    if last < 3:
        raise ValueError("At least three pressure updates are needed for the grid")
    return [*sorted({0, 1, 2, 3, (last + 1) // 2, last}), None]


def focus(initial):
    """Freeze the same tick in every panel, including the final ONNX shot."""
    if initial.shape != (COUNT, END - FIRST, 2):
        raise ValueError("Expected the two tip forces across the full push")
    weak = initial.min(axis=-1)
    failures = (weak < THRESHOLD_N).sum(0)
    return FIRST + min(
        range(END - FIRST), key=lambda q: (-failures[q], weak[:, q].min(), q)
    )


def check_grid(rows, selected, readings, gaps):
    """Cross-check the 16 visible traces with summaries of the 128 trials."""
    if (
        not rows
        or selected != weakest(rows[0]["shots"])
        or readings.shape != (len(rows), COUNT, END - FIRST, 2)
        or gaps.shape != readings.shape
        or not np.isfinite(readings).all()
        or not np.isfinite(gaps).all()
        or (readings < 0).any()
        or (gaps[readings > 1e-6] > 1e-4).any()
    ):
        raise ValueError("Inconsistent contact grid or separated loaded tip")
    for entry, force in zip(rows, readings, strict=True):
        group = entry["shots"]
        summary = entry["summary"]
        if (
            len(group) != 128
            or sum(x["push_pair_ms"] == DURATION for x in group) != summary["full"]
            or sum(x["swish"] and x["valid"] for x in group) != summary["valid_swishes"]
            or min(x["min_weaker_finger_n"] for x in group) != summary["min_n"]
            or min(x["push_pair_ms"] for x in group) != summary["worst_ms"]
            or max(x["right_peak_digit_n"] for x in group) != summary["peak_n"]
        ):
            raise ValueError("Inconsistent pressure group totals")
        for i, tips in zip(selected, force, strict=True):
            duration = MS * np.sum((tips >= THRESHOLD_N).all(1))
            if (
                duration != group[i]["push_pair_ms"]
                or abs(tips.min() - group[i]["min_weaker_finger_n"]) > 1e-6
            ):
                raise ValueError("Finger loads disagree with pressure trial")


def schedule(rows, tick):
    """Use actual 2 ms ticks in close-up and every tenth tick in wide shots."""
    final = len(rows) - 1
    for index in range(len(rows)):
        if index == 0:
            yield 0, "wide", range(0, 930, 10), 920, 26
        yield (
            index,
            "hand",
            range(FIRST - 12, END + 12),
            tick,
            85 if index in (0, final) else 51,
        )
        if index == final:
            yield final, "wide", range(0, 930, 10), 920, 55
