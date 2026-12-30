"""Fit a bounded shooting-arm correction for the simulated 32 ms palm pad."""

import argparse
from pathlib import Path

import numpy as np
from audit_g1_palm_pad import TrimmedShot, court, replay

from embodiedforge.runtime.hashing import file_sha256


def conditions():
    # Nominal poses from both integration rates, then independent stress cases.
    spots = list(court.sample(0, 0, False))
    for f, indices in ((2, (0, 8, 3)), (4, (4, 11, 6))):
        for i in indices:
            yield spots[i], f
    for i, trial in enumerate(court.sample(12, 372625, True)):
        yield trial, 2 if i % 3 else 4


def metrics(row):
    return [
        row["free_forward_mm"],
        row["free_lateral_mm"],
        row["slip"]["through_release_mm"],
        row["peak_digit_n"],
        row["peak_demand_fraction"],
        row["min_foot_load_n"],
        row["six_floor_150ms_n"],
        row["pad_ms"],
        row["free_entry_deg"],
        row["backspin_rad_s"],
        row["slip"]["pair_loaded_ms"],
    ]


def sample(actor):
    # Milliradians. Central differences around the frozen adaptive controller.
    steps = np.eye(18) * 0.45
    probes = np.vstack((np.zeros(18), steps, -steps))
    rows = []
    for trial, f in conditions():
        values = []
        for delta in probes:
            pilot = TrimmedShot(actor, None, delta.reshape(3, 6))
            row, _ = replay(pilot, trial, f, 32, net=False)
            values.append(metrics(row))
        rows.append(values)
    return np.array(rows)


def solve(values, *, reduction, penalty, forward_scale):
    """Match release targets, penalizing loss of support and changes in style."""
    if values.shape != (18, 37, 11) or not np.isfinite(values).all():
        raise ValueError("Expected complete finite paired observations")
    base = values[:, 0, :]
    jac = (values[:, 1:19] - values[:, 19:]) / 0.9
    goal = np.zeros_like(base)
    goal[:, :2] = -base[:, :2]
    goal[:, 2] = -reduction
    goal[:, 3] = -0.2
    goal[:, 4] = -0.001
    scale = np.array([forward_scale, 4, 0.2, 0.7, 0.004, 2, 0.2, 10, 0.5, 0.35, 5])
    design = (jac / scale).transpose(0, 2, 1).reshape(-1, 18)
    normal = design.T @ design / len(values) + penalty * np.eye(18)
    rhs = design.T @ (goal / scale).ravel() / len(values)
    return np.linalg.solve(normal, rhs).round(4).reshape(3, 6)


def export(values, bundle, output):
    weights = solve(values, reduction=0.95, penalty=0.1, forward_scale=5)
    if abs(weights).max() > 4:
        raise ValueError("Fitted pulse exceeds the arm correction limit")
    with output.open("xb") as stream:
        np.savez_compressed(
            stream,
            weights=weights,
            parent=file_sha256(bundle / "manifest.json"),
            observations=values,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    export(sample(court.Deployment(args.bundle)), args.bundle, args.output)
