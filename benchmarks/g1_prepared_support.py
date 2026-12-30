"""Combine an early support spline with a separately fitted rise.

The preset remains unchanged. Pose 36 may affect commands from tick 44,
so every later reading, in particular the decision at 132, must be fresh.
Keep this path distinct from the late-only rise and its reusable prefixes.
"""

import json
from functools import cache
from shutil import copyfile

import mujoco as mj
import numpy as np
from g1_lift_readout import load_weights, support_window
from g1_lift_storage import verify_samples, write_array
from g1_rise import WINDOW, load_update
from g1_rise_design import GAINS, expand, tail_nodes, tail_parent
from scipy.interpolate import BSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SPAN = grip.LIFT.start - WINDOW.start
LIMIT = 0.024
KIND = "g1-prepared-support"


@cache
def design():
    """Ten measured support modes share a cubic basis on the two arms."""
    knots = [0.0] * 4 + [4, 9, 15, 22, 31, 43, 55, 68, 81, 92] + [SPAN] * 4
    t = np.arange(SPAN)

    def fade(x):
        x = x.clip(0, 1)
        return x * x * (3 - 2 * x)

    pulse = BSpline(knots, np.eye(len(knots) - 4), 3)(t)[:, 1:-1]
    pulse *= fade((t - WINDOW.preset + 1) / 6)[:, None]
    pulse *= fade((SPAN - t) / 13)[:, None]
    basis = np.zeros((SPAN, 29, pulse.shape[1] * 14))
    basis[:, 15:] = np.einsum("tk,ij->tikj", pulse, np.eye(14)).reshape(SPAN, 14, -1)
    basis.flags.writeable = False
    return basis


def check_pair(old, new):
    """Only the two arm waveforms after the measured prefix may differ."""
    if (
        old.keys() != new.keys()
        or "support_waves" not in old
        or support_window(old) != WINDOW
        or support_window(new) != WINDOW
    ):
        raise ValueError("Mismatched prepared pickup")
    for key, value in old.items():
        other = new[key]
        if key == "support_waves":
            if (
                value.shape != other.shape
                or not np.isfinite(other).all()
                or other[:, -1].any()
                or not np.array_equal(value[:, :, :3], other[:, :, :3])
            ):
                raise ValueError("Invalid arm support")
            value, other = value[:, : WINDOW.preset], other[:, : WINDOW.preset]
        if not np.array_equal(value, other):
            raise ValueError(f"Changed preset or pickup sensor in {key}")


def check_reset(current, previous):
    """A fresh comparison must reproduce all inputs up to pose 36 exactly."""
    if (
        current.shape != previous.shape
        or current.dtype != previous.dtype
        or any(
            not np.array_equal(current[k], previous[k])
            for k in ("target", "lag", "offset", "shift", "dynamic")
        )
        or any(
            not np.array_equal(
                current[k][..., : WINDOW.width], previous[k][..., : WINDOW.width]
            )
            for k in ("angles", "nominal_angles")
            if k in current.dtype.names
        )
    ):
        raise ValueError("Different reset or support decision before tick 44")


def combine(old, early, late, gain):
    """Use a convex interpolation on the early update only."""
    basis = design()
    waves = old["support_waves"]
    if (
        not 0 < gain <= 1
        or early.shape != (len(waves), basis.shape[-1])
        or not np.isfinite(early).all()
        or np.abs(early).max() > LIMIT
    ):
        raise ValueError("Invalid early support amplitudes")
    proposal = waves.copy()
    for row, nodes in zip(proposal, early, strict=True):
        row[:SPAN] += (basis @ nodes)[:, 12:]
    new = expand(old, late)
    new["support_waves"] += gain * (proposal - waves)
    check_pair(old, new)
    return new


def tail_history(folder, info):
    """Reconstruct and check all late changes from their measured parent."""
    fit = info["tail"]
    verify_samples(folder / "parent.json", fit["parent_run_sha256"])
    parent = json.loads((folder / "parent.json").read_bytes())
    if (
        "tail" in parent
        or fit.get("frozen_until") != LIFT.stop
        or any(
            parent.get(key) != info[key]
            for key in info.keys() - {"tail", "late_sha256", "lift_sha256"}
        )
    ):
        raise ValueError("Mismatched parent of the late arm correction")
    verify_samples(folder / "parent_late.npy", parent["late_sha256"])
    verify_samples(folder / "corrections.npy", fit["corrections_sha256"])
    prior = np.load(folder / "parent_late.npy", allow_pickle=False)
    steps = np.load(folder / "corrections.npy", allow_pickle=False)
    if (
        steps.ndim != 3
        or len(steps) < 2
        or steps[0].any()
        or [h["update"] for h in fit["history"]] != list(range(1, len(steps)))
        or fit["shots"] != sum(len(c["slots"]) for c in fit["cases"])
    ):
        raise ValueError("Incomplete late arm history")
    ridge = fit.get("tail_ridge")
    prior = tail_parent(prior, ridge)
    if ridge is not None:
        if not fit.get("rolling") or not np.allclose(
            [h.get("ridge", np.nan) for h in [fit["initial"], *fit["history"]]],
            ridge * np.square(steps[:, GAINS:]).sum(axis=(1, 2)),
            rtol=1e-12,
            atol=0,
        ):
            raise ValueError("Mismatched late encoder regularization")
    share_load = fit.get("share_load", False)
    if type(share_load) is not bool or (share_load and not fit.get("rolling")):
        raise ValueError("Invalid late load sharing mode")
    return [tail_nodes(prior, z, share_load=share_load) for z in steps]


def load_prepared(folder, source, previous_sha256):
    info = json.loads((folder / "run.json").read_bytes())
    if (
        info.get("kind") != KIND
        or info.get("deployment") is not False
        or info.get("mujoco") != mj.__version__
        or info.get("court_sha256") != file_sha256(source)
        or info.get("before_sha256") != previous_sha256
        or info.get("timing") != grip.lift_contract()
        or info.get("support_timing") != WINDOW.contract()
        or not info.get("rise_run_sha256")
        or not info.get("support_run_sha256")
    ):
        raise ValueError("Mismatched prepared support experiment")
    files = {
        "previous.npz": "before",
        "early.npy": "early",
        "late.npy": "late",
        "lift.npz": "lift",
    }
    for name, key in files.items():
        verify_samples(folder / name, info[key + "_sha256"])
    old = load_weights(folder / "previous.npz")
    new = load_weights(folder / "lift.npz")
    early = np.load(folder / "early.npy", allow_pickle=False)
    late = np.load(folder / "late.npy", allow_pickle=False)
    expected = combine(old, early, late, info["gain"])
    if "tail" in info:
        nodes = tail_history(folder, info)
        if not np.array_equal(late, nodes[-1]):
            raise ValueError("Late support differs from its final correction")
        initial = combine(old, early, nodes[0], info["gain"])
        stop = LIFT.stop - WINDOW.start
        if not np.array_equal(
            initial["support_waves"][:, :stop], new["support_waves"][:, :stop]
        ):
            raise ValueError("Changed the six-tip interval during the rise")
    check_pair(old, new)
    if not np.allclose(
        expected["support_waves"], new["support_waves"], atol=2e-14, rtol=0
    ):
        raise ValueError("Inconsistent prepared support reconstruction")
    return [old, new], info


def save_tail(parent, folder, source, original, config, digest, corrections, record):
    """Create a self-contained prepared lift with replayable late corrections."""
    prior = np.load(parent / "late.npy", allow_pickle=False)
    early = np.load(parent / "early.npy", allow_pickle=False)
    final = tail_nodes(
        tail_parent(prior, record.get("tail_ridge")),
        corrections[-1],
        share_load=record.get("share_load", False),
    )
    current = combine(original, early, final, config["gain"])
    if file_sha256(parent / "run.json") != digest:
        raise ValueError("Parent changed during the late rise fit")
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("previous.npz", "early.npy"):
        copyfile(parent / name, folder / name)
    copyfile(parent / "late.npy", folder / "parent_late.npy")
    copyfile(parent / "run.json", folder / "parent.json")
    np.savez(folder / "lift.npz", **current)
    write_json(
        folder / "run.json",
        dict(
            config,
            lift_sha256=file_sha256(folder / "lift.npz"),
            late_sha256=write_array(folder / "late.npy", final),
            tail=dict(
                **record,
                frozen_until=LIFT.stop,
                parent_run_sha256=digest,
                corrections_sha256=write_array(folder / "corrections.npy", corrections),
            ),
        ),
    )
    load_prepared(folder, source, config["before_sha256"])


def check_lineage(fitted, info, rise_hash):
    """Only standalone splines from before the joint fit may lack provenance."""
    # Older support splines were fitted independently of the late wave.
    # Every recorded joint fit must name its actual rise and training set.
    independent = "updates_sha256" not in fitted and "cases" not in fitted
    if (
        fitted.get("kind") != "g1-early-support"
        or fitted.get("mujoco") != mj.__version__
        or fitted.get("court_sha256") != info["court_sha256"]
        or fitted.get("before_sha256") != info["before_sha256"]
        or fitted.get("support_timing") != WINDOW.contract()
        or fitted.get("pairs_sha256", info["pairs_sha256"] if independent else None)
        != info["pairs_sha256"]
        or fitted.get("rise_run_sha256", rise_hash if independent else None)
        != rise_hash
        or not fitted.get("history")
    ):
        raise ValueError("Expected a matching early support fit")


def compose(source, support, rise, output, *, gain):
    """Bind both fits to the original pickup, court, and sensor schedule."""
    initial = file_sha256(rise / "previous.npz")
    (old, _), info = load_update(rise, source, initial)
    rise_hash = file_sha256(rise / "run.json")
    fit_hash = file_sha256(support / "run.json")
    fitted = json.loads((support / "run.json").read_bytes())
    check_lineage(fitted, info, rise_hash)
    verify_samples(support / "nodes.npy", fitted["nodes_sha256"])
    early = np.load(support / "nodes.npy", allow_pickle=False)
    late = np.load(rise / "nodes.npy", allow_pickle=False)[-1]
    new = combine(old, early, late, gain)
    verify_samples(rise / "nodes.npy", info["nodes_sha256"])
    if rise_hash != file_sha256(rise / "run.json") or fit_hash != file_sha256(
        support / "run.json"
    ):
        raise ValueError("Prepared support inputs changed during assembly")
    output.mkdir(parents=True, exist_ok=False)
    copyfile(rise / "previous.npz", output / "previous.npz")
    np.savez(output / "lift.npz", **new)
    write_json(
        output / "run.json",
        dict(
            kind=KIND,
            deployment=False,
            mujoco=mj.__version__,
            gain=gain,
            court_sha256=info["court_sha256"],
            pairs_sha256=info["pairs_sha256"],
            before_sha256=initial,
            timing=grip.lift_contract(),
            support_timing=WINDOW.contract(),
            teacher_policy_sha256=info["teacher_policy_sha256"],
            rise_run_sha256=rise_hash,
            support_run_sha256=fit_hash,
            early_sha256=write_array(output / "early.npy", early),
            late_sha256=write_array(output / "late.npy", late),
            lift_sha256=file_sha256(output / "lift.npz"),
        ),
    )
    load_prepared(output, source, initial)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "support", "rise", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--gain", type=float, required=True)
    compose(**vars(parser.parse_args()))
