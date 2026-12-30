"""Compare a frozen G1 hand policy with its parent on the same unseen resets.

The two simulation clocks share each physical reset, including sensor noise.
Report paired changes per shot and the number of resets affected on either
clock. Free flight is only a screen. Actual baskets require the arena audit.
"""

import argparse
from pathlib import Path

import evaluate_g1_hold as hold
import g1_fine_grip_cases as cases
import numpy as np
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.grip_history import PREPARED_SUPPORT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def paired(left, right):
    """Retain changed (profile, slot) coordinates. Count each reset once."""
    if (
        left.ndim != 2
        or left.shape != right.shape
        or left.dtype != right.dtype
        or not left.size
        or len(left) % 2
    ):
        raise ValueError("Expected paired two-clock scores")
    before, after = [hold.failures(z) for z in (left, right)]
    changes = {}
    for flags in (before, after):
        flags["any_failure"] = np.logical_or.reduce(list(flags.values()))
    for name, a in before.items():
        b = after[name]
        changes[name] = {
            "resolved": np.argwhere(a & ~b).tolist(),
            "new": np.argwhere(~a & b).tolist(),
            "both": np.argwhere(a & b).tolist(),
        }

    def clocks(flags):
        a, b = flags["any_failure"][::2], flags["any_failure"][1::2]
        return dict(
            either=int((a | b).sum()),
            both=int((a & b).sum()),
            only_1ms=int((a & ~b).sum()),
            only_half_ms=int((b & ~a).sum()),
        )

    return dict(
        changes=changes,
        unique_resets=left.size // 2,
        before_clocks=clocks(before),
        after_clocks=clocks(after),
    )


def check_resets(left, right):
    """Only initial, policy-independent readings must coincide."""
    if left.shape != right.shape or not left.size:
        raise ValueError("Unpaired launch conditions")
    for name in ("target", "lag", "dynamic", "shift", "offset", "angles"):
        a, b = left[name], right[name]
        if name == "angles":
            n = PREPARED_SUPPORT.width
            a, b = a[..., :n], b[..., :n]
        if not np.isfinite(a).all() or not np.array_equal(a, b):
            raise ValueError(f"Unmatched {name} on the same solver clock")
        if name != "angles" and not np.array_equal(a[::2], a[1::2]):
            raise ValueError(f"Different {name} at the two solver clocks")


def compare(folder, parent, before, after, output):
    cfg = cases.read(folder / "frozen.json")
    if (
        cfg.get("kind") != "g1-fine-grip"
        or cfg.get("simulation_only") is not True
        or cfg["deploy"] != bundle_identity(folder / "deploy")
        or cfg["parent"] != file_sha256(parent / "frozen.json")
        or cfg["teacher"] != bundle_identity(parent / "deploy")
    ):
        raise ValueError("Changed policy or parent")
    keys = cases.sample([], validation=True)
    schedule = cfg["study"]
    if (
        schedule["profile_seed"] != cases.TEST_SEED
        or schedule["validation_profiles"] * 2 != len(keys)
        or schedule["launches_per_profile_per_clock"] != cases.trials.SHOTS
    ):
        raise ValueError("Different validation grid")
    records = []
    have_states = []
    for path, policy in [(before, "teacher"), (after, "deploy")]:
        doc = cases.read(path / "run.json")
        have_states.append(doc["launch"] is not None)
        records.append(cases.load(path, keys, cfg[policy], with_launch=have_states[-1]))
    if have_states[0] != have_states[1]:
        raise ValueError("Different recording detail")
    if have_states[0]:
        (left, x), (right, y) = records
        check_resets(x, y)
    else:
        left, right = records
    report = dict(
        kind="g1-grip-paired-validation",
        simulation_only=True,
        frozen=file_sha256(folder / "frozen.json"),
        parent=cfg["parent"],
        checked_initial_readings=have_states[0],
        scores=[file_sha256(p / "values.npy") for p in (before, after)],
        before=cases.summary(keys, left),
        after=cases.summary(keys, right),
        **paired(left, right),
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "parent", "before", "after", "output"):
        parser.add_argument(name, type=Path)
    result = compare(**vars(parser.parse_args()))
    for key in ("before", "after"):
        print(key, result[key]["all"]["failures"], result[key + "_clocks"])
