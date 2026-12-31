"""Score a pre-release choice using paired trials and verify both paths in MuJoCo."""

import argparse
import json
from pathlib import Path

import audit_g1_substeps as court
import numpy as np
from audit_g1_shot_styles import evaluate
from summarize_g1_shot_styles import load, summary

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot
from embodiedforge.runtime.hashing import file_sha256


def paired(base, styled, choice):
    if not (len(base) == len(styled) == len(choice)):
        raise ValueError("Mismatched trial counts")
    for i, (a, b, c) in enumerate(zip(base, styled, choice, strict=True)):
        if (
            a["slot"] != i
            or a["slot"] != b["slot"]
            or a["substeps"] != b["substeps"]
            or a["trial"] != b["trial"]
        ):
            raise ValueError("Expected paired G1 replays")
        yield a if c else b


def load_trace(actor, row):
    """Follow an observed loss of support at both fine integration rates."""
    traces = []
    for f in (2, 4):
        result, tr = court.shoot(actor, row["trial"], f, court="arena", record=True)
        if (
            f == row["substeps"]
            and result["min_foot_load_n"] != row["shot"]["min_foot_load_n"]
        ):
            raise ValueError("Unreproduced loss of support")
        k, side = np.unravel_index(tr.feet.argmin(), tr.feet.shape)
        t0 = max(0, k - 16 * f)
        traces.append(
            dict(
                dt_ms=2 / f,
                start_ms=t0 * 2 / f,
                minimum_n=float(tr.feet[k, side]),
                minimum_ms=float(k * 2 / f),
                side=("left", "right")[side],
                zero_ms=float(np.count_nonzero(tr.feet[:, side] == 0) * 2 / f),
                loads_n=tr.feet[t0 : k + 16 * f + 1].round(5).tolist(),
            )
        )
    return traces


def fresh(folder, models, parent, style, actor=None, table=None):
    """Compare new trials with and without the fallback, on the same disturbances."""
    requested = []
    guarded = []
    events = []
    for hand in ("right", "left"):
        meta, rows = load(folder / style / hand, parent)
        if (
            meta["hand"] != hand
            or not meta["boundary"]
            or meta["seed"] != 295011
            or len(rows) != 512
            or meta["guard"] != file_sha256(models / f"{style}-guard.npz")
            or meta["grid"] != file_sha256(models / f"{style}.npz")
        ):
            raise ValueError("Unexpected fallback trial configuration")
        for i, row in enumerate(rows):
            if row["slot"] != i or row["shot"]["fallback"] != ("requested_shot" in row):
                raise ValueError("Missing paired fallback record")
            requested.append(dict(row, shot=row.get("requested_shot", row["shot"])))
            guarded.append(row)
            if actor is not None and row["shot"]["min_foot_load_n"] == 0:
                policy = StyledShot(actor, table, left=hand == "left")
                events.append(dict(hand=hand, slot=i, traces=load_trace(policy, row)))
    return dict(
        events=events,
        guarded=summary(guarded),
        requested=summary(requested),
        fallback=sum(r["shot"]["fallback"] for r in guarded),
    )


def audit(bundle, root, models, readout, verify, new_cases=None):
    parent = file_sha256(bundle / "manifest.json")
    actor = Deployment(bundle) if verify else None
    report = {}
    for style in ("high", "direct", "spin"):
        grid = models / f"{style}.npz"
        guard = models / f"{style}-guard.npz"
        table = ReleaseTable.load(grid, bundle, guard=guard)
        result = dict(guard=file_sha256(guard))
        for split in ("holdout", "boundary"):
            all_shots = []
            original = []
            switches = 0
            for hand in ("right", "left"):
                key = f"{hand}-{split}"
                baseline, base = load(root / "base" / key, parent)
                meta, rows = load(root / style / key, parent)
                path = readout / f"{key}.npz"
                with np.load(path, allow_pickle=False) as z:
                    if (
                        z["parent"].item() != parent
                        or z["hand"].item() != hand
                        or meta["hand"] != hand
                        or baseline["hand"] != hand
                        or baseline["grid"] is not None
                        or z["seed"].item() != meta["seed"]
                        or meta["seed"] != baseline["seed"]
                        or z["boundary"].item() != (split == "boundary")
                        or meta.get("boundary", False) != (split == "boundary")
                        or baseline.get("boundary", False) != (split == "boundary")
                        or meta["grid"] != file_sha256(grid)
                        or meta.get("guard")
                        or baseline.get("guard")
                    ):
                        raise ValueError("Guard metadata mismatch")
                    # Score in the same single-observation arithmetic as the actor.
                    choices = np.array([table.gate(x) for x in z["features"]])
                selected = list(paired(base, rows, choices))
                checked = []
                if verify:
                    policy = StyledShot(actor, table, left=hand == "left")
                    for decision in (False, True):
                        for i in np.flatnonzero(choices == decision)[:2]:
                            row = selected[i]
                            actual = evaluate(
                                policy, row["trial"], row["substeps"], True, None
                            )
                            if (
                                actual.pop("fallback") != decision
                                or actual != row["shot"]
                            ):
                                raise ValueError(
                                    f"Guarded replay mismatch for {style} {key} {i}"
                                )
                            checked.append(int(i))
                result[key] = dict(
                    readout=file_sha256(path),
                    fallback=np.flatnonzero(choices).tolist(),
                    verified=checked,
                )
                all_shots.extend(selected)
                original.extend(rows)
                switches += int(choices.sum())
            result[split] = dict(
                summary(all_shots),
                fallback=switches,
                original_saturated=summary(original)["saturated"],
            )
        if new_cases is not None:
            result["fresh"] = fresh(new_cases, models, parent, style, actor, table)
        report[style] = result
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "root", "models", "readout"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--new-cases", type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), indent=2, allow_nan=False))
