"""Match G1 contact evaluations by reset, motor delay and encoder slot.

Never assume equal result counts imply the same trials. Compare all physical
inputs, without requiring encoder readings or states to stay unchanged.
"""

import argparse
import json
from pathlib import Path

import evaluate_g1_hold as ev
import numpy as np
from g1_ball_trials import SHOTS
from g1_lift_storage import verify_samples

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PHYSICAL = ("target", "dynamic", "offset", "lag", "shift")


def read(path):
    return json.loads(path.read_bytes())


def inputs(folder):
    source = folder / "run.json"
    sha = file_sha256(source)
    report = read(source)
    cfg = read(folder / "selection.json")
    if (
        cfg["kind"] != "g1-continuous-hold-evaluation"
        or not cfg["keep_launch"]
        or cfg["policy"] != cfg["files"]["policy.onnx"]
        or cfg["groups"] != ev.select(cfg["split"], list(cfg["groups"]), cfg["limit"])
        or any(report[k] != v for k, v in cfg.items())
    ):
        raise ValueError("Expected a full selection with stored launches")
    info = dict(policy=cfg.pop("policy"), sha256=sha)
    files = cfg.pop("files")
    cfg["court"] = files["court.xml"]
    return report, cfg, info


def scores(folder, report, group):
    path = folder / f"{group}.npy"
    verify_samples(path, report["sha256"][group])
    data = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        data.shape != (len(report["groups"][group]), SHOTS)
        or ev.summary(data["score"]) != report["details"][group]
    ):
        raise ValueError("Scores differ from the original group report")
    return data


def match(before, after):
    if before.shape != after.shape or before.dtype != after.dtype:
        raise ValueError("Different trial layouts")
    for key in PHYSICAL:
        x = before["launch"][key]
        if not np.isfinite(x).all() or not np.array_equal(x, after["launch"][key]):
            raise ValueError(f"Different physical inputs in {key}")


def crossed(a, b):
    if a.shape != b.shape or a.dtype != bool or b.dtype != bool:
        raise ValueError("Expected two aligned rejection masks")
    return dict(
        shots=a.size,
        passed_both=int((~a & ~b).sum()),
        fixed=int((a & ~b).sum()),
        regressed=int((~a & b).sum()),
        failed_both=int((a & b).sum()),
    )


def compare(before, after, output):
    a, cfg, initial = inputs(before)
    b, other, current = inputs(after)
    if cfg != other:
        raise ValueError("Different profiles, geometry or clocks")
    old, new = [], []
    groups = {}
    cases = []
    for group, indices in cfg["groups"].items():
        first = scores(before, a, group)
        last = scores(after, b, group)
        match(first, last)
        x = first["score"].copy()
        y = last["score"].copy()
        old.append(x.ravel())
        new.append(y.ravel())
        flags = [ev.failures(v) for v in (x, y)]
        u, v = [np.logical_or.reduce(list(f.values())) for f in flags]
        groups[group] = crossed(u, v)
        for i, j in zip(*np.nonzero(u | v), strict=True):
            left, right = [[k for k, mask in f.items() if mask[i, j]] for f in flags]
            cases.append(
                dict(
                    group=group,
                    profile=indices[i],
                    slot=int(j),
                    before=left,
                    after=right,
                )
            )
    x, y = map(np.concatenate, (old, new))
    if ev.summary(x) != a["total"] or ev.summary(y) != b["total"]:
        raise ValueError("Inconsistent trial totals")
    u, v = map(ev.failures, (x, y))

    def rejected(masks):
        return np.logical_or.reduce(list(masks.values()))

    total = crossed(rejected(u), rejected(v))
    if initial["sha256"] != file_sha256(before / "run.json") or current[
        "sha256"
    ] != file_sha256(after / "run.json"):
        raise ValueError("Input reports changed")
    result = dict(
        kind="g1-contact-pairs",
        before=initial,
        after=current,
        split=cfg["split"],
        dt=cfg["dt"],
        physical=PHYSICAL,
        groups=groups,
        total=total,
        checks={k: crossed(u[k], v[k]) for k in u},
        cases=cases,
    )
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "baseline.json", a)
    write_json(output / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output"):
        parser.add_argument(key, type=Path)
    print(compare(**vars(parser.parse_args()))["total"])
