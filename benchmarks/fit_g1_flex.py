"""Recalibrate the G1 tactile predictor for a passive palm insert."""

import argparse
import json
from dataclasses import astuple
from functools import partial
from pathlib import Path

import fit_g1_cup as fit
import numpy as np
from g1_flex_pad import Insert, PassiveFingers, variants

from embodiedforge.runtime.hashing import file_sha256

INSERT = Insert(3, 1000, 3, 4, 0.25, 0.9, 0)


def sample(exp, policy, case, insert=INSERT):
    return fit.sample(
        exp,
        policy.parent,
        case,
        fit.wrist.inputs(case) @ policy.load,
        finger_type=partial(PassiveFingers, insert=insert),
    )


def save(output, base_path, **arrays):
    with output.open("xb") as f:
        np.savez_compressed(
            f, **arrays, insert=astuple(INSERT), base=file_sha256(base_path)
        )


def read(path, base_path):
    with np.load(path, allow_pickle=False) as f:
        if f["base"].item() != file_sha256(base_path) or not np.array_equal(
            f["insert"], astuple(INSERT)
        ):
            raise ValueError("Unexpected parent model or passive insert")
        return dict(f)


def train(data, base_path, output):
    rows = read(data, base_path)
    params = fit.train_kernel(rows["sensors"], rows["errors"], rows["poses"])
    save(output, base_path, **params)


def load(base, base_path, path):
    params = read(path, base_path)
    params.update(load=base.load, guard=base.guard)
    return fit.cup.CupPolicy(base.parent, params)


def evaluate(
    exp,
    policy,
    case,
    *,
    insert=INSERT,
    net=True,
    correction=None,
    packet=None,
    finger_type=None,
    support_fn=fit.cup.high_support,
):
    r, tr, h = fit.run(
        exp,
        policy.parent,
        case,
        fit.wrist.inputs(case) @ policy.load,
        correction=policy.correct if correction is None else correction,
        net=net,
        packet=packet,
        steady=True,
        support_fn=support_fn,
        finger_type=finger_type or partial(PassiveFingers, insert=insert),
    )
    if not np.isfinite(h.travel).all():
        raise ArithmeticError("Invalid pad state")
    loaded = tr.pad_n[:, 1] >= 1
    r.update(
        compression_mm=float(h.travel.max() * 1000),
        extension_mm=float(-h.travel.min() * 1000),
        loaded_compression_mm=float(h.travel[:-1][loaded].mean() * 1000)
        if loaded.any()
        else None,
    )
    return r, tr, h


def trials(suite):
    if suite == "fresh":
        yield from fit.wrist.sequence(9784743, 512)
    elif suite == "screen":
        for i, (style, left, trial, f) in enumerate(fit.wrist.sequence(751430, 36)):
            yield ("direct" if i % 5 == 1 else style, left, trial, f)
    else:
        yield from fit.trials(suite)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "cup", "output"):
        p.add_argument(name, type=Path)
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument(
        "--screen-pad",
        type=int,
        choices=range(70),
        metavar="0..69",
        help="Evaluate a mechanical candidate on 72 screening shots without the net. Use 0 for the fixed pad.",
    )
    stage.add_argument("--collect", action="store_true")
    stage.add_argument("--fit", type=Path, metavar="DATA")
    stage.add_argument("--evaluate", type=Path, metavar="POLICY")
    p.add_argument(
        "--suite",
        choices=(
            "screen",
            "new",
            "confirm",
            "fresh",
            "far",
            "close",
            "repeat",
            "load",
            "delay",
            "recheck",
            "unseen",
        ),
        default="fresh",
    )
    p.add_argument("--mode", choices=("steady", "mechanical", "flex"), default="flex")
    p.add_argument("--index", type=int)
    a = p.parse_args()
    if a.output.exists() or (a.index is not None and a.evaluate is None):
        p.error("Use a new path and only select an index during evaluation")
    if a.fit:
        train(a.fit, a.cup, a.output)
        return
    exp = fit.wrist.Experiment(a.bundle, a.models, a.queue)
    base = fit.load_policy(exp, a.wrist, a.cup)
    if a.screen_pad is not None:
        insert = [None, *variants()][a.screen_pad]
        with a.output.open("x") as file:
            for i, case in enumerate(trials("screen")):
                if insert is None:
                    r, _, _ = fit.run(
                        exp,
                        base.parent,
                        case,
                        fit.wrist.inputs(case) @ base.load,
                        correction=base.correct,
                        steady=True,
                    )
                else:
                    r, _, _ = evaluate(exp, base, case, insert=insert, net=False)
                print(
                    json.dumps(fit.record(case, i, r), allow_nan=False),
                    file=file,
                    flush=True,
                )
        return
    if a.collect:
        samples = (sample(exp, base, c) for c in fit.calibration())
        sensors, errors, poses = map(np.stack, zip(*samples, strict=True))
        save(a.output, a.cup, sensors=sensors, errors=errors, poses=poses)
        return
    cases = list(trials(a.suite))
    indices = range(len(cases))
    if a.index is not None:
        if a.index not in indices:
            p.error("Index outside the selected suite")
        indices = [a.index]
    policy = load(base, a.cup, a.evaluate) if a.mode == "flex" else base
    with a.output.open("x") as file:
        for i in indices:
            case = cases[i]
            if a.mode == "steady":
                r, _, _ = fit.evaluate(exp, base.parent, base, case, "steady")
            else:
                r, _, _ = evaluate(exp, policy, case)
            print(
                json.dumps(fit.record(case, i, r), allow_nan=False),
                file=file,
                flush=True,
            )


if __name__ == "__main__":
    main()
