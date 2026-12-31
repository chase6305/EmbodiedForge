"""Vary only the initial ball center, preserving all policy weights and seeds."""

import argparse
import itertools
import json
from pathlib import Path

import fit_g1_flex as flex


def positions():
    fresh = list(flex.trials("fresh"))
    for i in (193, 397, 602, 872):
        for xyz in itertools.product(
            (-3, -1.5, 0, 1.5, 3), (-2, -1, 0, 1, 2), (-2, 0, 2)
        ):
            yield i, fresh[i], [v / 1000 for v in xyz]


def heights():
    for i, case in enumerate(flex.fit.wrist.sequence(4190630, 128)):
        for z in range(-2, 3):
            yield i, case, [*case[2]["offset"][:2], z / 1000]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "cup", "policy", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--positions", action="store_true", help="Sweep XYZ on four selected examples"
    )
    args = p.parse_args()
    exp = flex.fit.wrist.Experiment(args.bundle, args.models, args.queue)
    base = flex.fit.load_policy(exp, args.wrist, args.cup)
    model = flex.load(base, args.cup, args.policy)
    with args.output.open("x") as file:
        for idx, (style, left, trial, f), offset in (
            positions() if args.positions else heights()
        ):
            case = style, left, dict(trial, offset=offset), f
            result, _, _ = flex.evaluate(exp, model, case)
            if args.positions:
                row = dict(
                    case=idx, offset_mm=[v * 1000 for v in offset], result=result
                )
            else:
                row = dict(
                    z_mm=int(1000 * offset[2]), **flex.fit.record(case, idx, result)
                )
            print(json.dumps(row, allow_nan=False), file=file, flush=True)
