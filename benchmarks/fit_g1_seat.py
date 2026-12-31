"""Train and compare passive palm mounts at identical G1 ball reset positions."""

import argparse
import itertools
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import fit_g1_flex as flex
import numpy as np

from embodiedforge.runtime.hashing import file_sha256

fit = flex.fit


def mounts():
    """Stiffness (N/m), extension, X, Z and opposite endpoint shifts (mm)."""
    yield (1000, 0.25, 0, 0, 0)
    yield from itertools.product(
        (900, 1150), (0.5, 0.85), (-2, 0, 2), (-2, 0, 2), (-0.4, 0, 0.4)
    )


class Mounted(flex.PassiveFingers):
    def __init__(self, actor, targets, *, config):
        k, d, _, _, _ = config
        if tuple(config) not in mounts():
            raise ValueError("Unknown palm mount")
        self.config = config
        super().__init__(
            actor, targets, insert=replace(flex.INSERT, stiffness=k, extension=d)
        )

    def attach_pad(self, root):
        geom = super().attach_pad(root)
        _, _, x, z, tilt = self.config
        ends = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
        ends[:, 0] += x * 0.001
        ends[:, 2] += z * 0.001
        ends[:, 1] += (
            np.array([-1, 1]) * tilt * 0.001 * (1 if self.side == "right" else -1)
        )
        geom.set("fromto", " ".join(map(str, ends.ravel())))
        return geom


class Feedback(fit.cup.CupPolicy):
    samples = 8192
    forward_mm = 54
    lateral_mm = 18


def trials(suite):
    if suite == "grid":
        yield from fit.wrist.sequence(635010, 48)
    elif suite == "select":
        yield from fit.wrist.sequence(3925410, 256)
    elif suite == "blind":
        yield from fit.wrist.sequence(7831074, 512)
    elif suite == "near":
        for _, left, t, f in fit.wrist.sequence(5912160, 256):
            yield "high", left, dict(t, spot=dict(t["spot"], distance=2.0)), f
    elif suite in ("elevated", "low"):
        for style, left, t, f in fit.wrist.sequence(7831076, 128):
            z = 0.002 if suite == "elevated" else -0.002
            yield style, left, dict(t, offset=[*t["offset"][:2], z]), f
    else:
        yield from flex.trials(suite)


def support(style, distance, left):
    return fit.cup.high_support(style, distance, left, center=294, width=16)


def evaluate(exp, policy, case, mount, *, net=True, balance=False):
    return flex.evaluate(
        exp,
        policy,
        case,
        net=net,
        support_fn=support if balance else fit.cup.high_support,
        finger_type=partial(Mounted, config=list(mounts())[mount]),
    )


def save(path, base, mount, **params):
    with path.open("xb") as file:
        np.savez_compressed(
            file, **params, config=list(mounts())[mount], base=file_sha256(base)
        )


def read(path, base, mount):
    with np.load(path, allow_pickle=False) as f:
        if f["base"].item() != file_sha256(base) or not np.array_equal(
            f["config"], list(mounts())[mount]
        ):
            raise ValueError("Mismatched cup policy or palm mount")
        return dict(f)


def collect(exp, base, mount):
    hand = partial(Mounted, config=list(mounts())[mount])
    cases = itertools.chain(fit.calibration(), fit.wrist.sequence(4926701, 2048))
    samples = (
        fit.sample(
            exp, base.parent, c, fit.wrist.inputs(c) @ base.load, finger_type=hand
        )
        for c in cases
    )
    sensors, errors, poses = map(np.stack, zip(*samples, strict=True))
    return dict(sensors=sensors, errors=errors, poses=poses)


def load(base, base_path, path, mount):
    if mount == 0:
        return flex.load(base, base_path, path)
    params = read(path, base_path, mount)
    params.update(load=base.load, guard=base.guard)
    return Feedback(base.parent, params)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "cup", "output"):
        p.add_argument(name, type=Path)
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument("--collect", action="store_true")
    stage.add_argument("--fit", type=Path)
    stage.add_argument("--evaluate", type=Path)
    stage.add_argument(
        "--screen",
        type=Path,
        help="Run 96 no-net trials with the original slide weights",
    )
    p.add_argument(
        "--mount", type=int, required=True, choices=range(109), metavar="0..108"
    )
    p.add_argument(
        "--suite",
        choices=(
            "select",
            "blind",
            "elevated",
            "low",
            "fresh",
            "close",
            "near",
            "new",
            "repeat",
            "confirm",
            "far",
        ),
        default="blind",
    )
    p.add_argument("--index", type=int)
    p.add_argument(
        "--balance",
        action="store_true",
        help="Shift near high-arc support after release on mount 9",
    )
    a = p.parse_args()
    if a.balance and (a.mount != 9 or not a.evaluate):
        p.error("--balance requires --mount 9 and --evaluate")
    if a.output.exists():
        p.error("Use a new output path")
    if a.index is not None and a.evaluate is None:
        p.error("--index is only valid for --evaluate")
    if not a.screen and a.mount not in (9, 90) and not (a.mount == 0 and a.evaluate):
        p.error("Choose mount 9 or 90, or evaluate 0 with the original flex.npz")
    if a.fit:
        d = read(a.fit, a.cup, a.mount)
        params = fit.train_kernel(d["sensors"], d["errors"], d["poses"], extra=True)
        save(a.output, a.cup, a.mount, **params)
        return
    exp = fit.wrist.Experiment(a.bundle, a.models, a.queue)
    base = fit.load_policy(exp, a.wrist, a.cup)
    if a.collect:
        save(a.output, a.cup, a.mount, **collect(exp, base, a.mount))
        return
    policy = load(base, a.cup, a.screen or a.evaluate, 0 if a.screen else a.mount)
    cases = list(trials("grid" if a.screen else a.suite))
    if a.index is not None and not 0 <= a.index < len(cases):
        p.error("Trial index outside suite")
    with a.output.open("x") as file:
        for i, c in enumerate(cases):
            if a.index is None or a.index == i:
                r, _, _ = evaluate(
                    exp, policy, c, a.mount, net=not a.screen, balance=a.balance
                )
                print(
                    json.dumps(fit.record(c, i, r), allow_nan=False),
                    file=file,
                    flush=True,
                )


if __name__ == "__main__":
    main()
