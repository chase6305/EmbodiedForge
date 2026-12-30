"""Give a calibrated G1 shot more forward reach without changing its interface.

Remap the existing normalized aim interval to one with the same lower end
and a longer upper end. Compose the quintic pulse polynomial and affine
finger response with this map. Apply the inverse map to the learned aim
and its residual network. Away from clipping, this is a change of basis.
Actual extrapolated shots still require independent physical evaluation.
"""

import argparse
from copy import deepcopy
from math import comb
from pathlib import Path

import numpy as np
import torch

from embodiedforge.basketball.adaptive import _D_LIMIT, RANGE
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

RESERVE_MM = 61.42


def _compose(coefficients, gain, bias):
    """Coefficients in ascending order after substituting d = gain*t + bias."""
    result = torch.zeros_like(coefficients)
    for degree, term in enumerate(coefficients):
        for j in range(degree + 1):
            result[j] += term * (comb(degree, j) * gain**j * bias ** (degree - j))
    return result


@torch.no_grad()
def rebase(policy, reserve_mm=RESERVE_MM):
    """Return a new policy. Keep a measured stance independent of corrected aim."""
    if (
        policy.form != "adaptive"
        or not policy.calibrated_rubber
        or policy.ball_response is not None
    ):
        raise ValueError("Extend a calibrated shot before fitting size feedback")
    if not np.isfinite(reserve_mm) or reserve_mm <= 0:
        raise ValueError("Expected positive finite extra reach in millimetres")
    new = deepcopy(policy)
    upper = _D_LIMIT + reserve_mm * 0.001 / RANGE
    bias = (upper - _D_LIMIT) / 2
    gain = 1 + bias / _D_LIMIT
    # PulsePolicy stores d..d^5, the constant times 0.24, then y, yd and yd².
    base = new.direction[:6].roll(1, 0)
    base[0] *= 0.24
    base = _compose(base, gain, bias)
    base[0] /= 0.24
    new.direction[:6] = base.roll(-1, 0)
    new.direction[6:] = _compose(policy.direction[6:], gain, bias)
    fixed, slope = new.finger_response.unbind()
    fixed.add_(slope, alpha=bias)
    slope.mul_(gain)

    # Inverse feedback receives a constant and (target_x - 2.6)/0.6.
    # To express its correction in the new units, subtract the affine
    # offset from the linear prediction, then divide both terms by gain.
    offset = bias * RANGE
    scale = (gain - 1) * 0.6
    new.feedback[0, 0] -= offset
    new.feedback[1, 0] -= scale
    new.feedback[:, 0] /= gain
    # The final five residual features are estimated corrections / 0.11,
    # distance squared, distance times bearing and distance cubed. Restore
    # the original estimate inside the first layer by folding in its scale.
    first = new.residual[0]
    estimate = first.weight[:, -5].clone()
    first.bias.add_(estimate, alpha=offset / 0.11)
    first.weight[:, 0].add_(estimate, alpha=scale / 0.11)
    first.weight[:, -5].mul_(gain)
    new.residual[-1].weight[0] /= gain
    new.residual[-1].bias[0] /= gain
    return new


@torch.no_grad()
def extend(source, initial, output, reserve_mm=RESERVE_MM):
    torch.set_num_threads(1)
    model = build_scene(source, form="adaptive")
    base = read_policy(model, initial)
    actor = rebase(base, reserve_mm)
    margin = actor.command_margin(model)
    if not np.isfinite(margin["min_margin_rad"]) or margin["min_margin_rad"] <= 0:
        raise ArithmeticError("Extra reach exceeds joint limits")
    probes = torch.from_numpy(np.array(base.probes(model)))
    difference = float((actor(probes) - base(probes)).abs().max())
    if not np.isfinite(difference) or difference > 1e-10:
        raise ArithmeticError("The nominal probe trajectories changed")
    data = checkpoint(actor, model)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "checkpoint.json"
    write_json(path, data)
    write_json(
        output / "run.json",
        dict(
            kind="g1-adaptive-reach",
            initial_sha256=base.source_sha256,
            checkpoint_sha256=file_sha256(path),
            court_sha256=file_sha256(source),
            extra_reach_mm=reserve_mm,
            probes=len(probes),
            max_probe_delta_rad=difference,
            command_bounds=margin,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "initial", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--reserve-mm", type=float, default=RESERVE_MM)
    extend(**vars(parser.parse_args()))
