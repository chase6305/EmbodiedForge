"""Check accepted two-finger commands and APG gradients on native rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fit_g1_traction import (
    BALANCED_FRACTION,
    RELEASE_FRACTION,
    adjustment,
    batches,
    load,
)
from g1_contact_check import native_derivative
from g1_contact_loss import WINDOW, World
from g1_contact_trials import NOMINAL, spec
from g1_traction import observe

from embodiedforge.basketball.policy import read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def restore(actor, directory, index, hashes):
    file = directory / f"pulses-{index}.npz"
    if file_sha256(file) != hashes[index]:
        raise ValueError("Release pulse snapshot has changed")
    with np.load(file, allow_pickle=False) as arrays:
        for key in ("direction", "finger_response"):
            getattr(actor, key).copy_(torch.from_numpy(arrays[key]))


def amplitudes(change, actor):
    """Invert Adjustment.apply so the audit starts from the recorded policy."""
    delta = actor.direction.numpy() - change.anchor
    response = actor.finger_response.numpy() - change.response
    matrix = np.vstack(
        (
            delta[5] * 0.24,
            delta[:3],
            delta[6:8] / 4.0,
            response.reshape(-1, len(change.scale)),
        )
    )
    if matrix.shape != change.shape or not np.isfinite(matrix).all():
        raise ValueError("Invalid recorded pulse changes")
    return matrix * change.scale


def compare(world, weights, direction):
    direction = direction / np.linalg.norm(direction)
    masks = []
    rows = world.evaluate(weights, True, contacts=masks)
    center = np.stack(masks)
    dot = 2 * sum(
        loss.gradient @ (features @ direction)
        for (loss, _), features in zip(rows, world.batch.features, strict=True)
    )

    def total(h):
        masks.clear()
        results = world.evaluate(weights + h * direction, False, contacts=masks)
        return sum(loss.loss for loss, _ in results), np.stack(masks)

    check = native_derivative(total, center)
    measured = check["native"]
    if not np.isfinite(dot):
        raise ArithmeticError("Non-finite traction gradient")
    return dict(
        analytic=float(dot),
        relative_error=float(abs(measured - dot) / max(1.0, abs(dot), abs(measured))),
        **check,
    )


@torch.no_grad()
def audit(source, initial, trials, pulses, output):
    torch.set_num_threads(1)
    model, final, data, meta = load(source, pulses, trials, tuned=True)
    actor = read_policy(model, initial).requires_grad_(False)
    details = json.loads((pulses / "run.json").read_bytes())
    stages = details["stages"]
    hashes = details["pulse_sha256"]
    if (
        not stages
        or actor.source_sha256 != details["initial_sha256"]
        or 1 + sum(len(stage["history"]) for stage in stages) != len(hashes)
    ):
        raise ValueError("Mismatch between the release policies and pulse history")
    train = data[: meta["training_profiles"]]
    soft_release = details.get("soft_release", False)
    preload = details.get("preload", False) or soft_release
    balanced = details.get("balanced_release", False)
    if balanced and (
        not soft_release or details.get("sampled") != list(range(len(train)))
    ):
        raise ValueError("Balance the capsule release on the full training split")
    fraction = BALANCED_FRACTION if balanced else RELEASE_FRACTION
    if soft_release and (
        len(stages) != 1
        or stages[0].get("fraction") != fraction
        or file_sha256(pulses / "proposal.npz") != stages[0].get("proposal_sha256")
    ):
        raise ValueError("The release step or APG proposal has changed")
    checks = []
    cursor = 0
    for level, stage in enumerate(stages):
        choices = stage["selected"]
        chosen = [choices[k] for k in (0, 3, 6, 7, 8) if k < len(choices)]
        slots = {row["profile"]: row["slots"][:2] for row in chosen}
        refine = stage.get("refine_preload", False)
        config = dict(
            preload=preload,
            refine_preload=refine,
            soft_release=soft_release,
            balanced_release=balanced,
        )
        profiles, groups = batches(model, actor, train, slots, **config)
        change = adjustment(actor, model, sum(map(len, slots.values())), **config)
        cursor += len(stage["history"])
        restore(actor, pulses, cursor, hashes)
        if soft_release:
            with np.load(pulses / "proposal.npz", allow_pickle=False) as proposed:
                for key, before in (
                    ("direction", change.anchor),
                    ("finger_response", change.response),
                ):
                    expected = before + fraction * (proposed[key] - before)
                    np.testing.assert_array_equal(getattr(actor, key).numpy(), expected)
        delta = amplitudes(change, actor)
        for i, profile, group in zip(slots, profiles, groups, strict=True):
            world = World(
                source, spec(profile), profile == NOMINAL, group, actor.pulses.numpy()
            )
            command = group.commands[:, :WINDOW] + np.einsum(
                "tuk,nk->ntu", world.controls[:WINDOW], group.features @ delta
            )
            recorded = actor(observe(train[i][slots[i]])).numpy()
            error = float(np.max(np.abs(command - recorded)))
            if error > 2e-13:
                raise ArithmeticError(
                    "Deployed pulse formula and APG commands disagree"
                )
            rng = np.random.default_rng([4821607, level, i])
            for alpha, direction in ((0.0, delta), (1.0, rng.normal(size=delta.shape))):
                record = compare(world, alpha * delta, direction)
                checks.append(
                    dict(
                        level=level,
                        profile=i,
                        progress=alpha,
                        command_error_rad=error,
                        **record,
                    )
                )
                print(level, i, alpha, record["relative_error"], flush=True)
            del world
    for a, b in zip(actor.parameters(), final.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
    worst = max(row["relative_error"] for row in checks)
    write_json(
        output,
        dict(
            kind="g1-traction-gradient",
            run_sha256=file_sha256(pulses / "run.json"),
            max_relative_error=worst,
            checks=checks,
        ),
    )
    if worst > 0.002:
        raise ArithmeticError(
            "Traction objective derivative disagrees with native rollouts"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "initial", "trials", "pulses", "output"):
        parser.add_argument(key, type=Path)
    audit(**vars(parser.parse_args()))
