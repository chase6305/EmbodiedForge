"""Build a paired set of shallow release windows from an immutable lift batch."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from fit_g1_near_reach import FIELDS, free_gap
from g1_foot_load import instrumented_profile
from g1_substep_corners import measure
from g1_substep_release import commands
from g1_substep_trials import LAUNCH_FORMAT

from embodiedforge.basketball.adaptive import ENTRY_BAND_MM


@torch.no_grad()
def active(actor, data, nominal):
    """Apply the same causal rule to all positions, including the dead band."""
    prefix = "nominal_" if nominal else ""
    for first in range(0, len(data), 96):
        batch = data[first : first + 96]
        flat = batch.reshape(-1)
        obs = np.column_stack((flat["target"], flat[prefix + "angles"]))
        margin = actor.entry_margin(torch.from_numpy(obs)).flatten()
        if not torch.isfinite(margin).all():
            raise ArithmeticError("Nonfinite prediction from the clearance head")
        mm = margin.numpy().reshape(batch.shape)
        for i, j in zip(*np.nonzero(mm < ENTRY_BAND_MM[1]), strict=True):
            row = np.zeros((), dtype=LAUNCH_FORMAT)
            for key in ("angles", "state"):
                row[key] = batch[prefix + key][i, j]
            for key in ("target", "offset", "dynamic", "lag"):
                row[key] = batch[key][i, j]
            if not nominal:
                row["shift"] = batch["shift"][i, j]
            yield first + int(i), int(j), float(mm[i, j]), row


def examples(actor, pairs, split, extra):
    """Keep both members of every validation pair outside training."""
    if not 0 < split < len(pairs):
        raise ValueError("Invalid entry training split")
    keys, rows = [], []
    for label, chunk, nominal, first, train in (
        ("varied", pairs[:split], False, 0, True),
        ("nominal", pairs[:split], True, 0, True),
        ("supplement", extra, False, 0, True),
        ("varied", pairs[split:], False, split, False),
        ("nominal", pairs[split:], True, split, False),
    ):
        for index, slot, margin, row in active(actor, chunk, nominal):
            keys.append(
                dict(
                    group=label,
                    profile=first + index,
                    slot=slot,
                    prediction_mm=margin,
                    training=train,
                )
            )
            rows.append(row)
    if not keys or not keys[0]["training"]:
        raise ValueError("No shallow entries in the training set")
    return keys, np.array(rows)


def groups(rows):
    """Share one instrumented world for releases with identical parameters."""
    keys = np.column_stack((rows["dynamic"], rows["shift"]))
    _, back = np.unique(keys, return_inverse=True, axis=0)
    back = back.ravel()
    indices = back.argsort(kind="stable")
    for profile in np.split(indices, np.cumsum(np.bincount(back))[:-1]):
        for i in range(0, len(profile), 48):
            yield profile[i : i + 48]


def replay(source, teacher, rows, workers, *, actor=None):
    """Match ordered cold releases at float32 motor precision.

    The original calls go through ONNX. The final proposal is measured
    directly from the checkpoint before it is exported. Every launch starts
    at the original post-lift state, after the motor delay.
    """
    if not len(rows) or workers < 1:
        raise ValueError("Need releases and a positive worker count")

    @torch.no_grad()
    def job(selected):
        batch = rows[selected]
        row = batch[0]
        radius, *pad = row["shift"]
        model = instrumented_profile(source, row["dynamic"], radius, np.asarray(pad))
        if actor is None:
            actions = commands(teacher, batch)
        else:
            obs = torch.from_numpy(np.column_stack((batch["target"], batch["angles"])))
            actions = actor(obs).float().numpy()
        result, score = measure(model, batch, actions, 1)
        values = np.empty(len(batch), dtype=FIELDS)
        for key in score.dtype.names:
            values[key] = score[key]
        values["swept_mm"] = [free_gap(r) for r in result]
        return selected, result, values

    launches = rows.copy()
    scores = np.empty(len(rows), dtype=FIELDS)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for indices, result, values in pool.map(job, groups(rows)):
            launches[indices] = result
            scores[indices] = values
    if not np.isfinite(scores.view(np.float64)).all():
        raise ArithmeticError("Nonfinite entry replay")
    return launches, scores


def select(predictions, scores, count, *, proposal=None):
    """Select clearance, aim, load and drive extremes with a random anchor."""
    if (
        not 0 < count <= len(scores)
        or len(predictions) != len(scores)
        or (proposal is not None and len(proposal) != len(scores))
    ):
        raise ValueError("Inconsistent entry sample count")
    rng = np.random.default_rng(724141)
    metrics = [
        scores["swept_mm"],
        predictions,
        scores["margin_mm"],
        -scores["max_demand"],
        -scores["error_mm"],
        scores["min_pair_n"],
        scores["min_sole_n"],
        rng.uniform(size=len(scores)),
    ]
    priority = []
    if proposal is not None:
        # Revisit the shots which lost precision, including initially
        # well-centred shots that are easy to miss by looking at extremes.
        lost = np.flatnonzero(proposal["error_mm"] > scores["error_mm"] + 0.75)
        priority.extend(lost.tolist())
        priority.extend(np.argsort(proposal["swept_mm"], kind="stable")[:16].tolist())
    priority.extend(
        np.argsort(scores["swept_mm"], kind="stable")[: count // 4].tolist()
    )
    priority.extend(np.argsort(metrics, axis=1, kind="stable").T.ravel().tolist())
    return list(dict.fromkeys(priority))[:count]
