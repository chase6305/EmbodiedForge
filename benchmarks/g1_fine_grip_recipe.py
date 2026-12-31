"""Assemble the measured G1 pickup, handoff and pressure corrections.

Phases with overlapping time windows are additive except for the two
warm starts. Refinement already contains the first arm correction, and
pressure continues the light-load update. Never add either seed twice.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import fit_g1_fine_contact as fit
import g1_fine_grip_aim as aim
import g1_fine_grip_apg as pickup
import g1_fine_grip_lift as lift
import g1_fine_grip_overlap as overlap
import g1_fine_grip_training as training
import g1_fine_grip_transfer as transfer
import g1_fine_grip_transition as transition
import g1_substep_release as release
import numpy as np
import torch

from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.runtime.artifacts import write_json


def arrays(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def pulses(history, tag):
    folder = history / tag
    reports = fit.read(folder / "checks.json")["reports"]
    records = fit.read(folder / "history.json")["history"]
    waves = np.load(folder / "pulses.npy", allow_pickle=False)
    idx = {(r["factor"], r.get("index", r.get("update"))) for r in reports}
    expected = {(f, i) for f in (2, 4) for i in (0, len(waves) - 1)}
    loss = np.array([r["loss"] for r in records])
    if (
        len(reports) != 4
        or len(waves) < 2
        or idx != expected
        or len(records) != len(waves)
        or waves.ndim != 3
        or waves.shape[2] != 29
        or waves.dtype != np.float64
        or not np.isfinite(waves).all()
        or not np.isfinite(loss).all()
        or np.any(np.diff(loss) >= 0)
        or any(
            not 0 <= r["relative_error"] <= release.MAX_GRADIENT_ERROR for r in reports
        )
    ):
        raise ValueError(f"Unverified training stage {tag}")
    return waves


def check(history):
    for stage in (
        *training.STAGES,
        "support",
        "reserve",
        "guide",
        "edge",
        "heavy",
        "unload",
        "depart",
        "separate",
        "overlap",
    ):
        pulses(history, stage)
    for seed, continued in [
        ("join", "refine"),
        ("light", "pressure"),
        ("pressure", "preload"),
    ]:
        if not np.array_equal(pulses(history, seed)[-1], pulses(history, continued)[0]):
            raise ValueError(f"Broken continuation from {seed} to {continued}")


def arm(wave, section):
    if (
        wave.shape != (section.stop - section.start, 29)
        or np.any(wave[:, :15])
        or np.any(wave[:, 26])
    ):
        raise ValueError("Invalid local release update")
    out = np.zeros((release.WINDOW, 29))
    out[section] = wave
    return out


def add(actor, wave):
    if wave.shape != (release.WINDOW, 29) or np.any(wave[:, :15]) or np.any(wave[58:]):
        raise ValueError("Correction outside the handoff")
    actor.install_handoff_wave(
        actor.handoff_wave.detach().cpu().numpy() + wave[:58, 15:]
    )


def joined(h):
    return pulses(h, "refine")[-1] + arm(pulses(h, "guide")[-1], transition.GUIDE)


def hands(actor, h):
    # The second support fit is a residual on top of the first one.
    w = pulses(h, "support")[-1].copy()
    w[:, 15:] += actor.palm_feedback.avoidance.carry.detach().cpu().numpy()
    pickup.install(actor, w, wrist=False)
    lift.install(actor, pulses(h, "reserve")[-1])
    add(actor, joined(h) + arm(pulses(h, "edge")[-1], transition.PUSH))


def finish(actor, h, *, preload=False):
    correction = sum(
        arm(pulses(h, key)[-1], transition.GUIDE)
        for key in ("unload", "depart", "separate")
    )
    add(actor, correction)
    transfer.install(
        actor,
        arrays(h / "estimate.npz"),
        pulses(h, "preload" if preload else "pressure")[-1],
        pulses(h, "heavy")[-1],
    )


@torch.no_grad()
def restore(actor, h, model, workdir):
    """Replay the checkpoint boundary between pickup and release training."""
    check(h)
    training.restore(actor, h)
    # Reloading registers the added clearance module ahead of the optional
    # direct and centered heads. The serialized order is part of the digest
    # used to bind the arm-return table to the deployment.
    with TemporaryDirectory(dir=workdir) as tmp:
        path = Path(tmp) / "checkpoint.json"
        write_json(path, checkpoint(actor, model))
        actor = read_policy(model, path).eval().requires_grad_(False)
    aim.install(actor, arrays(h / "aim.npz"))
    hands(actor, h)
    finish(actor, h, preload=True)
    aim.install(actor, arrays(h / "calibration.npz"))
    aim.install_limit(actor, np.load(h / "retreat.npy", allow_pickle=False))
    overlap.install(actor, pulses(h, "overlap")[-1])
    return actor.requires_grad_(False)
