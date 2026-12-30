"""Refine the frozen wrist pickup on the two visible triangle meshes.

The tighter bands enter in the second pass. The first arm command gets
its own 14 parameters without changing the previous command on entry.
The new parameters, like the spline coefficients, are constants at runtime.
"""

from functools import cache, partial

import g1_shell_loss as shell
import g1_wrist_motion as motion
import numpy as np
import torch

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.contact_tangent import ContactPrograms

# The full set selected from the frozen pickup's training replay by
# guard gap < 0.39 mm or six-tip floor < 0.27 N, minus the original 188.
EXTRA = (
    ("extra", 21, 17),
    ("extra", 58, 24),
    ("extra", 227, 10),
    ("extra", 539, 5),
    ("extra", 781, 20),
    ("extra", 982, 6),
    ("extra", 1242, 3),
    ("extra", 1515, 10),
    ("hard", 268, 22),
    ("hard", 439, 27),
    ("hard", 511, 3),
    ("hard", 743, 13),
    ("normal", 1697, 21),
    ("normal", 2761, 23),
    ("normal", 3493, 24),
    ("normal", 3572, 25),
    ("normal", 4095, 4),
    ("normal", 4561, 20),
    ("normal", 4573, 17),
    ("normal", 4825, 9),
    ("normal", 5082, 7),
    ("normal", 5082, 17),
    ("normal", 5810, 25),
    ("normal", 6362, 8),
    ("normal", 6362, 9),
    ("normal", 6502, 3),
    ("normal", 6714, 1),
    ("normal", 6934, 5),
    ("normal", 7002, 25),
    ("normal", 7257, 0),
    ("normal", 7693, 17),
    ("normal", 7794, 9),
    ("normal", 7806, 24),
    ("normal", 8566, 25),
    ("tight", 246, 1),
    ("tight", 719, 7),
)
CASES = motion.CASES + EXTRA
STAGES = ((12, motion.LIMIT_RAD, 0.00015), (15, motion.LIMIT_RAD, 0.000093))
BANDS = (
    shell.CLEARANCE,
    (
        *shell.CLEARANCE,
        (0.000252, 1.35e-7),
        (0.000192, 4.2e-8),
        (0.000151, 1.85e-8),
        (0.000110, 9.1e-9),
    ),
)
PROBES = (("hard", 946, 5), ("extra", 828, 25))
STEPS = (3.0e-8, 1.0e-8, 6.0e-9, 3.0e-9, 1.0e-9, 2.0e-10)


@cache
def design():
    begin = grip.WRIST.start - grip.PREPARED_SUPPORT.start
    basis = np.pad(motion.design(), ((0, 0), (0, 0), (0, 14)))
    basis[begin] = 0.0
    basis[begin, grip.WRIST.first_motor :, -14:] = np.eye(14)
    return basis


def pulse(z):
    return motion.pulse(z, basis=design())


def extend(previous, wave):
    z = np.r_[previous, wave[0]]
    np.testing.assert_allclose(pulse(z), wave, rtol=0, atol=1.0e-14)
    return z


class Shot(motion.Shot):
    def run(self, z, linear, stage):
        surface = partial(shell.add, meshes=shell.library(), bands=BANDS[stage])
        return super().run(z, linear, 2, basis=design(), surface=surface)


def summary(states):
    return dict(
        **motion.summary(states),
        min_shell_mm=float(states[:, 10].min()),
        overlaps=int((states[:, 10] <= 0).sum()),
    )


def check(pool, shots, z, stage):
    """Use the largest branch-preserving step *for each shot* before summing.

    A quantization boundary on one other trial must not force a mesh
    displacement below numerical resolution in the hard contact example.
    """
    checks = []
    rng = np.random.default_rng(71105)
    ref, _, mask = motion.evaluate(pool, shots, z, True, stage)
    for _ in range(6):
        p = rng.normal(size=len(z))
        p /= np.linalg.norm(p)
        remaining = np.arange(len(shots))
        steps = np.zeros(len(shots))
        native = np.zeros_like(steps)
        for h in STEPS:
            if not len(remaining):
                break

            def probe(index, step=h, direction=p):
                a, b = [
                    shots[index].run(z + s * step * direction, False, stage)
                    for s in (-1, 1)
                ]
                if np.array_equal(a[1], mask[index]) and np.array_equal(
                    b[1], mask[index]
                ):
                    return (b[0][0].loss - a[0][0].loss) / (2 * step)

            for index, val in zip(remaining, pool.map(probe, remaining), strict=True):
                if val is not None:
                    steps[index] = h
                    native[index] = val
            remaining = np.flatnonzero(steps == 0)
        if len(remaining):
            continue
        d = float(2 * ref.gradient @ p)
        diff = float(native.sum())
        error = abs(d - diff) / max(abs(d), abs(diff), 1.0)
        checks.append(
            dict(steps=steps.tolist(), analytic=d, native=diff, relative_error=error)
        )
        if len(checks) == 2:
            break
    if len(checks) != 2 or any(not 0 <= v["relative_error"] <= 3.0e-4 for v in checks):
        raise ArithmeticError(f"Mesh derivative checks failed {checks}")
    return checks


@torch.no_grad()
def fit(source, teacher, actor, previous, wave, *, workers):
    meshes = shell.library()
    z = extend(previous, wave)
    programs = ContactPrograms()
    shots = [Shot(programs, e, source, teacher, actor) for e in CASES]
    probes = [next(s for s in shots if s.entry[0] == tag) for tag in motion.PROFILES]
    probes.extend(s for s in shots if s.entry in PROBES)
    z, report = motion.optimize(
        shots, probes, z, STAGES, workers=workers, verify=check, summarize=summary
    )
    return pulse(z), dict(**report, mesh_sha256=shell.identity(meshes), bands=BANDS)
