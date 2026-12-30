"""Replay the previous support pulse under different encoder noise.

The initial state, lag, ball and rubber are identical across noise draws.
Choose a hard reading once, then hold it fixed throughout optimization
and the finite-difference check. This selection runs during training only.
"""

import mujoco as mj
import numpy as np
from g1_lift_readout import support_signals, support_waves
from g1_support_cases import CORNERS, STRESS_NOISE
from g1_support_sensors import TIPS, instrumented, patch_forces
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip

# Lag is in ticks. Slot indexes one of the eight corners of the reset box.
# For the smaller ball include high lag at both lower rear corners. Here a
# controller can keep all six tips loaded yet press the ball into the housing.
PROFILES = (
    (
        -1.5,
        (
            114,
            115,
            113,
            116,
            118,
            112,
            122,
            97,
            48,
            26,
            2,
            99,
            91,
            78,
            28,
            53,
            74,
            75,
            72,
            73,
            67,
            44,
        ),
        (
            (0, 3),
            (0, 2),
            (0, 5),
            (0, 1),
            (10, 5),
            (4, 4),
            (7, 6),
            (10, 1),
            (10, 2),
            (10, 6),
            (0, 7),
            (10, 0),
        ),
    ),
    (
        1.5,
        (
            114,
            99,
            113,
            0,
            96,
            82,
            104,
            51,
            13,
            78,
            111,
            30,
            60,
            1,
            110,
            88,
            77,
            70,
            68,
            74,
        ),
        (
            (10, 1),
            (4, 3),
            (7, 3),
            (10, 3),
            (0, 4),
            (0, 1),
            (4, 4),
            (10, 7),
            (10, 4),
            (10, 6),
            (0, 6),
            (10, 2),
        ),
    ),
    (
        0.0,
        (128, 99, 74, 73, 107, 26),
        ((10, 7), (10, 1), (4, 3), (7, 3), (0, 5), (0, 0), (0, 4), (10, 4)),
    ),
)
# Also keep these ordinary encoder readings, including on the clean profile.
ORDINARY = (1, 2, 5)
DRAWS = 48


def extra(count):
    return [j for j in ORDINARY if j < count]


def hardest(load):
    """Penalize sustained unloading and single steps near a break."""
    floors = load.min((2, 3))
    penalty = np.square(np.maximum(0.0, 0.52 - floors)).sum(1)
    penalty += 13 * np.square(np.maximum(0.0, 0.28 - floors.min(1)))
    if not np.isfinite(penalty).all():
        raise ArithmeticError("Nonfinite force during encoder selection")
    return int(penalty.argmax())


def augment(
    source, index, radius, rubber, base, readout, window, previous, shots, poses
):
    """Form separate records for the chosen observations and ordinary draws."""
    if previous is None:
        raise ValueError("Noise selection requires the previous support pulse")
    if index == len(CORNERS):
        result = list(shots)
    else:
        model = instrumented(source, index, radius, rubber)
        data = mj.MjData(model)
        steps = 158 - window.start
        wave = support_waves(previous, window)[:, :steps]
        shared = slice(71 - window.start, 153 - window.start)
        result = []
        for j, (shot, joints) in enumerate(zip(shots, poses, strict=True)):
            angles = grip.measure(
                np.broadcast_to(joints, (DRAWS, *joints.shape)),
                first_step=1,
                sigma=STRESS_NOISE,
                seed=[354790, index, j],
                windows=window.windows,
            )
            features = support_signals(angles, readout)
            ctrl = np.broadcast_to(base[:steps], (DRAWS, *base[:steps].shape)).copy()
            ctrl[:, :, 12:] += (features @ wave.reshape(len(wave), -1)).reshape(
                DRAWS, steps, -1
            )
            start = np.tile(np.r_[0.0, shot[0]], (DRAWS, 1))
            _, sensors = rollout.rollout(model, data, start, ctrl)
            loads = patch_forces(sensors)[:, shared, ...][..., TIPS]
            result.append((*shot[:3], features[hardest(loads)]))
    result.extend(shots[j] for j in extra(len(shots)))
    return result
