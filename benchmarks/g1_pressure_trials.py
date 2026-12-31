"""Replay boundary resets to choose the next two-finger training batch.

At each range keep the highest individual load, weakest sustained pair
and lowest ground support. In later stages also keep the shallowest
centred arc. These are development cases. The policy gets measured joint
windows and the target, never the reset, motor delay or contact signals.
"""

import itertools
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
from fit_g1_cradle import CORNERS
from g1_contact_trials import NOMINAL, spec
from g1_finger_loads import PUSH
from g1_pressure_loss import centered_clearance
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.hand_geometry import TIPS, contact_name
from embodiedforge.basketball.motion import reference
from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT, SOLES, scene_xml

# Indices into the Cartesian product of seven binary physical parameters.
# fmt: off
PROFILES = (
    (0, 23, 41, 44, 50, 57, 60, 65, 67, 69, 71, 79, 80, 84, 97, 102, 107, 110, 112, 114, 115, 118, 125),
    (2, 16, 18, 22, 27, 43, 48, 52, 58, 66, 67, 68, 71, 75, 76, 81, 87, 103, 106, 111, 113, 116, 120),
    (4, 12, 16, 20, 22, 37, 44, 46, 53, 67, 69, 71, 80, 81, 82, 84, 86, 93, 100, 102, 108, 110, 115),
    (16, 18, 20, 22, 33, 36, 37, 38, 39, 44, 45, 46, 56, 57, 58, 67, 71, 84, 86, 91, 102, 108, 114),
    (16, 18, 22, 38, 41, 43, 46, 56, 58, 66, 67, 68, 69, 71, 74, 75, 77, 78, 79, 84, 91, 108, 111),
    (0, 4, 6, 12, 16, 18, 20, 22, 28, 36, 44, 45, 46, 67, 71, 75, 77, 79, 82, 83, 84, 108, 114),
    (4, 16, 18, 20, 22, 33, 36, 37, 39, 44, 45, 46, 47, 56, 58, 59, 60, 66, 67, 69, 71, 77, 79, 82, 83, 84, 86, 91, 103, 108, 110),
    (4, 16, 18, 20, 22, 36, 37, 39, 44, 45, 46, 47, 56, 58, 60, 66, 67, 71, 75, 77, 79, 82, 83, 84, 86, 103, 108, 110, 112, 114, 116),
    (4, 6, 20, 22, 37, 44, 45, 46, 49, 57, 58, 66, 67, 71, 73, 75, 77, 79, 81, 82, 83, 84, 85, 86, 89, 93, 95, 108, 110, 112, 114),
    (4, 20, 22, 44, 45, 46, 49, 56, 58, 66, 67, 71, 73, 75, 77, 79, 82, 83, 84, 86, 90, 93, 98, 102, 103, 107, 108, 110, 111, 112, 114),
)
# fmt: on
RANGES = ((3.1992, 0.075), (2.0, 0.047), (2.6, 0.061))
OFFSETS = np.array(
    list(itertools.product((-0.003, 0.003), (-0.002, 0.002), (-0.002, 0.002)))
)
SENSOR_SEED = 5372024
RESET_SEED = 7046113


def _world(source, index):
    profile = spec(CORNERS[index])
    arm = profile.pop("dynamics")
    root = scene_xml(source, form="adaptive", **profile)
    sensors = ET.SubElement(root, "sensor")
    for tip in TIPS:
        ET.SubElement(
            sensors,
            "contact",
            data="force",
            geom1=contact_name("right", tip),
            geom2="ball",
        )
    for sole in SOLES:
        ET.SubElement(sensors, "contact", data="force", geom1="floor", geom2=sole)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    arm.apply(model)
    return model


def _select(peak, weak, sole, gap, clearance):
    indices = [peak.argmax(), weak.argmin()]
    if clearance:
        indices.append(gap.argmin())
    indices.append(sole.argmin())
    # Distinct corner cases even if one profile attains several extrema.
    return list(dict.fromkeys(indices + peak.argsort()[::-1].tolist()))[:4]


def challenge(source, base, actor, index, stage):
    """Mine four hard releases per distance using training-only aim refinement."""
    import torch

    model = _world(source, index)
    count = len(OFFSETS) * 2
    lag = np.repeat([0, 10], len(OFFSETS))
    reset = np.tile(OFFSETS, (2, 1))
    q, commands = reference(model)
    start = np.tile(np.r_[0.0, q, np.zeros(model.nv)], (count, 1))
    start[:, 37:40] += reset
    ticks = np.maximum(0, np.arange(grip.START + 10) - lag[:, None])
    data = mj.MjData(model)
    lift = rollout.rollout(model, data, start, commands[ticks])[0]
    state = lift[np.arange(count), grip.START - 1 + lag]
    angles = grip.measure(
        lift[:, :, 8:37], first_step=1, sigma=0.0002, seed=SENSOR_SEED + index
    )
    sign = (-1) ** (np.arange(count) // 2)
    target = np.vstack(
        [np.column_stack((np.full(count, x), y * sign)) for x, y in RANGES]
    )
    state = np.tile(state, (len(RANGES), 1))
    obs = torch.from_numpy(np.column_stack((target, np.tile(angles, (len(RANGES), 1)))))
    with torch.no_grad():
        aim = base.corrected_aim(obs)
        for attempt in range(4):
            ctrl = actor.commands_for_aim(obs, aim).numpy()
            path, signals = rollout.rollout(model, data, state, ctrl)
            final = path[:, -1]
            vz = final[:, 81] - 0.5 * GRAVITY * DT
            rise = final[:, 39] - RIM_HEIGHT
            fall = np.sqrt(np.maximum(0, vz * vz + 2 * GRAVITY * rise))
            time = (vz + fall) / GRAVITY
            if attempt < 3:
                crossing = final[:, 37:39] + time[:, None] * final[:, 79:81]
                delta = torch.from_numpy((target - crossing) * np.array([0.95, 0.83]))
                aim = actor.applied_aim(aim + delta)
    height = final[:, 39] + vz**2 / (2 * GRAVITY)
    gap = centered_clearance(height, final[:, 79:81])[0]
    force = signals[..., ::3]
    finger = force[:, :, : len(TIPS)]
    sole = force[:, :, len(TIPS) :].reshape(*force.shape[:2], 2, -1).sum(-1)
    push = slice(PUSH[0] - grip.START, PUSH[1] - grip.START)
    peak = finger.max((1, 2))
    weak = finger[:, push, :2].min((1, 2))
    support = sole.min((1, 2))
    hard = []
    for j in (1, 2, 0):
        w = slice(j * count, (j + 1) * count)
        ids = _select(peak[w], weak[w], support[w], gap[w], stage >= 5)
        hard.append(np.column_stack((target[w][ids], lag[ids], reset[ids])))
    return np.vstack(hard)


def resets(index, stage, hard):
    rng = np.random.default_rng([RESET_SEED, min(stage, 3), index])
    anchor = np.array(
        [
            [2.0, 0, 0, 0, 0, 0],
            [2.6, 0, 0, 0, 0, 0],
            [3.2, 0, 0, 0, 0, 0],
            [3.2, 0.075, 10, 0.003, -0.002, -0.002],
            [2.0, 0.047, 0, -0.003, 0.002, -0.002],
            [3.2, 0.075, 0, 0.003, -0.002, 0.002],
        ]
    )
    if index:
        anchor[1:, 0] = rng.uniform(2, 3.2, 5)
        anchor[1:, 1] = anchor[1:, 0] * rng.uniform(-0.023, 0.023, 5)
        anchor[1:, 2] = rng.integers(0, 11, 5)
        anchor[1:, 3:] = rng.uniform(-1, 1, (5, 3)) * [0.003, 0.002, 0.002]
    if stage == 2:
        anchor[:3, 0] = [2.6, 3.2, 3.2]
        anchor[0, 1] = -0.061
        anchor[:3, 2] = [5, 0, 7]
        anchor[:3, 3:] = [0.003, -0.002, 0.002]
    rows = np.vstack((anchor, hard))
    return rows[:, :2], rows[:, 3:], rows[:, 2].astype(int), rng


def training_cases(source, base, actor, stage, workers):
    indices = PROFILES[stage - 1]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hard = dict(
            zip(
                indices,
                pool.map(lambda i: challenge(source, base, actor, i, stage), indices),
                strict=True,
            )
        )
    profiles = [NOMINAL, *(CORNERS[i] for i in indices)]
    # Apply the same high-load resets to the nominal reference profile.
    settings = [resets(j, stage, hard[i]) for j, i in enumerate((71, *indices))]
    return profiles, settings
