"""Calibrate the first arm observer on loaded, delayed motion prefixes."""

import mujoco as mj
import numpy as np

from .arm_sensors import FIRST, bins
from .grip import HOLD, PHASES, RANK, GripCalibration
from .motion import AVERAGE, reference
from .steering_samples import DERATED, NOMINAL, _simulate, drives


def _settings(rng):
    u = rng.uniform
    yield DERATED
    yield DERATED
    yield NOMINAL
    yield NOMINAL
    yield (u(0.58, 0.635), u(0.75, 1.05), 1.0, 1.0, 1.0)
    yield (u(0.62, 0.635), u(0.75, 0.82), u(1, 1.023), u(0.977, 1), u(0.935, 0.985))
    for mixed in (False, True):
        parameters = (
            u(0.58, 0.635),
            u(0.75, 1.05),
            u(0.976, 1.024),
            u(0.976, 1.024),
            u(0.925, 1),
        )
        if mixed:
            parameters += (u(0.99, 1.01), u(0.976, 1.024), u(0, 0.018))
        yield parameters


def _hold(parent, params, delay, rng, threads, count):
    model = parent.model(mass=params[0], friction=params[1])
    drives(params).apply(model)
    pool = [mj.MjData(model) for _ in range(min(count, threads))]
    q, ref = reference(model)
    initial = np.tile(np.r_[q, np.zeros(model.nv)], (count, 1))
    initial[:, 36:39] += rng.uniform(-1, 1, (count, 3)) * [0.0033, 0.002, 0.002]
    hold = np.pad(ref[:HOLD], ((delay, 0), (0, 0)), mode="edge")
    path = _simulate(model, pool, initial, np.tile(hold, (count, 1, 1)))
    ball = path[:, :HOLD, [36, 38]].reshape(count, -1)
    angles = bins(path[:, :HOLD, 7 + FIRST : 36]).reshape(count, -1)
    # Only the supervised label follows the motor queue. Observations stop
    # at the same wall-clock tick in every calibration and deployment.
    target = path[:, -AVERAGE:, [36, 38]].mean(axis=1)
    return np.column_stack((ball, angles, target))


def fit_grip(parent, threads, seed):
    rng = np.random.default_rng(seed)
    means, factors = [], []
    count = 0
    for delay in range(PHASES):
        data = np.concatenate(
            [
                _hold(parent, params, delay, rng, threads, 72)
                for _ in range(2)
                for params in _settings(rng)
            ]
        )
        values, vectors = np.linalg.eigh(np.cov(data, rowvar=False))
        means.append(data.mean(axis=0))
        factors.append(vectors[:, -RANK:] * np.sqrt(np.maximum(0, values[-RANK:])))
        count += len(data)
    return GripCalibration(np.stack(means), np.stack(factors)), count
