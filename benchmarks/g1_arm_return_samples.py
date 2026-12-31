"""Reconstruct native training states for the G1 return to stance.

Only reset names and the frozen throw are inputs. The encoder readings
and all commands leading up to the return are regenerated on every run.
"""

import json
from pathlib import Path

import evaluate_g1_hold as ev
import mujoco as mj
import numpy as np
from g1_ball_trials import SHOTS
from g1_foot_load import effort_ratio, instrumented_profile
from mujoco import rollout

from embodiedforge.basketball.arm_return import LENGTH, START
from embodiedforge.basketball.motion import reference
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.scene import DT, SOLES, SPEED


def read_samples(path):
    samples = json.loads(Path(path).read_bytes())
    if (
        not isinstance(samples, dict)
        or set(samples) != {"seed", "distance"}
        or not isinstance(samples["distance"], list)
        or not samples["distance"]
    ):
        raise ValueError("Expected a seed and a list of distance cases")
    ids = {}
    rows = [samples["seed"], *samples["distance"]]
    for case in rows:
        if not isinstance(case, list) or len(case) != 3:
            raise ValueError("Use [group, profile, slot] for each training case")
        name, index, slot = case
        if (
            not isinstance(name, str)
            or type(index) is not int
            or type(slot) is not int
            or not 0 <= slot < SHOTS
        ):
            raise ValueError("Invalid return training case")
        if name not in ids:
            ids[name] = ev.select("train", [name])[name]
        if index not in ids[name]:
            raise ValueError("Arm return requires training profiles")
    if len(set(map(tuple, rows[1:]))) != len(rows) - 1:
        raise ValueError("Duplicate distance case")
    return samples


def pickup(actor, source, kind, index, split="train"):
    """Propagate all delayed commands from rest to the first return target."""
    trial = ev.draw(kind, index, split)
    rep = ev.hr.simulate(source, actor, trial)
    m = instrumented_profile(source, trial.dynamics, trial.shift[0], trial.shift[1:])
    base = reference(m)[1]
    state = rep.states[:, -1].copy()
    # The last stored sample is the state entering END - 1.
    u = base[ev.hr.END - 1 : START]
    state = rollout.rollout(m, mj.MjData(m), state, np.tile(u, (len(state), 1, 1)))[0][
        :, -1
    ]
    np.testing.assert_allclose(
        state[:, 0], (START + trial.delay) * DT, rtol=0, atol=1e-12
    )
    return m, state, base, trial


def hold(model, x, commands):
    """Check all sole forces and limits from the return through the final hold.

    Use the last 261 poses to cover the union of the last half-second
    windows for delays between zero and ten motor ticks. This local court
    has no rim or net and does not measure made shots.
    """
    if commands.shape != (len(x), LENGTH, model.nu):
        raise ValueError("Use one return per initial state")
    u = np.pad(commands, ((0, 0), (0, HOLD_STEPS), (0, 0)), mode="edge")
    path, sensor = rollout.rollout(model, mj.MjData(model), x, u)
    feet = sensor[:, :, : 3 * len(SOLES) : 3].reshape(len(x), -1, 2, 4).sum(-1)
    states = np.concatenate([x[:, None], path], axis=1)
    speed = np.linalg.norm(states[:, -261:, 44:47], axis=2).max(1)
    rate = np.linalg.norm(states[:, -261:, 47:50], axis=2).max(1)
    err = abs(states[:, -261:, 23:37] - commands[:, [-1], 15:29]).max((1, 2))
    demand = effort_ratio(model, states[:, :-1], u).max((1, 2))
    vmax = abs(states[:, :, 50:79] / SPEED).max((1, 2))
    values = dict(
        foot_n=feet.min((1, 2)),
        demand=demand,
        speed_fraction=vmax,
        rest_speed_m_s=speed,
        rest_rate_rad_s=rate,
        arm_error_rad=err,
    )
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ArithmeticError("Non-finite arm return simulation")
    return states[:, :, 1:], values


def summary(values):
    """Independent limits for post-release commands and the held posture."""
    good = (
        (values["foot_n"] > 0)
        & (values["demand"] < 1)
        & (values["speed_fraction"] < 1)
        & (values["rest_speed_m_s"] < 0.01)
        & (values["rest_rate_rad_s"] < 0.02)
        & (values["arm_error_rad"] < 0.05)
    )
    return dict(
        shots=good.size,
        passed=int(good.sum()),
        minimum_foot_n=float(values["foot_n"].min()),
        **{"peak_" + k: float(a.max()) for k, a in values.items() if k != "foot_n"},
    )
