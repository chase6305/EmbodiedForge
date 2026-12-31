"""Repeat nominal shots with streaming inputs and compare to a recorded run."""

from importlib.metadata import version
from time import perf_counter_ns

import mujoco as mj
import numpy as np

from .control import ShotController
from .court import KNOTS, NQ, NV, knots, model_knots
from .deploy import Deployment
from .motion import SPOTS, STEPS, place, reference, rotation
from .recording import load_recording


def _simulate(model, controllers, physics, threads):
    """No recorded states or commands are available to this function."""
    count = len(controllers)
    if physics == "mjbatch":
        from mjbatch import Batch

        batch = Batch(model, count, num_threads=threads)
        q, v, control = [batch.bind(key) for key in ("qpos", "qvel", "ctrl")]
        advance = batch.step
    elif physics == "mujoco" and threads == 1:
        worlds = [mj.MjData(model) for _ in range(count)]
        q = np.empty((count, model.nq))
        v = np.empty((count, model.nv))
        control = np.empty((count, model.nu))

        def advance():
            for i, data in enumerate(worlds):
                data.qpos[:], data.qvel[:], data.ctrl[:] = q[i], v[i], control[i]
                mj.mj_step(model, data)
                q[i], v[i] = data.qpos, data.qvel

    else:
        raise ValueError("Use physics=mujoco with one thread, or physics=mjbatch")
    start, _ = reference(model)
    q[:] = [place(start, s) for s in SPOTS]
    v[:] = 0
    origin = np.array([spot.origin for spot in SPOTS])
    forward = np.array([rotation(s.yaw)[:, 0] for s in SPOTS])
    states = np.empty((count, STEPS + 1, NQ + NV))
    states[:, 0] = np.column_stack((q[:, :NQ], v[:, :NV]))
    net = None
    if model.nflex:
        rest = model_knots(model)
        net = np.empty((count, STEPS + 1, *KNOTS.shape))
        net[:, 0] = knots(q, rest)
    commands = np.empty((count, STEPS, model.nu))
    latency = np.empty(STEPS)
    encoder_only = all(c.encoder_only for c in controllers)
    for tick in range(STEPS):
        before = perf_counter_ns()
        balls = (
            [None] * count
            if encoder_only
            else np.column_stack((((q[:, 36:38] - origin) * forward).sum(1), q[:, 38]))
        )
        for i, controller in enumerate(controllers):
            control[i] = controller.step(tick, balls[i], q[i, 7:36])
        latency[tick] = (perf_counter_ns() - before) * 1e-6
        commands[:, tick] = control
        advance()
        states[:, tick + 1, :NQ] = q[:, :NQ]
        states[:, tick + 1, NQ:] = v[:, :NV]
        if net is not None:
            net[:, tick + 1] = knots(q, rest)
    return states, commands, latency, net


def audit(bundle, evaluation, *, physics="mujoco", threads=1):
    """Verify the identity of the deployment and maximum per-sample deviations."""
    if type(threads) is not int or not 1 <= threads <= len(SPOTS):
        raise ValueError(f"Expected between 1 and {len(SPOTS)} worker threads")
    recorded = load_recording(evaluation)
    actor = Deployment(bundle)
    correction, estimator = actor.feedback_for(recorded.run)
    encoders = actor.encoders if recorded.run.get("encoders_sha256") else None
    court = recorded.run.get("court", "original")
    model = actor.model(court=court)
    controllers = [
        ShotController(
            model,
            s.target,
            actor,
            correction,
            estimator,
            encoders=encoders,
            recovery=actor.recovery,
            steering=actor.steering if recorded.run.get("steering_sha256") else None,
        )
        for s in SPOTS
    ]
    states, commands, latency, net = _simulate(model, controllers, physics, threads)
    if not np.isfinite(commands).all() or not np.isfinite(states).all():
        raise ArithmeticError("Nonfinite streaming replay")
    delta = abs(states - recorded.states)
    max_control = float(abs(commands - recorded.commands).max())
    max_q = float(delta[:, :, :NQ].max())
    max_v = float(delta[:, :, NQ:].max())
    max_net = None if net is None else float(abs(net - recorded.net).max())
    return {
        "passed": max_control < 2e-6
        and max_q < 1e-5
        and max_v < 1e-4
        and (max_net is None or max_net < 1e-5),
        "court": court,
        "max_net_coordinate_delta_m": max_net,
        "physics": physics,
        "encoder_only": all(c.encoder_only for c in controllers),
        "recovery": actor.recovery is not None,
        "steering": controllers[0].steering_enabled,
        "version": version(physics),
        "mujoco": version("mujoco"),
        "threads": threads,
        "shots": len(SPOTS),
        "steps_per_shot": STEPS,
        "max_control_rad": max_control,
        "max_qpos_delta": max_q,
        "max_qvel_delta": max_v,
        "max_ball_position_delta_m": float(
            np.linalg.norm(delta[:, :, 36:39], axis=-1).max()
        ),
        "control_batch_p95_ms": float(np.quantile(latency, 0.95)),
        "control_batch_max_ms": float(latency.max()),
    }
