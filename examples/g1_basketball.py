"""Stream a calibrated G1 ONNX bundle in MuJoCo and verify every control step.

    python examples/g1_basketball.py --bundle runs/g1/bundle --period 10 --latency 6
    python examples/g1_basketball.py --bundle runs/g1/bundle --rate-hz 30 --latency 6
    python examples/g1_basketball.py --bundle runs/g1/with-encoders --encoder-only
    python examples/g1_basketball.py --bundle runs/g1/overhead --encoder-only --motor-delay 10
    python examples/g1_basketball.py --bundle runs/g1/arc --court arena --high-noise --settle

All clocks count 2 ms ticks. Initial positioning is done before the shot.
The controller sees joint angles and, optionally, delayed ball measurements.
This example runs in simulation, without the training libraries or meshes.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball import COURTS
from embodiedforge.basketball.camera import CameraProfile, dropped_arrivals
from embodiedforge.basketball.court import KNOTS, NQ, NV, knots, model_knots
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import STEPS, Spot, place, reference
from embodiedforge.basketball.recovery import HOLD_STEPS, settling_metrics
from embodiedforge.basketball.replay import observation, replay
from embodiedforge.basketball.scene import DT


def stream(
    deployment,
    spot,
    profile,
    offset,
    motor_delay=0,
    *,
    court="original",
    high_noise=False,
    seed=42,
    settle=False,
    camera_loss=0.0,
    camera_cut=None,
):
    """Deliver packets causally. No record of a future state is available."""
    if type(motor_delay) is not int or not 0 <= motor_delay <= 10:
        raise ValueError("Expected a motor delay of 0 to 10 ticks")
    model = deployment.model(court=court)
    camera = deployment.camera_filter(profile) if profile is not None else None
    lost = dropped_arrivals(camera, [seed, 1], probability=camera_loss, cut=camera_cut)

    def start():
        return deployment.controller(
            spot.target,
            camera=camera,
            encoder_only=profile is None,
            allow_packet_loss=camera_loss > 0 or camera_cut is not None,
        )

    controller = start()
    if settle and not controller.recovery_enabled:
        raise ValueError("The extended hold requires a bundle with recovery")
    qpos, _ = reference(model)
    qpos[36:39] += offset
    data = mj.MjData(model)
    data.qpos[:] = place(qpos, spot)
    pending = {}
    captures = set(camera.late.ticks) if camera is not None else set()
    horizon = STEPS + HOLD_STEPS if settle else STEPS
    commands = np.empty((horizon, model.nu))
    requests = np.empty((STEPS, model.nu))
    measured = np.empty_like(requests)
    packets = {}
    states = np.empty((horizon, NQ + NV))
    net = np.empty((horizon, *KNOTS.shape)) if model.nflex else None
    if net is not None:
        rest = model_knots(model)
    rng = np.random.default_rng(seed)
    jitter = np.zeros_like(requests)
    if high_noise:
        jitter = rng.normal(0, 0.0008, requests.shape) + rng.normal(0, 0.0002, model.nu)
        bias = rng.uniform(-0.0003, 0.0003, 2)
    for tick in range(horizon):
        if tick in captures:
            # Simulated position sample in the fixed stance frame.
            ball_xz = observation(spot, data.qpos[36:39])[2:]
            if high_noise:
                ball_xz += bias + rng.normal(0, 0.002, 2)
            arrival = tick + profile.latency
            if arrival not in lost:
                pending[arrival] = ball_xz
        if tick < STEPS:
            delivered = pending.pop(tick, None)
            if delivered is not None:
                packets[tick] = delivered.copy()
            measured[tick] = data.qpos[7:36] + jitter[tick]
            requests[tick] = controller.step(tick, delivered, measured[tick])
        # Drain all delayed commands, then hold the final reference.
        data.ctrl[:] = requests[min(STEPS - 1, max(0, tick - motor_delay))]
        commands[tick] = data.ctrl
        mj.mj_step(model, data)
        states[tick, :NQ] = data.qpos[:NQ]
        states[tick, NQ:] = data.qvel[:NV]
        if net is not None:
            net[tick] = knots(data.qpos, rest)
    if pending or not controller.finished or np.any(data.warning.number):
        raise RuntimeError("Invalid streaming run")

    # Independently re-run with the scoring harness. Only report metrics
    # after checking both the command sequence and the resulting trajectory.
    if high_noise or settle or lost:
        # Replay the same delivered packets through a fresh controller,
        # then let the scorer see only the commands after the motor queue.
        other = start()
        reissued = np.stack(
            [other.step(t, packets.get(t), angles) for t, angles in enumerate(measured)]
        )
        np.testing.assert_array_equal(reissued, requests)
        indices = np.clip(np.arange(horizon) - motor_delay, 0, STEPS - 1)
        checked = replay(
            model,
            spot,
            offset=offset,
            applied_controls=reissued[indices],
            record_net=net is not None,
        )
    else:
        checked = replay(
            model,
            spot,
            deployment,
            offset=offset,
            delay=motor_delay,
            correction=deployment.correction if camera is not None else None,
            encoders=deployment.encoders if profile is None else None,
            camera_filter=camera,
            recovery=deployment.recovery,
            steering=deployment.steering,
            record_net=net is not None,
        )
    np.testing.assert_allclose(commands, checked.commands, rtol=0, atol=2e-6)
    np.testing.assert_allclose(states, checked.states[1:], rtol=0, atol=1e-5)
    if net is not None:
        np.testing.assert_allclose(net, checked.net[1:], rtol=0, atol=2e-7)
    return {
        "simulation_only": True,
        "form": deployment.form,
        "recovery": controller.recovery_enabled,
        "steering": controller.steering_enabled,
        "motor_delay_ms": 1000 * motor_delay * DT,
        "court": court,
        "checked_steps": horizon,
        "high_noise": high_noise,
        "noise_seed": seed if high_noise or camera_loss else None,
        "encoder_only": controller.encoder_only,
        "camera_hz": float(round(1 / DT) / profile.period) if profile else None,
        "latency_ms": 1000 * profile.latency * DT if profile else None,
        "phase_ticks": profile.phase if profile else None,
        "ball_samples": len(packets),
        "camera_loss_probability": camera_loss,
        "camera_cut_tick": camera_cut,
        "offset_mm": (np.asarray(offset) * 1000).tolist(),
        "max_command_delta_rad": float(np.abs(commands - checked.commands).max()),
        "max_ball_delta_m": float(
            np.linalg.norm(states[:, 36:39] - checked.states[1:, 36:39], axis=1).max()
        ),
        **checked.metrics,
        **controller.feedback_metrics(),
        **(
            settling_metrics(checked, deployment.recovery.targets[-1]) if settle else {}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--court", choices=COURTS, default="original")
    parser.add_argument(
        "--high-noise",
        action="store_true",
        help="add 0.8 mrad joint jitter and 2 mm camera noise, plus fixed biases",
    )
    parser.add_argument("--seed", type=int, default=42, help="sensor noise seed")
    parser.add_argument(
        "--settle", action="store_true", help="check 2.7 additional seconds at rest"
    )
    parser.add_argument("--distance", type=float, default=2.2, help="range in metres")
    parser.add_argument("--bearing", type=float, default=-16.0, help="court degrees")
    parser.add_argument(
        "--aim-error", type=float, default=0.0, help="yaw error in degrees"
    )
    parser.add_argument(
        "--offset-mm",
        type=float,
        nargs=3,
        default=[0, 0, 0],
        metavar=("FORWARD", "LEFT", "UP"),
        help="initial ball shift",
    )
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument(
        "--period", type=int, default=10, help="ticks per camera sample"
    )
    timing.add_argument(
        "--rate-hz", type=int, help="camera frequency, e.g. 30 or 60 Hz"
    )
    parser.add_argument("--latency", type=int, default=6, help="packet delay in ticks")
    parser.add_argument("--phase", type=int, default=0, help="camera phase in ticks")
    parser.add_argument(
        "--camera-loss",
        type=float,
        default=0.0,
        help="probability of a lost packet (0 to 1)",
    )
    parser.add_argument(
        "--camera-cut",
        type=int,
        help="withhold arrivals from this tick, using joint feedback",
    )
    parser.add_argument(
        "--motor-delay",
        type=int,
        default=0,
        choices=range(11),
        help="delay the simulated motors by this many 2 ms ticks, unknown to the policy",
    )
    parser.add_argument(
        "--encoder-only",
        action="store_true",
        help="supply no ball data to the controller",
    )
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Expected a nonnegative seed")
    if not 0 <= args.camera_loss <= 1 or (
        args.camera_cut is not None and args.camera_cut < 0
    ):
        parser.error(
            "Expected a probability in [0, 1] and a nonnegative camera cut tick"
        )
    if args.encoder_only and (args.camera_loss or args.camera_cut is not None):
        parser.error("Camera loss requires camera feedback")
    spot = Spot("stream", args.distance, args.bearing, args.aim_error)
    profile = None
    if not args.encoder_only:
        if args.rate_hz is None:
            profile = CameraProfile(args.period, args.latency, args.phase)
        else:
            profile = CameraProfile.from_hz(
                args.rate_hz, latency=args.latency, phase=args.phase
            )
    offset = np.asarray(args.offset_mm) * 0.001
    result = stream(
        Deployment(args.bundle),
        spot,
        profile,
        offset,
        args.motor_delay,
        court=args.court,
        high_noise=args.high_noise,
        seed=args.seed,
        settle=args.settle,
        camera_loss=args.camera_loss,
        camera_cut=args.camera_cut,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
