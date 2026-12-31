"""Stateful 500 Hz simulation controller with an explicit observation schedule."""

import numpy as np

from . import grip_history
from .arm_return import ArmReturn
from .arm_sensors import ArmFilter
from .camera import CameraStream
from .encoders import APPLY, CHANNELS, LAST, OBSERVE
from .motion import (
    AVERAGE,
    CORRECTION_STEP,
    DECISION,
    LATE_FIELDS,
    LATE_SAMPLES,
    SENSE,
    STEPS,
    WINDOW,
    command_window,
    correction_timing,
    joint_sensors,
    reference,
    sample_vector,
)
from .observer import ENDS, WIDTH
from .recovery import FOLLOW, Balance
from .recovery import START as RECOVERY_START
from .residual import add_residual as add_residual
from .scene import shot_form
from .steering import SteeringState


def update_commands(
    model,
    commands,
    prediction,
    *,
    late=False,
    grip=False,
    correction_step=CORRECTION_STEP,
):
    """Check an entire window before replacing any of the queued commands."""
    start = correction_step if late else DECISION
    length = DECISION + WINDOW - start
    if grip:
        start, length = APPLY, DECISION + WINDOW - APPLY
    elif not late:
        start, length = command_window(shot_form(model))
    _write_commands(model, commands, prediction, start, length, residual=late or grip)


def _write_commands(model, commands, prediction, start, length, *, residual=False):
    """Validate shape, numbers and current limits before any queue write."""
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.shape != (length, model.nu) or not np.isfinite(prediction).all():
        raise ValueError("Controller returned an invalid joint trajectory")
    window = commands[start : start + length]
    target = window + prediction if residual else prediction
    limits = model.jnt_range[1:30]
    if (target < limits[:, 0]).any() or (target > limits[:, 1]).any():
        raise ValueError("Controller target exceeds a joint range")
    window[:] = target


def pickup_actions(policy):
    """Map closed-window ticks to actions for ONNX and bound training policies."""
    actor = getattr(policy, "__self__", policy)
    actions = {}
    if getattr(actor, "support_feedback", None) is not None:
        step = getattr(actor, "support_window", grip_history.SUPPORT)
        actions[step.readout] = (step, actor.support_action)
    if getattr(actor, "wrist_feedback", None) is not None:
        if (
            getattr(actor, "support_window", None) != grip_history.PREPARED_SUPPORT
            or getattr(actor, "lift_feedback", None) is None
        ):
            raise ValueError("Wrist feedback requires prepared support and lift")
        step = grip_history.WRIST
        actions[step.readout] = (step, actor.wrist_action)
    if getattr(actor, "lift_feedback", None) is not None:
        step = grip_history.LIFT
        actions[step.readout] = (step, actor.early_action)
    return actions


def _pickup_delta(model, action, means, window):
    return _checked_delta(model, action(means), window)


def _checked_delta(model, prediction, window):
    delta = np.asarray(prediction, dtype=np.float64)
    if (
        delta.shape != (window.steps, model.nu)
        or not np.isfinite(delta).all()
        or np.any(delta[:, : window.first_motor])
    ):
        raise ValueError("Pickup may only change waist and arm commands")
    return delta


def prepare_pickup(model, commands, actions):
    """Queue fixed targets before any samples are taken, using zero input."""
    queued = {}
    for window, action in actions.values():
        if window.preset:
            delta = _pickup_delta(model, action, np.zeros(window.width), window)
            plan = delta[: window.preset].copy()
            _write_commands(
                model, commands, plan, window.start, len(plan), residual=True
            )
            queued[window] = plan
    return queued


def update_pickup(
    model, commands, action, means, *, window=grip_history.LIFT, queued=None
):
    _install_pickup(model, commands, action(means), window, queued)


def _install_pickup(model, commands, prediction, window, queued):
    delta = _checked_delta(model, prediction, window)
    start = window.start
    if window.preset and queued is None:
        raise ValueError("Missing prequeued pickup targets")
    if queued is not None:
        if not np.array_equal(queued, delta[: window.preset]):
            raise ArithmeticError("A sensor reading changed a prequeued pickup target")
        delta = delta[window.preset :]
        start = window.feedback_start
    _write_commands(model, commands, delta, start, len(delta), residual=True)


def apply_encoder_update(model, commands, delta, *, late=False):
    start = CORRECTION_STEP if late else APPLY
    return add_residual(model, commands[start : DECISION + WINDOW], delta)


def apply_lift(model, commands, delta, start, steering):
    """Bound the lift before computing any load or aim features from the plan."""
    if steering is not None and steering.policy.tracking is not None:
        steering.lift_scale = add_residual(
            model, commands[start : DECISION + WINDOW], delta
        )
        return steering.lift_scale
    update_commands(model, commands, delta, late=True, correction_step=start)
    return 1.0


class ShotController:
    """Queue one shot from a known ready pose, using only past measurements.

    Supply the hoop (forward, left) and ball (forward, up) in the fixed
    initial stance frame, in metres. Encoders are the 29 joint angles in
    radians, ordered by the deployment contract. Tick zero precedes the
    first physics step. Each observation is consumed before its command.
    """

    def __init__(
        self,
        model,
        target,
        policy,
        correction=None,
        bias_estimator=None,
        *,
        camera=None,
        camera_fallback=None,
        encoders=None,
        recovery=None,
        steering=None,
        inference_executor=None,
    ):
        if encoders is not None and any(
            item is not None for item in (correction, bias_estimator, camera)
        ):
            raise ValueError("Encoder-only control cannot use ball feedback")
        # Validate both hands' fixed collision shapes at setup. Repeating
        # the scan at the encoder readout costs much of the 2 ms tick.
        form = shot_form(model)
        self._window = command_window(form)
        self._adaptive = form == "adaptive"
        if inference_executor is not None and not self._adaptive:
            raise ValueError("Queued inference requires the adaptive encoder policy")
        self._executor = inference_executor
        self._pending = None
        self._expired = False
        self._arm_return = isinstance(recovery, ArmReturn)
        if self._adaptive:
            if any(
                x is not None
                for x in (
                    encoders,
                    correction,
                    bias_estimator,
                    camera,
                    None if self._arm_return else recovery,
                    steering,
                )
            ):
                raise ValueError(
                    "The adaptive shot accepts only its integrated encoder policy"
                )
            self._grip = np.empty(
                (grip_history.WINDOWS * grip_history.SAMPLES, grip_history.CHANNELS)
            )
        self._encoder_only = encoders is not None or self._adaptive
        if isinstance(encoders, ArmFilter):
            if not encoders.encoder_only or form != "overhead":
                raise ValueError("Expected overhead feedback without camera packets")
            camera, correction, encoders = encoders, encoders.correction, None
        if camera is not None and (correction is None or bias_estimator is not None):
            raise ValueError(
                "Sampled cameras require a late policy and their own filter"
            )
        if camera_fallback is not None and (
            not isinstance(camera, ArmFilter)
            or camera.encoder_only
            or not isinstance(camera_fallback, ArmFilter)
            or not camera_fallback.encoder_only
            or camera_fallback.calibration is not camera.calibration
            or camera_fallback.delayed is not camera.delayed
            or camera_fallback.grip is not camera.grip
            or camera.correction is not correction
        ):
            raise ValueError("Packet loss requires matching G1 arm and camera filters")
        self._camera = (
            None if camera is None else CameraStream(camera, fallback=camera_fallback)
        )
        if steering is not None and (correction is None or form != "overhead"):
            raise ValueError("Steering requires an overhead lift controller")
        if (
            steering is not None
            and steering.joint_filter is not None
            and camera is not None
            and (
                not isinstance(camera, ArmFilter)
                or camera.grip is not steering.joint_filter.grip
                or camera.calibration is not steering.joint_filter.calibration
            )
        ):
            raise ValueError("Adaptive inputs require the matching overhead arm filter")
        self._steer = None if steering is None else SteeringState(steering)
        self._encoders = encoders
        self.grip_scale = self.release_scale = 1.0
        if encoders is not None:
            self._angles = np.empty((LAST, CHANNELS))
        self._model = model
        self._target = sample_vector(target, 2, "target").copy()
        if self._steer is not None:
            self._target = self._steer.target(self._target)
        self._policy = policy
        self._pickup = pickup_actions(policy) if self._adaptive else {}
        self._correction = correction
        self._ends, self._apply = correction_timing(form)
        self._estimator = bias_estimator
        self._history = np.empty((ENDS[-1], WIDTH))
        self._bias = np.zeros(2)
        _, self._commands = reference(model)
        self._queued = prepare_pickup(model, self._commands, self._pickup)
        self._balance = None
        if self._arm_return:
            recovery.apply(model, self._commands, self._target)
        elif recovery is not None:
            recovery.check(model)
            self._balance = Balance(recovery)
        self._tick = 0
        self._early = np.empty((AVERAGE, 2))
        self._late = np.empty((len(LATE_SAMPLES), AVERAGE, len(LATE_FIELDS)))

    @property
    def finished(self):
        return self._tick == STEPS

    @property
    def encoder_only(self):
        return self._encoder_only

    @property
    def recovery_enabled(self):
        return self._arm_return or self._balance is not None

    @property
    def steering_enabled(self):
        return self._steer is not None

    def feedback_metrics(self):
        """Report measured feedback activity, without access to the simulator."""
        result = self._steer.metrics() if self.steering_enabled else {}
        if self._camera is not None and self._camera.fallback is not None:
            result["missing_camera_packets"] = self._camera.missing
            result["encoder_fallback_tick"] = self._camera.first_missing
        if self._balance is not None:
            result["ankle_feedback_rad"] = self._balance.peak
        return result

    def _install(self, window, prediction):
        if window is None:
            _write_commands(self._model, self._commands, prediction, *self._window)
        else:
            _install_pickup(
                self._model,
                self._commands,
                prediction,
                window,
                self._queued.get(window),
            )

    def _decide(self, tick, action, observation, window=None):
        if self._executor is None:
            self._install(window, action(observation))
            return
        due = self._window[0] if window is None else window.feedback_start
        if due <= tick or self._pending is not None:
            raise RuntimeError("Overlapping or noncausal encoder decisions")
        # The worker owns only a snapshot of this closed observation.
        # The model, motor tape, limits and pending state stay on this thread.
        task = self._executor.submit(action, observation.copy())
        self._pending = due, window, task

    def _deliver(self, tick):
        due, window, task = self._pending
        if tick < due:
            return
        if self._expired or not task.done():
            self._expired = True
            task.cancel()
            raise TimeoutError(f"Encoder prediction missed motor tick {due}")
        # Validation and worker errors must abort before any command is issued.
        self._install(window, task.result())
        self._pending = None

    def step(self, tick, ball=None, joints=None):
        """Return one PD target. With a sampled camera, pass the *delivered*
        packet only on its designated arrival tick. Encoders remain at 500 Hz,
        including the return to standing if enabled in the deployment.
        With packet loss enabled, a missing packet (None) switches remaining
        decisions to joint feedback. Invalid measurements still raise.
        """
        if (
            self.finished
            or not isinstance(tick, (int, np.integer))
            or isinstance(tick, bool)
            or tick != self._tick
        ):
            raise ValueError(
                f"Expected consecutive ticks in [0, {STEPS}), next {self._tick}"
            )
        if self.encoder_only and ball is not None:
            raise ValueError("Pass only joint angles in encoder-only mode")
        if self._pending is not None:
            self._deliver(tick)
        if self._adaptive and grip_history.FIRST <= tick <= grip_history.READOUT:
            self._grip[tick - grip_history.FIRST] = sample_vector(joints, 29, "joints")[
                grip_history.JOINTS
            ]
            if tick in self._pickup:
                window, action = self._pickup[tick]
                early = self._grip[: window.windows * grip_history.SAMPLES]
                means = grip_history.means(early, windows=window.windows)
                self._decide(tick, action, means, window)
            if tick == grip_history.READOUT:
                measured = np.concatenate(
                    (self._target, grip_history.means(self._grip))
                )
                self._decide(tick, self._policy, measured)
        if self._balance is not None and tick >= RECOVERY_START:
            target = self._balance.step(tick, joints)
            self._tick += 1
            return target
        if self._balance is not None and tick == FOLLOW:
            support = self._steer.support if self._steer is not None else None
            self._balance.apply_follow(self._model, self._commands, support=support)
        if self._steer is not None and 1 <= tick <= len(self._steer.angles):
            self._steer.angles[tick - 1] = sample_vector(joints, 29, "joints")
            if tick == ENDS[-1]:
                if self._camera is None:
                    self._steer.observe_hold(
                        self._steer.policy.dense
                        if self._estimator is not None
                        else None,
                        self._history[: tick - 1, :2],
                    )
                else:
                    self._steer.observe_hold(
                        self._camera.selected, self._camera.packets
                    )
                if self._steer.noisy and self._estimator is not None:
                    # Dense packets 1..89 have already been delivered. Replay
                    # their readings into the precomputed high-jitter filter.
                    stream = CameraStream(self._steer.policy.dense)
                    stream.packets[: tick - 1] = self._history[: tick - 1, :2]
                    stream.encoders[: tick - 1] = stream.camera.joints(
                        self._steer.angles[: tick - 1]
                    )
                    self._camera = stream
                if self._camera is not None:
                    self._camera.selection = self._steer.selection
        if self._encoders is not None:
            self._consume_joints(tick, joints)
        elif self._camera is not None:
            self._camera.accept(tick, ball, joints)
            if tick == ENDS[-1]:
                reading = self._camera.first()
                if self._steer is not None:
                    reading = self._steer.adjust_hold(reading)
                self._observation = np.r_[self._target, reading]
                update_commands(
                    self._model, self._commands, self._policy(self._observation)
                )
            if tick == self._ends[-1]:
                full = np.r_[self._observation, self._camera.late(self._observation)]
                self._correct(full)
        elif not self._adaptive:
            self._consume(tick, ball, joints)
        if self._steer is not None and tick <= self._steer.last_update:
            self._steer.update(self._model, self._commands, tick)
        self._tick += 1
        return self._commands[tick].copy()

    def _correct(self, full):
        # The joint-only lift may be calibrated on a separate ONNX graph.
        correction = self._correction
        if (
            self._camera is not None
            and self._camera.first_missing is not None
            and self._steer is not None
        ):
            self._steer.camera_lost()
        if (
            self._camera is not None
            and self._camera.selected is not self._camera.camera
        ):
            correction = self._camera.selected.correction
        apply_lift(
            self._model, self._commands, correction(full), self._apply, self._steer
        )
        if self._steer is not None:
            self._steer.redistribute(self._model, self._commands, full)

    def _consume_joints(self, tick, joints):
        if 1 <= tick <= LAST:
            self._angles[tick - 1] = joint_sensors(sample_vector(joints, 29, "joints"))
        if tick == SENSE.stop - 1:
            obs, self._preliminary = self._encoders.initial(
                self._target, self._angles[:tick]
            )
            _write_commands(
                self._model, self._commands, self._policy(obs), *self._window
            )
        elif tick == OBSERVE:
            delta, self._estimates = self._encoders.early(
                self._target,
                self._angles[:OBSERVE],
                self._preliminary,
                self._commands[DECISION:tick],
            )
            self.grip_scale = apply_encoder_update(self._model, self._commands, delta)
        elif tick == LAST:
            delta = self._encoders.late(self._target, self._angles, self._estimates)
            self.release_scale = apply_encoder_update(
                self._model, self._commands, delta, late=True
            )

    def _consume(self, tick, ball, joints):
        if self._estimator is not None and 1 <= tick <= ENDS[-1]:
            self._history[tick - 1, :2] = sample_vector(ball, 2, "ball")
            self._history[tick - 1, 2:] = joint_sensors(
                sample_vector(joints, 29, "joints")
            )
            if tick == ENDS[-1]:
                self._bias = self._estimator(self._history)
        if SENSE.start <= tick < SENSE.stop:
            self._early[tick - SENSE.start] = sample_vector(ball, 2, "ball")
            if tick == SENSE.stop - 1:
                self._observation = np.r_[
                    self._target, self._early.mean(0) - self._bias
                ]
                update_commands(
                    self._model, self._commands, self._policy(self._observation)
                )
        elif self._correction is not None and tick <= self._ends[-1]:
            for index, end in enumerate(self._ends):
                t = tick - (end + 1 - AVERAGE)
                if 0 <= t < AVERAGE:
                    sample = self._late[index, t]
                    sample[:2] = sample_vector(ball, 2, "ball") - self._bias
                    sample[2:] = joint_sensors(sample_vector(joints, 29, "joints"))
            if tick == self._ends[-1]:
                full = np.r_[self._observation, self._late.mean(1).ravel()]
                self._correct(full)
