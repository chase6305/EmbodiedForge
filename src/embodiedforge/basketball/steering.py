"""Causal ONNX adjustments for the overhead throw.

At tick 130 the lift plan is known. Predict motor loads using that plan
and past joint angles, then redistribute effort. At tick 146 observe how
the arms have actually moved and adjust aim. An optional update at tick 166
uses the response to both changes. In an adaptive tracking bundle, high
jitter selects four successive corrections. The effort-aware variant
observes through tick 178 and changes targets from tick 179. No step
consumes contact forces, simulator velocities, actuator gains, a motor delay
or a future pose.
"""

from dataclasses import dataclass

import numpy as np

from . import bearing, plan_guard, range_guard, sensing, spin
from . import jitter as jitter_policy
from . import trim as aim_trim
from .arm_sensors import JITTER_THRESHOLD, ArmFilter, coarse_feedback
from .motion import DECISION, LIFT_SAMPLES, WINDOW, sample_vector

LOAD_TICK = LIFT_SAMPLES[-1]
LOAD_STEP = 134  # Lead the left wrist peak at command 137 by three ticks.
AIM_TICK = 146
AIM_STEP = 154
FINAL_TICK = 166
FINAL_STEP = 170
END = DECISION + WINDOW
ARM_WINDOWS = ((8, 30), (40, 60), (70, 90), (90, 105), (105, 120), (120, LOAD_TICK))
LEG_WINDOWS = ((70, 90), (95, 115))
PLAN_WINDOWS = ((0, 20), (20, 40), (40, 50), (50, 62), (62, 72), (72, 85), (85, 101))
LEG_PITCH = (0, 3, 4, 6, 9, 10)
LOAD_INPUT = 237
LOAD_FACTORS = 19
AIM_INPUT = LOAD_INPUT + 30 + LOAD_FACTORS
NOISY_AIM_INPUT = AIM_INPUT + 3 * 15
FINAL_INPUT = NOISY_AIM_INPUT + 4 * 15 + 3 * 6 + 1
TRACK_TICKS = (LOAD_TICK, AIM_TICK, FINAL_TICK, 173)
TRACK_STEPS = (LOAD_STEP, 150, 170, 176)
# Tick 130 also runs the lift correction. Freeze its inputs there and
# spread the remaining two graphs across idle control periods. Neither
# graph reads an extra sample or changes a target before tick 134.
LOAD_COMPUTE = LOAD_TICK + 1
TRACK_COMPUTE = (LOAD_TICK + 2, *TRACK_TICKS[1:])
TRACK_WINDOWS = (
    (),
    (130, 136, 141, 146),
    (146, 152, 157, 162, 166),
    (166, 170, 173),
)
TRACK_WIDTHS = (LOAD_INPUT + LOAD_FACTORS, 315, 389, 433)
TRACK_STAGES = tuple(f"track{tick}" for tick in TRACK_TICKS)
EFFORT_COMPUTE = FINAL_TICK + 1
EFFORT_INPUT = TRACK_WIDTHS[2] + 2
LIFT_COMPUTE = LOAD_TICK + 3
LIFT_INPUT = TRACK_WIDTHS[0] + 2


@dataclass(frozen=True)
class TrackingSchedule:
    ticks: tuple[int, ...]
    steps: tuple[int, ...]
    windows: tuple[tuple[int, ...], ...]

    @property
    def stages(self):
        return tuple(f"track{tick}" for tick in self.ticks)

    @property
    def compute(self):
        return (LOAD_TICK + 2, *self.ticks[1:])


TRACKING = TrackingSchedule(TRACK_TICKS, TRACK_STEPS, TRACK_WINDOWS)
# The pressure correction reuses the request made at tick 166. Run its
# separate graph at 167 without reading a later measurement. The last graph
# combines aiming and pressure correction before the next command is due.
GUARDED = TrackingSchedule(
    (*TRACK_TICKS[:3], 178),
    (*TRACK_STEPS[:3], 179),
    (*TRACK_WINDOWS[:3], (166, 171, 178)),
)


def contract(
    *,
    final=False,
    tracking=False,
    guarded=False,
    adaptive_inputs=False,
    wide_aim=False,
    guarded_plan=False,
    trimmed=False,
    range_feedback=False,
):
    if range_feedback and not trimmed:
        raise ValueError("Long-range feedback requires off-axis trim")
    if trimmed and not guarded_plan:
        raise ValueError("Off-axis trim requires plan guard feedback")
    if guarded_plan and not wide_aim:
        raise ValueError("Plan guard requires the off-axis policy")
    if wide_aim and not adaptive_inputs:
        raise ValueError("Wide aim requires adaptive inputs")
    if adaptive_inputs and not guarded:
        raise ValueError("Adaptive inputs require an effort-aware release")
    if guarded and not tracking:
        raise ValueError("Effort prediction requires the tracking policy")
    result = {
        "kind": "g1-overhead-steering-v1",
        "observed_through": [LOAD_TICK, AIM_TICK],
        "apply_from": [LOAD_STEP, AIM_STEP],
        "stop_before": END,
        "load_inputs": LOAD_INPUT,
        "aim_inputs": AIM_INPUT,
        "joint_samples": [1, AIM_TICK],
        "units": "rad",
    }
    if final:
        result["observed_through"].append(FINAL_TICK)
        result["apply_from"].append(FINAL_STEP)
        result.update(
            joint_samples=[1, FINAL_TICK],
            noisy_aim_inputs=NOISY_AIM_INPUT,
            final_inputs=FINAL_INPUT,
            adaptive_jitter_mrad=JITTER_THRESHOLD,
        )
    if tracking:
        if not final:
            raise ValueError("Tracking requires the adaptive steering policy")
        schedule = GUARDED if guarded else TRACKING
        result.pop("noisy_aim_inputs")
        result.update(
            kind="g1-overhead-steering-v3" if guarded else "g1-overhead-steering-v2",
            joint_samples=[1, schedule.ticks[-1]],
            high_jitter={
                "observed_through": list(schedule.ticks),
                "apply_from": list(schedule.steps),
                "inputs": list(TRACK_WIDTHS),
                "windows": [list(edges) for edges in schedule.windows],
                "request_units": "m",
                "grip_through": 90,
            },
        )
        if guarded:
            result["high_jitter"]["effort"] = {
                "inputs": EFFORT_INPUT,
                "observed_through": FINAL_TICK,
                "compute_at": EFFORT_COMPUTE,
                "apply_from": FINAL_STEP,
                "joint_start": 15,
            }
    if adaptive_inputs:
        result.update(
            kind="g1-overhead-steering-v4",
            adaptive_jitter_mrad=sensing.JOINT_MRAD,
            input_selection=sensing.contract(),
        )
    if wide_aim:
        result.update(kind="g1-overhead-steering-v5", bearing=bearing.contract())
        result["high_jitter"]["lift_effort"] = {
            "inputs": LIFT_INPUT,
            "observed_through": LOAD_TICK,
            "compute_at": LIFT_COMPUTE,
            "apply_from": LOAD_STEP,
            "joint_start": 15,
        }
    if guarded_plan:
        result.update(kind="g1-overhead-steering-v6", plan_guard=plan_guard.contract())
    if trimmed:
        result.update(kind="g1-overhead-steering-v7", trim=aim_trim.contract())
    if range_feedback:
        result.update(
            kind="g1-overhead-steering-v8", range_guard=range_guard.contract()
        )
    return result


def parent_identity(manifest):
    """The learned corrections assume a specific pair of frozen lift graphs."""
    return {
        "policy": manifest["policy_sha256"],
        "court": manifest["court_sha256"],
        "lift": manifest["correction"]["sha256"],
        "observer": manifest["correction"]["bias_estimator_sha256"],
        "encoders": manifest["encoders"]["sha256"],
        "joint_lift": manifest["encoders"]["correction_sha256"],
    }


def load_inputs(observation, angles, plan):
    """Angles start at tick 1. Plan starts at tick 98 and already includes lift."""
    blocks = [observation]
    blocks.extend(angles[..., a:b, 14:].mean(-2) for a, b in ARM_WINDOWS)
    blocks.extend(angles[..., a:b, :][..., LEG_PITCH].mean(-2) for a, b in LEG_WINDOWS)
    blocks.extend(plan[..., a:b, 14:].mean(-2) for a, b in PLAN_WINDOWS)
    return np.concatenate(blocks, axis=-1)


def aim_inputs(previous, recent, factors):
    """Read ticks 131–138 and 139–146, including any response to lift."""
    return np.concatenate(
        (
            previous,
            recent[..., :8, 14:].mean(-2),
            recent[..., 8:16, 14:].mean(-2),
            factors,
        ),
        axis=-1,
    )


def aim_history(previous, delta):
    """Include the known adjustment, without reading any future joint state."""
    blocks = [previous]
    for a, b in ((1, 9), (9, 17), (17, 25)):
        blocks.append(delta[..., a:b, 14:].mean(-2))
    return np.concatenate(blocks, axis=-1)


def final_inputs(previous, recent):
    """Joint samples start at tick 131. History contains the bounded aim adjustment."""
    blocks = [previous[..., :AIM_INPUT]]
    for a, b in ((146, 152), (152, 158), (158, 162), (162, 166)):
        blocks.append(recent[..., a - LOAD_TICK : b - LOAD_TICK, 14:].mean(-2))
    for a, b in ((130, 146), (146, 156), (156, 166)):
        window = recent[..., a - LOAD_TICK : b - LOAD_TICK, :]
        blocks.append(window[..., LEG_PITCH].mean(-2))
    blocks.append(previous[..., AIM_INPUT:])
    return np.concatenate(blocks, axis=-1)


def track_inputs(previous, recent, request, index, *, schedule=TRACKING):
    """Append only the newly delivered angles and the previous applied request.

    The timestamp of recent[0] is tick 131. The same code runs on one
    trajectory at deployment and a batch of rollouts during training.
    """
    edges = schedule.windows[index]
    blocks = [previous]
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        window = recent[..., a - LOAD_TICK : b - LOAD_TICK, :]
        blocks.append(window[..., 14:].mean(-2))
        if i == 0 or i == len(edges) - 2:
            blocks.append(window[..., LEG_PITCH].mean(-2))
    blocks.append(request)
    return np.concatenate(blocks, axis=-1)


def _cpu_session(graph):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        graph, sess_options=options, providers=["CPUExecutionProvider"]
    )


class Adjustment:
    def __init__(self, graph, stage):
        self.session = _cpu_session(graph)
        layouts = {
            "load": (LOAD_INPUT, LOAD_STEP),
            "aim": (AIM_INPUT, AIM_STEP),
            "noisy_aim": (NOISY_AIM_INPUT, AIM_STEP),
            "final": (FINAL_INPUT, FINAL_STEP),
        }
        layouts["effort166"] = (EFFORT_INPUT, FINAL_STEP)
        layouts["effort130"] = (LIFT_INPUT, LOAD_STEP)
        for schedule in (TRACKING, GUARDED):
            for name, width, step in zip(
                schedule.stages, TRACK_WIDTHS, schedule.steps, strict=True
            ):
                layouts[name] = width, step
        self.width, start = layouts[stage]
        self.length = END - start
        expected = [("joint_delta", [1, self.length, 29])]
        if stage == "load":
            expected.append(("load_factors", [1, LOAD_FACTORS]))
        if stage in TRACK_STAGES or stage == GUARDED.stages[-1]:
            expected.append(("request", [1, 2]))
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if (
            [(i.name, i.shape) for i in inputs] != [("history", [1, self.width])]
            or [(o.name, o.shape) for o in outputs] != expected
            or any(o.type != "tensor(double)" for o in (*inputs, *outputs))
        ):
            raise ValueError("Incompatible overhead steering graph")
        self.names = [k for k, _ in expected]

    def __call__(self, values):
        x = sample_vector(values, self.width, "steering history")
        outputs = self.session.run(self.names, {"history": x[None]})
        if any(not np.isfinite(o).all() for o in outputs):
            raise ArithmeticError("Non-finite overhead steering adjustment")
        return tuple(o[0] for o in outputs)


class SplitAdjustment(Adjustment):
    """Evaluate the same final feedback map over two consecutive CPU periods."""

    def __init__(self, aim, effort):
        super().__init__(aim, GUARDED.stages[-1])
        self.effort = _cpu_session(effort)
        inputs = self.effort.get_inputs()
        outputs = self.effort.get_outputs()
        delta = [1, self.length, 29]
        if (
            [(i.name, i.shape) for i in inputs]
            != [("history", [1, self.width]), ("request", [1, 2]), ("proposal", delta)]
            or [(o.name, o.shape) for o in outputs] != [("joint_delta", delta)]
            or any(o.type != "tensor(double)" for o in (*inputs, *outputs))
        ):
            raise ValueError("Incompatible split effort graph")

    def begin(self, history):
        return super().__call__(history)

    def finish(self, history, proposal, request):
        inputs = {
            "history": history[None],
            "request": request[None],
            "proposal": proposal[None],
        }
        (delta,) = self.effort.run(["joint_delta"], inputs)
        if not np.isfinite(delta).all():
            raise ArithmeticError("Non-finite split effort adjustment")
        return delta[0], request

    def __call__(self, history):
        return self.finish(history, *self.begin(history))


@dataclass(frozen=True)
class Steering:
    load: Adjustment
    aim: Adjustment
    final: Adjustment | None = None
    noisy_aim: Adjustment | None = None
    dense: ArmFilter | None = None
    tracking: tuple[Adjustment, ...] | None = None
    effort: Adjustment | None = None
    joint_filter: ArmFilter | None = None
    lift_effort: Adjustment | None = None
    wide: bearing.Bearing | None = None
    guard: plan_guard.PlanGuard | None = None
    trim: aim_trim.Trim | None = None
    reach: range_guard.RangeGuard | None = None
    backspin: spin.Spin | None = None
    jitter: jitter_policy.Jitter | None = None

    @property
    def schedule(self):
        return GUARDED if self.effort is not None else TRACKING


class SteeringState:
    """One shot's memory. The shared ONNX sessions have no hidden state."""

    def __init__(self, policy):
        self.policy = policy
        horizon = FINAL_TICK if policy.final else AIM_TICK
        if policy.tracking is not None:
            horizon = policy.schedule.ticks[-1]
        self._compute = policy.schedule.compute
        self.angles = np.empty((horizon, 29))
        # The final trim starts at command 179 and reads only the frozen
        # decision at 178. Use that next control period for its two forecasts.
        self.last_update = aim_trim.APPLY if policy.trim is not None else horizon
        self.peak = 0.0
        self.scale = 1.0
        self.lift_scale = 1.0
        self.noisy = False
        self.selection = None
        self.adjustments = []
        self.off_axis = None
        self.bearing_scale = 1.0
        self.lift_effort_peak = 0.0
        self.plan_peak = 0.0
        self.trim_request = None
        self.support = None
        self.independent_roll = False
        self.pending = None
        self.range_peak = 0.0
        self.hold_offset = 0.0
        self.spin = None
        self.pulse = None
        self.fallback_roll = False
        self.opposite_reach = False
        self.reach_prediction = None

    def target(self, measured):
        """Split one target before either the streaming or batch lift decision."""
        if self.policy.wide is None:
            return measured
        self.measured = measured.copy()
        proxy, self.off_axis = self.policy.wide.plan(measured)
        return proxy

    def observe_hold(self, camera=None, packets=None):
        # A raw-sensor ablation skips the hold estimator entirely.
        if self.policy.joint_filter is None or camera is None:
            self.noisy = self.off_axis is not None or (
                self.policy.final is not None and coarse_feedback(self.angles)
            )
        else:
            self.selection = sensing.assess(
                self.policy.joint_filter,
                camera,
                packets,
                self.angles,
                off_axis=self.off_axis is not None,
            )
            self.noisy = self.selection.track

    def adjust_hold(self, reading):
        """Adapt only the controller's input. Preserve the observation tape."""
        if self.policy.reach is None or not range_guard.eligible(self.selection):
            return reading
        self.independent_roll = True
        adjusted = range_guard.hold(self.measured, reading)
        if self.policy.jitter is not None and self.policy.jitter.near:
            adjusted = jitter_policy.adjust_grip(self, adjusted)
        self.hold_offset = float(adjusted[0] - reading[0])
        return adjusted

    def camera_lost(self):
        """Recheck the wrist reserve when camera loss follows the grip estimate."""
        if (
            self.policy.jitter is not None
            and self.policy.reach is not None
            and self.off_axis is not None
            and not self.independent_roll
            and jitter_policy.in_domain(self)
        ):
            self.independent_roll = self.fallback_roll = True

    def metrics(self):
        record = {
            "steering_scale": self.scale,
            "max_steering_correction_rad": self.peak,
            "high_encoder_jitter": self.noisy,
        }
        if self.adjustments:
            record["tracking_requests_m"] = list(self.adjustments)
        if self.selection is not None:
            record.update(self.selection.metrics())
        if self.policy.tracking is not None:
            record["lift_scale"] = self.lift_scale
        if self.policy.lift_effort is not None:
            record["max_lift_effort_correction_rad"] = self.lift_effort_peak
        if self.policy.wide is not None:
            change = self.off_axis
            record.update(
                bearing_active=change is not None,
                bearing_limited=change.limited if change is not None else False,
                bearing_scale=self.bearing_scale,
                max_bearing_correction_rad=(
                    float(np.abs(change.commands).max()) * self.bearing_scale
                    if change is not None
                    else 0.0
                ),
            )
        if self.policy.guard is not None:
            record["max_plan_correction_rad"] = self.plan_peak
        if self.policy.trim is not None:
            record["trim_request_m"] = self.trim_request
            record["support_adjustment_rad"] = (
                0.0 if self.support is None else float(np.abs(self.support).max())
            )
        if self.policy.reach is not None:
            record.update(
                hold_offset_m=self.hold_offset,
                independent_roll=self.independent_roll,
                max_range_correction_rad=self.range_peak,
            )
        if self.spin is not None:
            record.update(self.spin.metrics())
        if self.policy.jitter is not None:
            record.update(
                jitter_active=self.pulse is not None,
                fallback_roll=self.fallback_roll,
                opposite_reach=self.opposite_reach,
            )
            if self.reach_prediction is not None:
                estimate, scale = self.reach_prediction
                record.update(
                    reach_estimate_m=estimate.tolist(), reach_requested_scale=scale
                )
            if self.pulse is not None:
                record.update(
                    jitter_phase=self.pulse.phase,
                    jitter_estimate_m=self.pulse.estimate.tolist(),
                    jitter_scale=self.pulse.scale,
                )
                if self.policy.jitter.near:
                    record["jitter_near_weight"] = self.pulse.near_weight
        return record

    def _apply(self, model, commands, step, delta):
        # Preserve the shape of the correction if a joint approaches a limit.
        from .residual import add_residual

        if self.independent_roll and step >= aim_trim.APPLY:
            delta = range_guard.roll_limit(model, commands[step:END], delta)
        scale = add_residual(model, commands[step:END], delta)
        self.peak = max(self.peak, scale * float(np.abs(delta).max()))
        self.scale = min(self.scale, scale)
        return scale

    def redistribute(self, model, commands, observation):
        self.previous = load_inputs(
            observation, self.angles[:LOAD_TICK], commands[DECISION:END]
        )
        if self.policy.tracking is None:
            self._load(model, commands)

    def _load(self, model, commands):
        delta, self.factors = self.policy.load(self.previous)
        self._apply(model, commands, LOAD_STEP, delta)
        if self.noisy and self.policy.tracking is not None:
            self.tracked = np.concatenate((self.previous, self.factors))

    def _track(self, model, commands, index):
        schedule = self.policy.schedule
        if index:
            recent = self.angles[LOAD_TICK : schedule.ticks[index]]
            if self.off_axis is not None and schedule.ticks[index] == bearing.LAST:
                recent = self.off_axis.compensate(
                    recent, self.previous, self.bearing_scale
                )
            self.tracked = track_inputs(
                self.tracked, recent, self.request, index, schedule=schedule
            )
        graph = self.policy.tracking[index]
        if isinstance(graph, SplitAdjustment):
            # Keep this pending result on the shot, never on a shared session.
            self.pending = graph.begin(self.tracked)
        else:
            self._commit(model, commands, schedule.steps[index], *graph(self.tracked))

    def _commit(self, model, commands, start, delta, request):
        scale = self._apply(model, commands, start, delta)
        self.request = request * scale
        self.adjustments.append(self.request.tolist())

    def _guard(self, model, commands, start, change):
        if change is not None:
            scale = self._apply(model, commands, start, change)
            self.plan_peak = max(self.plan_peak, scale * float(np.abs(change).max()))

    def protect_handoff(self, model, commands, bridge):
        change = aim_trim.handoff(
            self.previous, commands, bridge, self.policy.guard.scale
        )
        self._guard(model, commands, bearing.START, change)

    def _trim(self, model, commands):
        policy = self.policy.trim
        x = aim_trim.readings(self, commands)[None]
        gain = (
            self.policy.reach.lateral_gain(self.request)
            if self.range_peak >= 0.008
            else 1.0
        )
        delta, request = policy.aim(x, lateral_gain=gain)
        scale = self._apply(model, commands, aim_trim.APPLY, delta)
        self.trim_request = (request * scale * aim_trim.GAIN).tolist()
        self._guard(model, commands, aim_trim.APPLY, policy.protect(x, delta * scale))
        self.support = policy.support

    def update(self, model, commands, tick):
        """Dispatch the remaining decisions identically in streaming and replay."""
        if self.pulse is not None and tick in (GUARDED.ticks[-1], aim_trim.APPLY):
            # Both schedules forecast the original plan at the last decision.
            # Keep every command already issued and merge only the new tail.
            queue = commands[:END].copy()
            queue[jitter_policy.FIRST : aim_trim.APPLY] = self.pulse.previous
            self._update(model, queue, tick)
            commands[aim_trim.APPLY : END] = queue[aim_trim.APPLY :]
            if tick == aim_trim.APPLY:
                self.pulse.finish(model, commands)
            return
        self._update(model, commands, tick)
        if tick == jitter_policy.FIRST and self.policy.jitter is not None:
            self.pulse = self.policy.jitter.choose(self, commands)
            if self.pulse is not None:
                self.pulse.start(model, commands)

    def _update(self, model, commands, tick):
        forecast_tick = tick
        if self.pending is not None:
            # Finish the decision frozen at 178 before dispatching command 179.
            # Both the plan forecast and the trim must see the guarded queue.
            if tick != GUARDED.steps[-1]:
                raise RuntimeError("Missed split feedback deadline")
            graph = self.policy.tracking[-1]
            self._commit(
                model, commands, tick, *graph.finish(self.tracked, *self.pending)
            )
            self.pending = None
            forecast_tick = GUARDED.ticks[-1]
        elif self.policy.tracking is not None and tick == LOAD_COMPUTE:
            self._load(model, commands)
        elif self.noisy and self.policy.tracking is not None:
            if tick in self._compute:
                self._track(model, commands, self._compute.index(tick))
                if self.pending is not None:
                    return
            elif tick == LIFT_COMPUTE and self.policy.lift_effort is not None:
                (delta,) = self.policy.lift_effort(
                    np.concatenate((self.tracked, self.request))
                )
                if delta.any():
                    scale = self._apply(model, commands, LOAD_STEP, delta)
                    self.lift_effort_peak = float(np.abs(delta).max()) * scale
            elif tick == EFFORT_COMPUTE and self.policy.effort is not None:
                (delta,) = self.policy.effort(
                    np.concatenate((self.tracked, self.request))
                )
                self._apply(model, commands, FINAL_STEP, delta)
        elif tick == AIM_TICK:
            self.aim(model, commands)
        elif tick == FINAL_TICK and self.policy.final is not None:
            self.finish(model, commands)
        if self.policy.backspin is not None:
            self._spin(model, commands, tick)
        if self.off_axis is not None and tick == bearing.START:
            self.bearing_scale = self._apply(
                model, commands, tick, self.off_axis.commands
            )
            if self.policy.trim is not None:
                self.protect_handoff(model, commands, self.policy.trim.bridge)
        if self.off_axis is not None and self.policy.guard is not None:
            for index, (now, start, _) in enumerate(plan_guard.SCHEDULE):
                if forecast_tick == now:
                    change = self.policy.guard.correction(
                        index, self.previous, commands
                    )
                    self._guard(model, commands, start, change)
                    if (
                        start == range_guard.START
                        and self.independent_roll
                        and self.policy.reach is not None
                    ):
                        extra = self.policy.reach.correction(self, commands)
                        if extra is None and self.policy.jitter is not None:
                            extra = self._opposite_reach(commands)
                            self.opposite_reach = extra is not None
                        if extra is not None:
                            scale = self._apply(model, commands, start, extra)
                            self.range_peak = scale * float(np.abs(extra).max())
                            # Repeat the load forecast with the *actual* new queue.
                            self._guard(
                                model,
                                commands,
                                start,
                                self.policy.guard.correction(
                                    index, self.previous, commands
                                ),
                            )
                    break
            if tick == aim_trim.APPLY and self.policy.trim is not None:
                self._trim(model, commands)

    def _opposite_reach(self, commands):
        return jitter_policy.opposite_reach(self, commands)

    def _spin(self, model, commands, tick):
        # Commit only up to the next feedback window. The frozen aim and
        # final graphs still see their original queue at their decisions.
        if tick == spin.FIRST:
            self.spin = self.policy.backspin.choose(self, model, commands)
        if self.spin is None or not self.spin.active:
            return
        if tick == spin.FIRST:
            self.spin.apply(model, commands, spin.FIRST, AIM_STEP)
        elif tick == AIM_TICK:
            self.spin.apply(model, commands, AIM_STEP, FINAL_STEP)
        elif tick == FINAL_TICK:
            self.spin.apply(model, commands, FINAL_STEP, spin.LAST)
            self.spin.correct(model, commands, self.angles, self.policy.backspin)
            if self.policy.backspin.guarded:
                # The tracking and off-axis paths already declined the pulse.
                # The recovery controller consumes this only after release.
                self.support = self.policy.backspin.balance(
                    np.linalg.norm(self.measured)
                )
        elif tick == spin.REFINE and self.policy.backspin.refined:
            self.spin.refine(model, commands, self.angles, self.policy.backspin)

    def _recent(self, stop):
        if self.spin is not None and self.spin.active:
            return self.spin.recent(self.angles, stop)
        return self.angles[LOAD_TICK:stop]

    def aim(self, model, commands):
        values = aim_inputs(self.previous, self._recent(AIM_TICK), self.factors)
        (delta,) = self.policy.aim(values)
        if self.noisy:
            (extra,) = self.policy.noisy_aim(aim_history(values, delta))
            delta = delta + extra
        scale = self._apply(model, commands, AIM_STEP, delta)
        if self.policy.final is not None:
            self.applied = aim_history(values, delta * scale)

    def finish(self, model, commands):
        x = final_inputs(self.applied, self._recent(FINAL_TICK))
        (delta,) = self.policy.final(np.r_[x, float(self.noisy)])
        self._apply(model, commands, FINAL_STEP, delta)
