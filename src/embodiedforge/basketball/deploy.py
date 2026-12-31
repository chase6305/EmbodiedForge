"""Standalone CPU ONNX inference for simulation. No learner imports on load."""

import hashlib
import io
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from ..runtime.artifacts import write_json
from ..runtime.records import managed_run, run_identity
from . import grip_history, split_feedback
from . import jitter as jitter_motion
from . import spin as spin_motion
from . import wrist as wrist_motion
from .arm_return import ArmReturn
from .arm_sensors import ArmCalibration, ArmFilter
from .bearing import Bearing
from .camera import Calibration, CameraFilter, CameraProfile
from .encoders import EncoderFeedback
from .grip import GripCalibration
from .motion import (
    LATE_INPUTS,
    SPOTS,
    command_window,
    contract,
    correction_contract,
    correction_timing,
    reference,
)
from .observer import BiasEstimator, PhaseObserver
from .plan_guard import PlanGuard
from .range_guard import RangeGuard
from .recovery import Recovery
from .scene import BALL_MASS, BALL_RADIUS, scene_xml, set_ball, shot_form
from .steering import GUARDED, TRACKING, Adjustment, Steering, parent_identity
from .steering import contract as steering_contract
from .trim import Trim

OPSET = 18


def _session(graph):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        graph, sess_options=options, providers=["CPUExecutionProvider"]
    )


class _Network:
    def __init__(
        self,
        graph,
        *,
        late=False,
        form="two-hand",
        lift=False,
        support=None,
        wrist=False,
    ):
        self.session = _session(graph)
        self.pickup_sessions = {}
        self.output = "joint_correction" if late else "joint_targets"
        self.support_window = support
        self.wrist = wrist
        self.width = (
            LATE_INPUTS
            if late
            else (2 + grip_history.WIDTH if form == "adaptive" else 4)
        )
        self.steps = (
            correction_contract(form)["delta_steps"]
            if late
            else command_window(form)[1]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        windows = _pickup_windows(support, wrist=wrist) if lift else ()
        if (
            len(inputs) != 1
            or inputs[0].name != "observation"
            or inputs[0].shape != [1, self.width]
            or inputs[0].type != "tensor(float)"
            or (lift and (late or form != "adaptive"))
            or (not lift and (support is not None or wrist))
            or len(outputs) != 1 + len(windows)
            or any(
                output.name != window.output
                or output.type != "tensor(float)"
                or output.shape != [1, window.steps, 29]
                for output, window in zip(outputs[1:], windows, strict=True)
            )
            or outputs[0].name != self.output
            or outputs[0].type != "tensor(float)"
            or outputs[0].shape != [1, self.steps, 29]
        ):
            raise ValueError("Unexpected shot policy input or output contract")

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (self.width,) or not np.isfinite(obs).all():
            raise ValueError(f"Expected {self.width} finite observation values")
        out = self.session.run([self.output], {"observation": obs[None, :]})[0]
        if out.shape != (1, self.steps, 29) or not np.isfinite(out).all():
            raise ArithmeticError("Invalid ONNX joint targets")
        return out[0]

    def load_pickup_graphs(self, folder, manifest):
        """Isolate early control from the much larger launch calculation."""
        spec = manifest["pickup_graphs"]
        windows = _pickup_windows(self.support_window, wrist=self.wrist)
        if (
            not isinstance(spec, dict)
            or "lift_feedback" not in manifest
            or spec.get("policy_sha256") != manifest["policy_sha256"]
            or not isinstance(spec.get("outputs"), dict)
            or set(spec["outputs"]) != {w.output for w in windows}
        ):
            raise ValueError("Incompatible pickup graphs")
        sessions = {}
        for window in windows:
            name = window.output
            payload = (folder / f"{name}.onnx").read_bytes()
            if _sha(payload) != spec["outputs"][name]:
                raise ValueError(f"Modified pickup graph for {name}")
            sessions[name] = _pickup_session(payload, window)
        self.pickup_sessions = sessions

    def _pickup(self, means, window):
        observation = _pickup_input(means, window)
        session = self.pickup_sessions.get(window.output, self.session)
        out = session.run([window.output], {"observation": observation})[0]
        if out.shape != (1, window.steps, 29) or not np.isfinite(out).all():
            raise ArithmeticError("Invalid ONNX pickup correction")
        return out[0]

    def early_action(self, means):
        return self._pickup(means, grip_history.LIFT)

    def support_action(self, means):
        return self._pickup(means, self.support_window)

    def wrist_action(self, means):
        return self._pickup(means, grip_history.WRIST)


def _pickup_input(means, window):
    x = np.asarray(means, dtype=np.float32)
    if x.shape != (window.width,) or not np.isfinite(x).all():
        raise ValueError("Expected finite early encoder means")
    obs = np.zeros((1, 2 + grip_history.WIDTH), dtype=np.float32)
    obs[0, 2 : 2 + window.width] = x
    return obs


def _pickup_windows(support, *, wrist=False):
    """Order matches the output ports in CalibratedShot."""
    if wrist and support != grip_history.PREPARED_SUPPORT:
        raise ValueError("Wrist clearance requires the prepared support pulse")
    windows = [grip_history.LIFT]
    if support is not None:
        windows.append(support)
    if wrist:
        windows.append(grip_history.WRIST)
    return tuple(windows)


def _pickup_session(payload, window):
    session = _session(payload)
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (
        len(inputs) != 1
        or len(outputs) != 1
        or inputs[0].name != "observation"
        or inputs[0].shape != [1, 2 + grip_history.WIDTH]
        or inputs[0].type != "tensor(float)"
        or outputs[0].type != "tensor(float)"
        or outputs[0].name != window.output
        or outputs[0].shape != [1, window.steps, 29]
    ):
        raise ValueError("Invalid pickup graph contract")
    return session


def _export_pickup_graphs(folder, graph, observations, support, *, wrist=False):
    """Prune the ONNX graph for each early decision without tracing again.

    Fetching one output of a multi-output session can still execute the
    launch head. Export the exact upstream nodes once and keep the original
    multi-output policy for parity checks and older readers.
    """
    import onnx

    full = _session(graph)
    extractor = onnx.utils.Extractor(onnx.load_model_from_string(graph))
    outputs = {}
    # Keep branch files in decision order, independent of graph port order.
    for window in sorted(
        _pickup_windows(support, wrist=wrist), key=lambda w: w.readout
    ):
        name = window.output
        model = extractor.extract_model(["observation"], [name])
        onnx.checker.check_model(model, full_check=True)
        payload = model.SerializeToString()
        branch = _pickup_session(payload, window)
        for obs in observations:
            inputs = {"observation": _pickup_input(obs[2 : 2 + window.width], window)}
            expected = full.run([name], inputs)[0]
            actual = branch.run([name], inputs)[0]
            if not np.array_equal(expected, actual):
                raise ArithmeticError(f"Pruned {name} differs from the full policy")
        (folder / f"{name}.onnx").write_bytes(payload)
        outputs[name] = _sha(payload)
    return dict(policy_sha256=_sha(graph), outputs=outputs)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _range_parent(spec):
    prior = dict(spec)
    prior.pop("range_guard_sha256", None)
    prior["contract"] = steering_contract(
        final=True,
        tracking=True,
        guarded=True,
        adaptive_inputs=True,
        wide_aim=True,
        guarded_plan=True,
        trimmed=True,
    )
    return _sha(json.dumps(prior, sort_keys=True).encode())


def _trim_parent(spec):
    """Bind the late residual to the complete calibrated v6 policy."""
    prior = dict(spec)
    prior.pop("range_guard_sha256", None)
    prior.pop("trim_sha256", None)
    prior["contract"] = steering_contract(
        final=True,
        tracking=True,
        guarded=True,
        adaptive_inputs=True,
        wide_aim=True,
        guarded_plan=True,
    )
    return _sha(json.dumps(prior, sort_keys=True).encode())


def _plan_parent(spec):
    """The plan predictor is fitted to the complete v5 command sequence."""
    prior = dict(spec)
    prior.pop("plan_guard_sha256", None)
    prior.pop("trim_sha256", None)
    prior.pop("range_guard_sha256", None)
    prior["contract"] = steering_contract(
        final=True, tracking=True, guarded=True, adaptive_inputs=True, wide_aim=True
    )
    return _sha(json.dumps(prior, sort_keys=True).encode())


def _bearing_parent(spec):
    """Reconstruct the identity of the exact v4 policy used in bearing APG."""
    prior = dict(spec)
    for key in (
        "bearing_sha256",
        "effort130_sha256",
        "effort130_parity",
        "plan_guard_sha256",
        "trim_sha256",
        "range_guard_sha256",
    ):
        prior.pop(key, None)
    prior["contract"] = steering_contract(
        final=True, tracking=True, guarded=True, adaptive_inputs=True
    )
    return _sha(json.dumps(prior, sort_keys=True).encode())


def _steering_files(directory, spec, manifest):
    final = isinstance(spec, dict) and "final_sha256" in spec
    tracking = isinstance(spec, dict) and "grip_sha256" in spec
    guarded = isinstance(spec, dict) and "effort166_sha256" in spec
    description = spec.get("contract") if isinstance(spec, dict) else None
    adaptive_inputs = isinstance(description, dict) and "input_selection" in description
    wide = isinstance(spec, dict) and (
        "bearing_sha256" in spec or "effort130_sha256" in spec
    )
    guarded_plan = isinstance(spec, dict) and "plan_guard_sha256" in spec
    trimmed = isinstance(spec, dict) and "trim_sha256" in spec
    range_feedback = isinstance(spec, dict) and "range_guard_sha256" in spec
    if (
        not isinstance(spec, dict)
        or "phase" not in manifest
        or (tracking and not final)
        or (guarded and not tracking)
        or (adaptive_inputs and not guarded)
        or (wide and not adaptive_inputs)
        or (guarded_plan and not wide)
        or (trimmed and not guarded_plan)
        or (range_feedback and not trimmed)
        or description
        != steering_contract(
            final=final,
            tracking=tracking,
            guarded=guarded,
            adaptive_inputs=adaptive_inputs,
            wide_aim=wide,
            guarded_plan=guarded_plan,
            trimmed=trimmed,
            range_feedback=range_feedback,
        )
        or spec.get("parent") != parent_identity(manifest)
    ):
        raise ValueError("Incompatible steering calibration or parent policy")
    files = {}
    stages = ("load", "aim")
    if tracking:
        data = (directory / "grip.npz").read_bytes()
        if spec["grip_sha256"] != _sha(data):
            raise ValueError("Incompatible overhead grip calibration")
        files["grip.npz"] = data
        if guarded:
            recovery = manifest.get("recovery")
            if (
                not isinstance(recovery, dict)
                or not recovery.get("sha256")
                or spec.get("recovery_sha256") != recovery["sha256"]
            ):
                raise ValueError("Effort prediction requires its calibrated recovery")
            stages += ("final", "effort166", *GUARDED.stages)
            if wide:
                data = (directory / "bearing.npz").read_bytes()
                if spec.get("bearing_sha256") != _sha(data):
                    raise ValueError("Incompatible bearing calibration")
                Bearing.load(data, _bearing_parent(spec))
                files["bearing.npz"] = data
                stages += ("effort130",)
                if guarded_plan:
                    data = (directory / "plan_guard.npz").read_bytes()
                    if spec["plan_guard_sha256"] != _sha(data):
                        raise ValueError("Incompatible plan guard")
                    PlanGuard.load(data, _plan_parent(spec))
                    files["plan_guard.npz"] = data
                    if trimmed:
                        data = (directory / "trim.npz").read_bytes()
                        if spec["trim_sha256"] != _sha(data):
                            raise ValueError("Incompatible off-axis trim")
                        Trim.load(data, _trim_parent(spec))
                        files["trim.npz"] = data
                        if range_feedback:
                            data = (directory / "range_guard.npz").read_bytes()
                            if spec["range_guard_sha256"] != _sha(data):
                                raise ValueError("Incompatible long-range calibration")
                            RangeGuard.load(data, _range_parent(spec))
                            files["range_guard.npz"] = data
        else:
            stages += ("final", *TRACKING.stages)
    elif final:
        stages += ("noisy_aim", "final")
    for stage in stages:
        filename = stage + ".onnx"
        data = (directory / filename).read_bytes()
        if spec.get(stage + "_sha256") != _sha(data):
            raise ValueError("Incompatible steering graph")
        files[filename] = data
    return files


class Deployment:
    """Load the local policy, optional correction and collision-only court."""

    def __init__(self, directory):
        path = Path(directory)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        physics = (path / "court.xml").read_bytes()
        graph = (path / "policy.onnx").read_bytes()
        if (
            not isinstance(manifest, dict)
            or manifest.get("kind") != "g1-basketball-onnx"
            or manifest.get("court_sha256") != _sha(physics)
            or manifest.get("policy_sha256") != _sha(graph)
        ):
            raise ValueError("Invalid or incomplete basketball bundle")
        self._xml = physics
        model = self.model()
        self.form = shot_form(model)
        if manifest.get("contract") != contract(model):
            raise ValueError("Incompatible basketball inference contract")
        reference(model)
        self.lift_feedback = manifest.get("lift_feedback")
        if "lift_feedback" in manifest and (
            self.form != "adaptive"
            or self.lift_feedback != grip_history.lift_contract()
        ):
            raise ValueError("Incompatible early pickup contract")
        self.support_feedback = manifest.get("support_feedback")
        self.support_window = None
        if "support_feedback" in manifest:
            if self.lift_feedback is None:
                raise ValueError("Incompatible three-finger support contract")
            self.support_window = grip_history.support_from_contract(
                self.support_feedback
            )
        self.wrist_feedback = manifest.get("wrist_feedback")
        if "wrist_feedback" in manifest and (
            self.support_window != grip_history.PREPARED_SUPPORT
            or self.wrist_feedback != grip_history.WRIST.contract()
        ):
            raise ValueError("Incompatible wrist clearance contract")
        self.actor = _Network(
            graph,
            form=self.form,
            lift=self.lift_feedback is not None,
            support=self.support_window,
            wrist=self.wrist_feedback is not None,
        )
        if "pickup_graphs" in manifest:
            self.actor.load_pickup_graphs(path, manifest)
        if "phase" in manifest:
            phase = manifest["phase"]
            if (
                self.form != "overhead"
                or not isinstance(phase, dict)
                or "encoders" not in manifest
                or "correction" not in manifest
                or any(
                    type(phase.get(k)) not in (int, float) or not np.isfinite(phase[k])
                    for k in ("hip_threshold_rad", "waist_threshold_rad")
                )
            ):
                raise ValueError("Invalid overhead phase metadata")
        self.correction = None
        self.bias_estimator = None
        self.calibration = None
        self.encoders = None
        adaptive = (
            isinstance(manifest.get("steering"), dict)
            and "final_sha256" in manifest["steering"]
        )
        graphs = (
            _steering_files(path, manifest["steering"], manifest)
            if "steering" in manifest
            else {}
        )
        split = (
            split_feedback.load(path, graphs, manifest["split_final"])
            if "split_final" in manifest
            else None
        )
        grip = (
            GripCalibration.load(graphs["grip.npz"]) if "grip.npz" in graphs else None
        )
        self._adaptive = adaptive
        if "correction" in manifest:
            extra = (path / "correction.onnx").read_bytes()
            spec = manifest["correction"]
            if (
                not isinstance(spec, dict)
                or spec.get("contract") != correction_contract(self.form)
                or spec.get("sha256") != _sha(extra)
            ):
                raise ValueError("Incompatible basketball correction")
            self.correction = _Network(extra, late=True, form=self.form)
            if "bias_estimator_sha256" in spec:
                estimator = (path / "bias_estimator.json").read_bytes()
                if spec["bias_estimator_sha256"] != _sha(estimator):
                    raise ValueError("Incompatible basketball bias estimator")
                loader = PhaseObserver if "phase" in manifest else BiasEstimator
                self.bias_estimator = loader.load(json.loads(estimator))
            if "camera_sha256" in spec:
                payload = (path / "camera.npz").read_bytes()
                if spec["camera_sha256"] != _sha(payload):
                    raise ValueError("Incompatible camera calibration")
                with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                    self.calibration = Calibration(data["mean"], data["factor"])
        if "encoders" in manifest:
            spec = manifest["encoders"]
            payload = (path / "encoders.npz").read_bytes()
            if (
                not isinstance(spec, dict)
                or not isinstance(spec.get("contract"), dict)
                or spec.get("sha256") != _sha(payload)
            ):
                raise ValueError("Incompatible encoder feedback")
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                record = {**data, "contract": spec["contract"]}
                if self.form == "overhead":
                    joint_correction = self.correction
                    if "joint_graph" in spec:
                        if (
                            "phase" not in manifest
                            or spec["joint_graph"] != "joint_lift.onnx"
                        ):
                            raise ValueError("Invalid delayed joint graph")
                        payload = (path / "joint_lift.onnx").read_bytes()
                        if spec.get("correction_sha256") != _sha(payload):
                            raise ValueError("Incompatible delayed joint correction")
                        joint_correction = _Network(payload, late=True, form=self.form)
                    elif spec.get("correction_sha256") != manifest.get(
                        "correction", {}
                    ).get("sha256"):
                        raise ValueError(
                            "Incompatible overhead correction for joint feedback"
                        )
                    delayed = threshold = None
                    if "phase" in manifest:
                        delayed = ArmCalibration(
                            data["delayed_mean"], data["delayed_factor"]
                        )
                        threshold = float(data["waist_threshold_rad"].item())
                        if (
                            not isinstance(self.bias_estimator, PhaseObserver)
                            or self.bias_estimator.threshold != threshold
                            or phase["waist_threshold_rad"] != threshold
                        ):
                            raise ValueError("Incompatible overhead phase estimators")
                    self.encoders = ArmFilter(
                        ArmCalibration.load(record),
                        joint_correction,
                        delayed=delayed,
                        threshold=threshold,
                        adaptive=adaptive,
                        grip=grip,
                    )
                else:
                    self.encoders = EncoderFeedback.load(record)
        self.recovery = None
        if "recovery" in manifest:
            payload = (path / "recovery.npz").read_bytes()
            if manifest["recovery"].get("sha256") != _sha(payload):
                raise ValueError("Incompatible recovery payload")
            recovery_type = ArmReturn if self.form == "adaptive" else Recovery
            self.recovery = recovery_type.load(
                payload, model, manifest.get("checkpoint_sha256")
            )
            if manifest["recovery"] != {
                "contract": self.recovery.contract,
                "sha256": _sha(payload),
            }:
                raise ValueError("Incompatible recovery contract")
        if "wrist" in manifest:
            adjustment = (path / "wrist.npz").read_bytes()
            if manifest["wrist"] != {"sha256": _sha(adjustment)}:
                raise ValueError("Incompatible wrist adjustment")
            self.recovery = wrist_motion.apply(
                adjustment, manifest, model, self.recovery
            )
        self.steering = None
        if graphs:
            guarded = "effort166.onnx" in graphs
            schedule = GUARDED if guarded else TRACKING
            self.steering = Steering(
                Adjustment(graphs["load.onnx"], "load"),
                Adjustment(graphs["aim.onnx"], "aim"),
                Adjustment(graphs["final.onnx"], "final") if adaptive else None,
                Adjustment(graphs["noisy_aim.onnx"], "noisy_aim")
                if adaptive and grip is None
                else None,
                self.camera_filter(
                    CameraProfile.from_hz(
                        500, latency=0, camera_sigma_mm=1.95, encoder_sigma_mrad=0.78
                    )
                )
                if adaptive
                else None,
                tuple(
                    split
                    if split is not None and name == GUARDED.stages[-1]
                    else Adjustment(graphs[name + ".onnx"], name)
                    for name in schedule.stages
                )
                if grip is not None
                else None,
                Adjustment(graphs["effort166.onnx"], "effort166") if guarded else None,
                self.encoders
                if "input_selection" in manifest["steering"]["contract"]
                else None,
                Adjustment(graphs["effort130.onnx"], "effort130")
                if "effort130.onnx" in graphs
                else None,
                Bearing.load(
                    graphs["bearing.npz"], _bearing_parent(manifest["steering"])
                )
                if "bearing.npz" in graphs
                else None,
                PlanGuard.load(
                    graphs["plan_guard.npz"], _plan_parent(manifest["steering"])
                )
                if "plan_guard.npz" in graphs
                else None,
                Trim.load(graphs["trim.npz"], _trim_parent(manifest["steering"]))
                if "trim.npz" in graphs
                else None,
                RangeGuard.load(
                    graphs["range_guard.npz"], _range_parent(manifest["steering"])
                )
                if "range_guard.npz" in graphs
                else None,
            )
            if self.steering.trim is not None:
                if self.recovery is None or self.recovery.follow is None:
                    raise ValueError("Off-axis trim requires follow-through")
                replace(
                    self.recovery,
                    follow=self.recovery.follow + self.steering.trim.support,
                ).check(model)
        if "spin" in manifest:
            data = (path / "spin.npz").read_bytes()
            if (
                self.steering is None
                or self.steering.reach is None
                or self.recovery is None
                or "wrist" not in manifest
                or not isinstance(manifest["spin"], dict)
                or set(manifest["spin"]) != {"sha256", "contract"}
                or manifest["spin"]["sha256"] != _sha(data)
            ):
                raise ValueError("Incompatible backspin controller")
            spin = spin_motion.Spin.load(data, manifest)
            if manifest["spin"]["contract"] != spin_motion.contract(
                spin.guarded, spin.refined, spin.steady
            ):
                raise ValueError("Incompatible backspin contract")
            spin.check_support(model, self.recovery)
            self.steering = replace(self.steering, backspin=spin)
        if "jitter" in manifest:
            data = (path / "jitter.npz").read_bytes()
            if (
                self.steering is None
                or self.steering.reach is None
                or self.recovery is None
                or "wrist" not in manifest
                or not isinstance(manifest["jitter"], dict)
                or set(manifest["jitter"]) != {"sha256", "contract"}
                or manifest["jitter"]["sha256"] != _sha(data)
            ):
                raise ValueError("Incompatible jitter controller")
            correction = jitter_motion.Jitter.load(data, manifest)
            if manifest["jitter"]["contract"] != jitter_motion.contract(
                correction.near, correction.adaptive
            ):
                raise ValueError("Incompatible jitter contract")
            self.steering = replace(self.steering, jitter=correction)
        self.manifest = manifest

    def feedback_for(self, run):
        """Verify bundle identity and match optional components used in a run."""
        if any(
            self.manifest[key] != run[key] for key in ("court_sha256", "policy_sha256")
        ):
            raise ValueError("Evaluation and deployment do not match")
        if "court" in run or "world_sha256" in run:
            world = self.court_xml(court=run.get("court", "original"))
            if _sha(world.encode()) != run.get("world_sha256"):
                raise ValueError("Basketball court differs from the evaluated world")
        correction = None
        if run["correction_sha256"] is not None:
            if (
                self.manifest.get("correction", {}).get("sha256")
                != run["correction_sha256"]
            ):
                raise ValueError("Evaluation used a different late controller")
            correction = self.correction
        estimator = None
        if run.get("bias_estimator_sha256") is not None:
            spec = self.manifest.get("correction", {})
            if spec.get("bias_estimator_sha256") != run["bias_estimator_sha256"]:
                raise ValueError("Evaluation used a different bias estimator")
            estimator = self.bias_estimator
        if run.get("camera_sha256") is not None:
            if self.camera_sha256 != run["camera_sha256"]:
                raise ValueError("Evaluation used a different camera calibration")
        if run.get("encoders_sha256") is not None:
            if (
                self.manifest.get("encoders", {}).get("sha256")
                != run["encoders_sha256"]
                or correction is not None
                or estimator is not None
                or run.get("camera_sha256") is not None
                or self.manifest["encoders"].get("correction_sha256")
                != run.get("encoder_correction_sha256")
            ):
                raise ValueError("Incompatible encoder-only evaluation")
        if run.get("recovery_sha256") != self.recovery_sha256:
            raise ValueError("Evaluation used a different recovery controller")
        active = correction is not None or run.get("encoders_sha256") is not None
        if run.get("steering_sha256") != (self.steering_sha256 if active else None):
            raise ValueError("Evaluation used a different steering controller")
        return correction, estimator

    @property
    def steering_sha256(self):
        if self.steering is None:
            return None
        spec = self.manifest["steering"]
        for key in ("spin", "jitter", "split_final"):
            if key in self.manifest:
                spec = {**spec, key: self.manifest[key]}
        return _sha(json.dumps(spec, sort_keys=True).encode())

    @property
    def recovery_sha256(self):
        if "wrist" in self.manifest:
            # This artifact binds both the additive motion and its base.
            return self.manifest["wrist"]["sha256"]
        return self.manifest.get("recovery", {}).get("sha256")

    @property
    def camera_sha256(self):
        if isinstance(self.encoders, ArmFilter):
            return self.manifest["encoders"]["sha256"]
        return self.manifest.get("correction", {}).get("camera_sha256")

    def camera_filter(self, profile):
        """Precompute the two fixed-rate projections outside the control loop."""
        if isinstance(self.encoders, ArmFilter):
            return ArmFilter(
                self.encoders.calibration,
                self.correction,
                profile,
                delayed=self.encoders.delayed,
                threshold=self.encoders.threshold,
                adaptive=self._adaptive,
                grip=self.encoders.grip,
            )
        if self.calibration is None:
            raise ValueError("This bundle has no camera calibration")
        return CameraFilter(
            self.calibration, profile, samples=correction_timing(self.form)[0]
        )

    def controller(
        self,
        target,
        *,
        camera=None,
        encoder_only=False,
        allow_packet_loss=False,
        inference_executor=None,
    ):
        """Create one 500 Hz simulation controller with all exported feedback.

        With an overhead camera filter, allow_packet_loss permits a switch to
        the precomputed joint-only readout for this shot. The camera schedule
        remains fixed. No matrices are fitted or solved inside the control loop.

        An adaptive controller may use a caller-owned, warmed thread pool
        with one worker. Pace the simulation at 500 Hz to allow eight ticks
        for each graph. A missed motor deadline raises TimeoutError and
        invalidates that shot. Leave the executor unset for unpaced simulation.
        """
        from .control import ShotController

        if allow_packet_loss and (
            encoder_only or camera is None or not isinstance(self.encoders, ArmFilter)
        ):
            raise ValueError("Packet loss requires a calibrated overhead camera")
        if self.form == "adaptive":
            if camera is not None:
                raise ValueError("The adaptive shot uses joint measurements only")
            return ShotController(
                self.model(),
                target,
                self,
                recovery=self.recovery,
                inference_executor=inference_executor,
            )
        if inference_executor is not None:
            raise ValueError("Queued inference requires the adaptive encoder policy")
        if encoder_only:
            if self.encoders is None or camera is not None:
                raise ValueError(
                    "Encoder-only control requires fitted encoders and no camera"
                )
            return ShotController(
                self.model(),
                target,
                self,
                encoders=self.encoders,
                recovery=self.recovery,
                steering=self.steering,
            )
        return ShotController(
            self.model(),
            target,
            self,
            self.correction,
            self.bias_estimator if camera is None else None,
            camera=camera,
            camera_fallback=self.encoders if allow_packet_loss else None,
            recovery=self.recovery,
            steering=self.steering,
        )

    def court_xml(
        self, *, mass=BALL_MASS, friction=0.9, radius=BALL_RADIUS, court="original"
    ):
        """Return the full stand-alone MJCF of this deployment test."""
        from .court import configure

        root = ET.fromstring(self._xml)
        set_ball(root, mass, friction, radius=radius)
        configure(root, court)
        return ET.tostring(root, encoding="unicode")

    def model(
        self, *, mass=BALL_MASS, friction=0.9, radius=BALL_RADIUS, court="original"
    ):
        return mj.MjModel.from_xml_string(
            self.court_xml(mass=mass, friction=friction, radius=radius, court=court)
        )

    def support_action(self, means):
        if self.support_feedback is None:
            raise ValueError("Deployment has no support feedback")
        return self.actor.support_action(means)

    def wrist_action(self, means):
        if self.wrist_feedback is None:
            raise ValueError("Deployment has no wrist feedback")
        return self.actor.wrist_action(means)

    def early_action(self, means):
        if self.lift_feedback is None:
            raise ValueError("Deployment has no early pickup feedback")
        return self.actor.early_action(means)

    def __call__(self, obs):
        return self.actor(obs)


def _adaptive_probes(actor, model, xml):
    observations = actor.probes(model)
    if actor.ball_response is not None:
        # The nominal lift barely excites the ball-size response. Exercise the
        # blend as well as both full-scale directions using real measurements.
        from .ball_response import UNIT_MM

        for mm in (-UNIT_MM, -0.1, 0.1, UNIT_MM):
            root = ET.fromstring(xml)
            set_ball(root, BALL_MASS, 0.9, radius=BALL_RADIUS + mm * 0.001)
            trial = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            observations.extend(actor.probes(trial))
        if actor.ball_response.material is not None:
            from .relaxed_lift import RubberDynamics

            # Change only the pads to exercise the second branch at nominal
            # radius. No pad metadata is present in the exported observation.
            for sign in (-1, 1):
                trial = mj.MjModel.from_xml_string(
                    xml.decode("utf-8") if isinstance(xml, bytes) else xml
                )
                RubberDynamics(
                    time_scale=1.0 + sign * 0.04,
                    damping_scale=1.0 - sign * 0.03,
                    impedance_scale=1.0 + sign * 0.03,
                    width_scale=1.0 - sign * 0.04,
                ).apply(trial)
                observations.extend(actor.probes(trial))
    if actor.wrist_feedback is not None:
        # Standard central resets leave the plate correction inactive. Use
        # physical reads under a full queue with a low, heavy ball to probe
        # the wrist graph and both later recalibrated heads together.
        from .policy import prefix
        from .scene import ArmDynamics

        offsets = np.array([[-3.0, 0.7, -2.0], [-2.65, 1.0, -2.0]]) * 0.001
        if getattr(actor, "hold_feedback", None) is not None:
            # Exercise high pickups as well as the low plate-avoidance cases.
            high = np.array([[0.8, -0.6, 2.0], [0.0, 0.4, 1.96]]) * 0.001
            offsets = np.vstack((offsets, high))
        for radius, stiffness in ((BALL_RADIUS, 1.03), (BALL_RADIUS + 0.0015, 1.0)):
            root = ET.fromstring(xml)
            set_ball(root, 0.630, 0.9, radius=radius)
            trial = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            ArmDynamics(kp_scale=stiffness).apply(trial)
            _, readings = prefix(
                trial,
                offsets,
                support=actor.support_delta,
                wrist=actor.wrist_delta,
                lift=actor.lift_delta,
                delay=10,
            )
            observations.extend(np.r_[2.6, 0.0, r] for r in readings.numpy())
    return observations


def _portable_launch_sigmoids(model):
    """Keep the double-precision launch head executable on the CPU provider.

    Some ONNX Runtime builds fuse a Sigmoid followed by a multiply into
    QuickGelu even for doubles, for which the fused kernel is unavailable.
    Express only double sigmoids with standard arithmetic. This preserves
    the existing float pickup graphs and works with ordinary session options.
    """
    import onnx
    from onnx import TensorProto, helper

    typed = onnx.shape_inference.infer_shapes(
        model, strict_mode=True, data_prop=True
    ).graph
    doubles = {
        v.name
        for v in typed.value_info
        if v.type.tensor_type.elem_type == TensorProto.DOUBLE
    }
    graph = model.graph
    nodes = []
    one = "hold_launch_one"
    for node in graph.node:
        if node.op_type != "Sigmoid" or node.input[0] not in doubles:
            nodes.append(node)
            continue
        y = node.output[0]
        neg, exp, denom = (f"{y}/{suffix}" for suffix in ("neg", "exp", "denom"))
        nodes.extend(
            (
                helper.make_node("Neg", [node.input[0]], [neg]),
                helper.make_node("Exp", [neg], [exp]),
                helper.make_node("Add", [exp, one], [denom]),
                helper.make_node("Reciprocal", [denom], [y]),
            )
        )
    if len(nodes) != len(graph.node):
        graph.initializer.append(helper.make_tensor(one, TensorProto.DOUBLE, [], [1.0]))
        del graph.node[:]
        graph.node.extend(nodes)


def _convert(module, observations, *, late=False, form="two-hand"):
    from copy import deepcopy

    import onnx
    import torch

    class CalibratedShot(torch.nn.Module):
        def __init__(self, actor):
            super().__init__()
            self.actor = actor
            # The hold controller composes multiple encoder calibrations and
            # two aim regressors. Keep that computation in training precision.
            # Earlier pickup commands are also calibration inputs, so preserve
            # their float32 arithmetic at each decision.
            self.launch = None
            self.delayed = False
            if getattr(actor, "hold_feedback", None) is not None:
                self.launch = deepcopy(module).double()
                self.launch.center.zero_()
                palm = actor.palm_feedback
                if palm is not None and palm.avoidance is not None:
                    # Keep the teacher's support command in float32. The
                    # additional pulse was fitted against that exact output
                    # using the same double-precision forecast as the lift.
                    self.delayed = palm.avoidance.delayed is not None
                    if self.delayed:
                        palm.avoidance.delayed = None
            # G1 joint means are already serialized on a microradian grid.
            # Their integer codes and differences are exact in float32 over
            # the full joint range. Subtract before converting back to radians
            # so a later shift of a few microradians survives alignment.
            self.units = 1.0 / grip_history.RESOLUTION_RAD
            self.register_buffer("origin", (actor.center * self.units).round())
            actor.center.zero_()

        def forward(self, observation):
            values = (observation[:, 2:] * self.units).round()
            angles = (values - self.origin) * grip_history.RESOLUTION_RAD
            if self.launch is None:
                command = self.actor(torch.cat((observation[:, :2], angles), dim=1))
            else:
                precise = (values - self.origin).double() * grip_history.RESOLUTION_RAD
                x = torch.cat((observation[:, :2].double(), precise), dim=1)
                command = self.launch(x).float()
            if self.actor.lift_feedback is None:
                return command
            if self.launch is not None and self.launch.palm_feedback is not None:
                pickup, wrist = self.launch.palm_feedback.pickup_ports(
                    self.launch, self.actor, precise, angles
                )
                support = self.actor.support_delta(
                    angles[:, : self.actor.support_window.width]
                )
                if self.delayed:
                    gate = self.launch.palm_feedback.avoidance
                    delay, gap = gate.pickup_estimate(precise)
                    pulse = gate.delayed.correction(delay, gap)
                    support = (support.double() + pulse).float()
                return command, pickup, support, wrist
            pickup = self.actor.lift_delta(angles[:, : grip_history.EARLY_WIDTH])
            if self.actor.support_feedback is None:
                return command, pickup
            support = self.actor.support_delta(
                angles[:, : self.actor.support_window.width]
            )
            if self.actor.wrist_feedback is None:
                return command, pickup, support
            wrist = self.actor.wrist_delta(angles[:, : grip_history.WRIST.width])
            return command, pickup, support, wrist

    lift = getattr(module, "lift_feedback", None) is not None
    support = getattr(module, "support_window", None)
    wrist = getattr(module, "wrist_feedback", None) is not None
    names = ["joint_correction" if late else "joint_targets"]
    exported = deepcopy(module).float()
    if lift:
        names.extend(w.output for w in _pickup_windows(support, wrist=wrist))
    if getattr(module, "ball_response", None) is not None:
        exported = CalibratedShot(exported)
    example = torch.tensor(observations[0][None], dtype=torch.float32)
    program = torch.onnx.export(
        exported,
        (example,),
        opset_version=OPSET,
        input_names=["observation"],
        output_names=names,
        dynamo=True,
        verbose=False,
        external_data=False,
        optimize=False,  # ONNX Runtime optimizes the static graph when loading.
    )
    model = program.model_proto
    if getattr(module, "hold_feedback", None) is not None:
        _portable_launch_sigmoids(model)
    # Remove export traces containing machine-specific source paths.
    model.graph.ClearField("metadata_props")
    for node in model.graph.node:
        node.ClearField("metadata_props")
    onnx.checker.check_model(model, full_check=True)
    graph = model.SerializeToString()
    run = _Network(graph, late=late, form=form, lift=lift, support=support, wrist=wrist)
    worst = max(
        float(np.max(np.abs(run(obs) - module.act(obs)))) for obs in observations
    )
    stats = {}
    if lift:
        early = [obs[2 : 2 + grip_history.EARLY_WIDTH] for obs in observations]
        diff = max(
            float(np.max(np.abs(run.early_action(x) - module.early_action(x))))
            for x in early
        )
        stats.update(
            lift_feedback=grip_history.lift_contract(), max_lift_delta_rad=diff
        )
        worst = max(worst, diff)
    if support:
        early = [obs[2 : 2 + support.width] for obs in observations]
        diff = max(
            float(np.max(np.abs(run.support_action(x) - module.support_action(x))))
            for x in early
        )
        stats.update(support_feedback=support.contract(), max_support_delta_rad=diff)
        worst = max(worst, diff)
    if wrist:
        early = [obs[2 : 2 + grip_history.WRIST.width] for obs in observations]
        diff = max(
            float(np.max(np.abs(run.wrist_action(x) - module.wrist_action(x))))
            for x in early
        )
        stats.update(
            wrist_feedback=grip_history.WRIST.contract(),
            max_wrist_delta_rad=diff,
            active_wrist_probes=sum(int(np.any(module.wrist_action(x))) for x in early),
        )
        worst = max(worst, diff)
    if not np.isfinite(worst) or worst > 2e-5:
        raise ArithmeticError(f"Failed ONNX parity, maximum difference {worst:g} rad")
    return graph, {"parity_probes": len(observations), "max_delta_rad": worst, **stats}


def _load_recovery(path, model, checkpoint_sha256):
    path = Path(path)
    if path.is_dir():
        path = path / "recovery.npz"
    payload = path.read_bytes()
    info = path.with_name("run.json")
    if info.is_file():
        run = json.loads(info.read_text(encoding="utf-8"))
        if (
            run.get("kind") != "basketball-recovery-apg"
            or run.get("status") != "complete"
            or run.get("recovery_sha256") != _sha(payload)
        ):
            raise ValueError("Incomplete or modified recovery training output")
    recovery_type = ArmReturn if shot_form(model) == "adaptive" else Recovery
    recovery = recovery_type.load(payload, model, checkpoint_sha256)
    return payload, recovery.contract


def _trained_adjustment(source, name):
    path = Path(source)
    if path.is_dir():
        path = path / f"{name}.npz"
    data = path.read_bytes()
    source_run = path.with_name("run.json")
    if source_run.is_file():
        record = json.loads(source_run.read_bytes())
        if record.get("status") != "complete" or record.get(f"{name}_sha256") != _sha(
            data
        ):
            raise ValueError(f"Incomplete or modified {name} adjustment")
    return data


def export(
    checkpoint,
    output,
    source=None,
    *,
    delayed_checkpoint=None,
    recovery=None,
    steering=None,
    adaptive_inputs=False,
    split_final=False,
    wrist=None,
    spin=None,
    jitter=None,
):
    """Publish the manifest only after ONNX and the trained actor agree."""
    from importlib.metadata import version

    import torch

    from .policy import checkpoint_form, read_checkpoint
    from .replay import replay

    if adaptive_inputs and steering is None:
        raise ValueError("Adaptive inputs require an effort-aware steering model")
    if split_final and steering is None:
        raise ValueError("Split feedback requires the guarded final trim")
    if wrist is not None and recovery is None:
        raise ValueError("Wrist adjustment requires the original recovery")
    if spin is not None and (wrist is None or steering is None):
        raise ValueError("Backspin requires steering and the matching two-arm hold")
    if jitter is not None and (wrist is None or steering is None):
        raise ValueError(
            "Jitter compensation requires steering and the matching two-arm hold"
        )
    torch.set_num_threads(1)
    xml = ET.tostring(
        scene_xml(source, form=checkpoint_form(checkpoint)), encoding="utf-8"
    )
    model = mj.MjModel.from_xml_string(xml.decode("utf-8"))
    actor, record = read_checkpoint(model, checkpoint)
    actor.eval()
    if recovery is not None:
        recovery_data, recovery_spec = _load_recovery(
            recovery, model, actor.source_sha256
        )
    if record is not None and "joint_residual" in record:
        raise ValueError("Use the refined arm checkpoint as --delayed-checkpoint")
    delayed = None
    if delayed_checkpoint is not None:
        from .lift import phase_thresholds

        other, delayed = read_checkpoint(model, delayed_checkpoint)
        if actor.form != "overhead" or any(
            not isinstance(r, dict) or "encoders" not in r or "bias_estimator" not in r
            for r in (record, delayed)
        ):
            raise ValueError(
                "Phase selection requires two overhead calibrations with arm feedback"
            )
        original = dict(actor.named_parameters())
        alternate = dict(other.named_parameters())
        if original.keys() != alternate.keys() or not all(
            torch.equal(value, alternate[name]) for name, value in original.items()
        ):
            raise ValueError(
                "Phase calibrations must use identical joint policy weights"
            )
        waist, hip = phase_thresholds(model)
    wide = actor.extension is not None
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    with managed_run(
        root, run_identity("basketball", "export", "g1-basketball")
    ) as run:
        run.update(
            checkpoint_source=str(checkpoint),
            checkpoint_sha256=actor.source_sha256,
            versions={
                p: version(p) for p in ("torch", "onnx", "onnxruntime", "mujoco")
            },
        )
        if actor.form == "adaptive":
            run["command_bounds"] = actor.command_margin(model)
            if (
                actor.lift_feedback is not None
                and run["command_bounds"]["min_margin_rad"] <= 0.0
            ):
                raise ValueError("Uncertified adaptive command range")
        probes = (
            _adaptive_probes(actor, model, xml)
            if actor.form == "adaptive"
            else [
                np.r_[x, y, actor.center[0].numpy() + [shift, 0.05 * shift]]
                for x in (2.0, 2.6, 3.2)
                for y in (-0.07, 0.0, 0.07)
                for shift in (-0.008, -0.0045, 0.0, 0.0045, 0.008)
            ]
        )
        graph, stats = _convert(actor, probes, form=actor.form)
        manifest = {
            "kind": "g1-basketball-onnx",
            "checkpoint_sha256": actor.source_sha256,
            "contract": contract(model),
            "policy_sha256": _sha(graph),
            "court_sha256": _sha(xml),
            "onnx_opset": OPSET,
            **stats,
            "simulation_only": True,
            "wide_grip": wide,
            "effort_refined": actor.reserve is not None,
            "model_source": "mjlab 1.3.0 unitree_g1 with modified contacts, PD motors and court",
        }
        if record is not None:
            if actor.form == "overhead":
                from .lift import LiftCorrection

                module = LiftCorrection.load(record).eval()
                if delayed is not None:
                    from .lift import PhaseCorrection

                    module = PhaseCorrection(
                        module, LiftCorrection.load(delayed), hip
                    ).eval()
                    manifest["phase"] = {
                        "delayed_checkpoint_sha256": other.source_sha256,
                        "waist_threshold_rad": waist,
                        "hip_threshold_rad": hip,
                    }
                    run.update(
                        delayed_checkpoint_source=str(delayed_checkpoint),
                        delayed_checkpoint_sha256=other.source_sha256,
                    )
            else:
                from .correction import Correction

                module = Correction.load(actor.center, record).eval()
                if module.wide_grip != wide:
                    raise ValueError(
                        "Correction was calibrated for a different grip range"
                    )
            offsets = (-0.0025, 0.0, 0.0025)
            if wide:
                offsets = (-0.005, *offsets, 0.005)
            inputs = [
                replay(
                    model, spot, actor.act, offset=(offset, 0.0, 0.0)
                ).late_observation
                for spot in SPOTS[::2]
                for offset in offsets
            ]
            if delayed is not None:
                inputs.extend(
                    replay(model, spot, actor.act, delay=delay).late_observation
                    for delay in (3, 7, 10)
                    for spot in SPOTS[::4]
                )
            extra, verification = _convert(module, inputs, late=True, form=actor.form)
            manifest["correction"] = {
                "sha256": _sha(extra),
                "contract": correction_contract(actor.form),
                **verification,
            }
            (root / "correction.onnx").write_bytes(extra)
            if "bias_estimator" in record:
                estimator = BiasEstimator.load(record["bias_estimator"])
                if delayed is not None:
                    estimator = PhaseObserver(
                        estimator, BiasEstimator.load(delayed["bias_estimator"]), waist
                    )
                estimator_path = root / "bias_estimator.json"
                write_json(estimator_path, estimator.record())
                manifest["correction"]["bias_estimator_sha256"] = _sha(
                    estimator_path.read_bytes()
                )
            if "camera" in record:
                values = record["camera"]
                calibration = Calibration(
                    np.asarray(values["mean"]), np.asarray(values["factor"])
                )
                path = root / "camera.npz"
                np.savez_compressed(
                    path, mean=calibration.mean, factor=calibration.factor
                )
                manifest["correction"]["camera_sha256"] = _sha(path.read_bytes())
            if "encoders" in record:
                if actor.form == "overhead":
                    feedback = ArmCalibration.load(record["encoders"])
                    spec = {
                        "contract": feedback.contract(),
                        "correction_sha256": _sha(extra),
                    }
                    if delayed is not None and "joint_residual" in delayed:
                        from .lift import DelayedJointLift, PhaseCorrection

                        joint_lift = PhaseCorrection(
                            LiftCorrection.load(record), DelayedJointLift(delayed), hip
                        ).eval()
                        joint_graph, checks = _convert(
                            joint_lift, inputs, late=True, form=actor.form
                        )
                        (root / "joint_lift.onnx").write_bytes(joint_graph)
                        spec.update(
                            joint_graph="joint_lift.onnx",
                            correction_sha256=_sha(joint_graph),
                            **checks,
                        )
                else:
                    feedback = EncoderFeedback.load(record["encoders"])
                    if not np.allclose(
                        feedback.center, actor.center[0].numpy(), rtol=0, atol=1e-8
                    ):
                        raise ValueError("Mismatched encoder reference position")
                    spec = {"contract": feedback.contract}
                path = root / "encoders.npz"
                arrays = feedback.arrays()
                if delayed is not None:
                    slow = ArmCalibration.load(delayed["encoders"])
                    arrays.update(
                        delayed_mean=slow.mean,
                        delayed_factor=slow.factor,
                        waist_threshold_rad=np.array(waist),
                    )
                np.savez_compressed(path, **arrays)
                manifest["encoders"] = {**spec, "sha256": _sha(path.read_bytes())}
        if recovery is not None:
            manifest["recovery"] = {
                "contract": recovery_spec,
                "sha256": _sha(recovery_data),
            }
            (root / "recovery.npz").write_bytes(recovery_data)
            run.update(
                recovery_source=str(recovery), recovery_sha256=_sha(recovery_data)
            )
        if steering is not None:
            directory = Path(steering)
            spec = json.loads((directory / "steering.json").read_text(encoding="utf-8"))
            files = _steering_files(directory, spec, manifest)
            if adaptive_inputs and "bearing.npz" not in files:
                if "effort166.onnx" not in files:
                    raise ValueError(
                        "Adaptive inputs require an effort-aware steering model"
                    )
                spec["contract"] = steering_contract(
                    final=True, tracking=True, guarded=True, adaptive_inputs=True
                )
                run.update(adaptive_inputs=True)
            for name, data in files.items():
                if name == "grip.npz":
                    GripCalibration.load(data)
                elif name.endswith(".onnx"):
                    Adjustment(data, Path(name).stem)
                (root / name).write_bytes(data)
            manifest["steering"] = spec
            if split_final:
                manifest["split_final"] = split_feedback.publish(root, files)
                run.update(split_final=True)
            run.update(steering_source=str(steering))
        if wrist is not None:
            data = _trained_adjustment(wrist, "wrist")
            base = Recovery.load(recovery_data, model, actor.source_sha256)
            with_wrist = wrist_motion.apply(data, manifest, model, base)
            (root / "wrist.npz").write_bytes(data)
            manifest["wrist"] = {"sha256": _sha(data)}
            run.update(wrist_sha256=_sha(data))
        if spin is not None:
            if "range_guard" not in manifest["steering"]["contract"]:
                raise ValueError("Backspin requires guarded range feedback")
            data = _trained_adjustment(spin, "spin")
            trained = spin_motion.Spin.load(data, manifest)
            trained.check_support(model, with_wrist)
            (root / "spin.npz").write_bytes(data)
            manifest["spin"] = {
                "sha256": _sha(data),
                "contract": spin_motion.contract(
                    trained.guarded, trained.refined, trained.steady
                ),
            }
            run.update(spin_sha256=_sha(data))
        if jitter is not None:
            if "range_guard" not in manifest["steering"]["contract"]:
                raise ValueError("Jitter compensation requires guarded range feedback")
            data = _trained_adjustment(jitter, "jitter")
            fitted = jitter_motion.Jitter.load(data, manifest)
            (root / "jitter.npz").write_bytes(data)
            manifest["jitter"] = {
                "sha256": _sha(data),
                "contract": jitter_motion.contract(fitted.near, fitted.adaptive),
            }
            run.update(jitter_sha256=_sha(data))
        if "lift_feedback" in manifest:
            manifest["pickup_graphs"] = _export_pickup_graphs(
                root,
                graph,
                probes,
                actor.support_window,
                wrist=actor.wrist_feedback is not None,
            )
        (root / "policy.onnx").write_bytes(graph)
        (root / "court.xml").write_bytes(xml)
        write_json(root / "manifest.json", manifest)
        run.update(manifest="manifest.json", max_delta_rad=stats["max_delta_rad"])
    return manifest
