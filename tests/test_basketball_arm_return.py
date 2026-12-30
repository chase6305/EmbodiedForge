"""Adaptive G1 arm return, causal motor timing and frozen replay identity."""

import json
import os
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")

from embodiedforge.basketball.arm_return import (
    LENGTH,
    LIMIT,
    REST,
    START,
    ArmReturn,
    range_gain,
    return_contract,
)
from embodiedforge.basketball.motion import STEPS, reference


@pytest.fixture(scope="module")
def model():
    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires local G1 assets")
    from embodiedforge.basketball.scene import build_scene

    return build_scene(form="adaptive")


@pytest.fixture
def motion(model):
    v = reference(model)[1][START:].copy()
    slope = np.zeros_like(v)
    v[31:101, 17] += 0.003
    slope[52:109, 4] = 0.002
    return ArmReturn(v, slope)


@pytest.fixture
def bench(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("trimesh")
    for folder in ("benchmarks", "examples"):
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / folder))


def test_range_gain_is_finite_clamped_and_centered():
    with np.errstate(over="raise"):
        values = range_gain(np.array([-1.79e308, 2.0, 2.6, 3.2, 1.79e308]))
    np.testing.assert_allclose(values, [-LIMIT, -1, 0, 1, LIMIT], atol=1e-15, rtol=0)
    assert START == 386 and LENGTH == 564 and STEPS == 950
    assert return_contract()["input"] == "target_forward_m"


def test_return_only_changes_future_commands(model, motion):
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.motion import CUP_END

    base = reference(model)[1]
    src = base.copy()
    motion.apply(model, src, np.array([3.2, 0.1]))
    np.testing.assert_array_equal(src[: START + 1], base[: START + 1])
    assert src[START + 53, 4] == pytest.approx(base[START + 53, 4] + 0.002)
    np.testing.assert_array_equal(src[-REST:], base[-REST:])
    for distance in [1.5, 2.6, 3.2]:
        commands = base.copy()
        target = np.array([distance, 0.2])
        motion.apply(model, commands, target)

        def release(observation, target=target):
            np.testing.assert_array_equal(observation[:2], target)
            return base[grip.START : CUP_END]

        actor = ShotController(model, target, release, recovery=motion)
        assert actor.recovery_enabled and actor.encoder_only
        stream = np.stack(
            [
                actor.step(
                    k, joints=base[k] if grip.FIRST <= k <= grip.READOUT else None
                )
                for k in range(STEPS)
            ]
        )
        assert actor.finished
        np.testing.assert_array_equal(stream, commands)
    before = src.copy()
    with pytest.raises(ValueError, match="target"):
        motion.apply(model, src, [np.nan, 0])
    with pytest.raises(ValueError, match="schedule"):
        motion.apply(model, src[:-1], [2.5, 0])
    np.testing.assert_array_equal(src, before)


@pytest.mark.parametrize(
    "field,row,col,value",
    [
        ("slope", 0, 0, 1e-8),
        ("slope", -REST, 0, 0.002),
        ("slope", 76, 15, 0.002),
        ("slope", 9, 2, 0.021),
        ("targets", 0, 0, 0.005),
        ("targets", -2, 0, 0.005),
        ("targets", 19, 1, 0.04),
        ("targets", 28, 3, np.nan),
    ],
)
def test_return_rejects_bad_transitions_and_nonfinite(
    model, motion, field, row, col, value
):
    getattr(motion, field)[row, col] += value
    with pytest.raises(ValueError):
        motion.check(model)


def test_return_checks_both_range_endpoints(model, motion):
    motion.targets[16, 0] += 0.03
    motion.slope[16, 0] = -0.01
    with pytest.raises(ValueError, match="limits"):
        motion.check(model)
    with pytest.raises(ValueError, match="data"):
        ArmReturn(motion.targets.astype("f4"), motion.slope).check(model)
    with pytest.raises(ValueError, match="data"):
        ArmReturn(motion.targets, motion.slope[:-1]).check(model)


def test_return_payload_and_training_fingerprint(model, motion, tmp_path):
    from embodiedforge.basketball.deploy import _load_recovery
    from embodiedforge.runtime.hashing import file_sha256

    cp = "b" * 64
    data = motion.payload(cp)
    policy = ArmReturn.load(data, model, cp)
    assert policy.contract == return_contract()
    assert not policy.targets.flags.writeable and not policy.slope.flags.writeable
    np.testing.assert_array_equal(policy.slope, motion.slope)
    with pytest.raises(ValueError, match="checkpoint"):
        ArmReturn.load(data, model, "a" * 64)
    path = tmp_path / "recovery.npz"
    path.write_bytes(data)
    report = tmp_path / "run.json"
    good = dict(
        kind="basketball-recovery-apg",
        status="complete",
        recovery_sha256=file_sha256(path),
    )
    report.write_text(json.dumps(good))
    assert _load_recovery(tmp_path, model, cp) == (data, return_contract())
    report.write_text(json.dumps(good | dict(status="pending")))
    with pytest.raises(ValueError, match="modified recovery"):
        _load_recovery(path, model, cp)


def test_return_export_and_delayed_stream_match_replay(bench, model, motion, tmp_path):
    for tool in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(tool)
    from g1_cupped import throw

    from embodiedforge.basketball.deploy import Deployment, export
    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.policy import checkpoint, make_policy
    from embodiedforge.basketball.replay import replay
    from embodiedforge.runtime.artifacts import write_json
    from embodiedforge.runtime.hashing import file_sha256

    path = tmp_path / "checkpoint.json"
    write_json(path, checkpoint(make_policy(model), model))
    recovery = tmp_path / "recovery.npz"
    recovery.write_bytes(motion.payload(file_sha256(path)))
    dest = tmp_path / "deploy"
    export(path, dest, recovery=recovery)
    actor = Deployment(dest)
    assert actor.recovery_sha256 == file_sha256(recovery)
    shot = SPOTS[4]
    ref = replay(model, shot, actor, delay=10, recovery=actor.recovery)
    baseline = replay(model, shot, actor, delay=10)
    np.testing.assert_array_equal(
        ref.states[: START + 11], baseline.states[: START + 11]
    )
    assert not np.array_equal(ref.commands, baseline.commands)
    result = throw(actor, model, shot, delay=10, settle=True)
    assert np.isfinite(result["settling"]["rest_speed_m_s"])
    assert result["made"] == ref.metrics["made"]
    (dest / "recovery.npz").write_bytes(motion.payload("c" * 64))
    with pytest.raises(ValueError, match="payload"):
        Deployment(dest)


def test_stratified_arm_return_sample_keeps_all_slots_and_is_repeatable(bench):
    import evaluate_g1_arm_return as evaluation

    from embodiedforge.basketball.scene import DT

    groups = evaluation.select("validation", ["crossed", "repeat"])
    config = dict(
        kind="g1-continuous-hold-evaluation",
        limit=None,
        substeps=1,
        dt=DT,
        split="validation",
        groups=groups,
    )
    take = evaluation.sample(config, 16, 103)
    assert take == evaluation.sample(config, 16, 103)
    assert take != evaluation.sample(config, 16, 200)
    for name, series in take.items():
        assert series == sorted(set(series))
        assert set(series) <= set(groups[name])
        assert len(series) * 16 == len(groups[name])
    with pytest.raises(ValueError, match="divisible"):
        evaluation.sample(config, 3, 101)
    with pytest.raises(ValueError, match="complete"):
        evaluation.sample(dict(config, substeps=2), 16, 101)
    with pytest.raises(ValueError, match="complete"):
        evaluation.sample(
            dict(config, groups={"crossed": groups["crossed"][:-1]}), 16, 101
        )


def test_arm_return_evaluation_respects_each_delay(bench, monkeypatch):
    from types import SimpleNamespace

    import evaluate_g1_arm_return as evaluation
    from g1_arm_return_samples import summary

    n = evaluation.SHOTS
    delay = np.arange(n) % 11
    targets = np.zeros((n, 2))
    targets[:, 0] = np.linspace(2.0, 3.2, n)
    base = np.zeros((STEPS, 29))
    recovery = SimpleNamespace(
        targets=base[START:] + 1, slope=np.full_like(base[START:], 0.2)
    )
    observed = []

    def hold(model, states, u):
        observed.append(u[:, 11, 0])
        poses = np.zeros((n, 261, 84))
        poses[np.arange(n), 10 - delay, 43] = 0.005
        poses[np.arange(n), 260 - delay, 46] = 0.012
        poses[0, 9, 43] = 0.013
        stats = dict(
            foot_n=np.ones(n),
            demand=np.zeros(n),
            speed_fraction=np.zeros(n),
            arm_error_rad=np.zeros(n),
            rest_speed_m_s=poses[:, :, 43].max(1),
            rest_rate_rad_s=poses[:, :, 46].max(1),
        )
        return poses, stats

    monkeypatch.setattr(evaluation, "hold", hold)
    result = evaluation.paired(
        None, None, base, SimpleNamespace(targets=targets, delay=delay), recovery
    )
    for row in result.values():
        assert summary(row)["passed"] == n - 1
        assert row["rest_speed_m_s"][0] == 0.013
        np.testing.assert_array_equal(row["exact_rest_speed_m_s"], 0.005)
        np.testing.assert_array_equal(row["exact_rest_rate_rad_s"], 0.012)
    np.testing.assert_array_equal(observed[0], 0.0)
    np.testing.assert_allclose(observed[1], np.linspace(0.8, 1.2, n))


def test_contact_pairing_requires_identical_resets_not_identical_states(bench):
    import compare_g1_hold as check
    from g1_substep_trials import LAUNCH_FORMAT

    old = np.zeros((2, 3), dtype=[("launch", LAUNCH_FORMAT)])
    new = old.copy()
    new["launch"]["state"][1, 2, 12] = 0.003
    new["launch"]["angles"][1, 2, 11] = 0.001
    check.match(old, new)
    for field in check.PHYSICAL:
        trial = new.copy()
        trial["launch"][field][0, 1] += 1.0
        with pytest.raises(ValueError, match="physical"):
            check.match(old, trial)
    a = np.array([True, False, True, False, True])
    b = np.array([False, True, True, False, False])
    assert check.crossed(a, b) == dict(
        shots=5, passed_both=1, fixed=2, regressed=1, failed_both=1
    )


def test_viewer_distinguishes_throw_and_return_in_both_locations(bench):
    from review_g1_hold import page

    payload = {"recovery": "recovery-id", "text": "</script>"}
    for offline, root in ((False, "../"), (True, "throw/")):
        html = page(payload, standalone=offline)
        assert "__TRAINING_ROOT__" not in html and "__HOLD_SESSION__" not in html
        assert root + "entry/validation/run.json" in html
        assert root + "pair/learning/report.json" in html
        assert '"text":"</script>"' not in html
    assert "../pair/" not in page({}, standalone=True)


class ControlledExecutor:
    def __init__(self):
        self.tasks = []

    def submit(self, action, observation):
        from concurrent.futures import Future

        pending = Future()
        self.tasks.append((pending, action, observation))
        return pending


def test_queued_graphs_have_closed_inputs_and_atomic_handoff(model, motion):
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.motion import CUP_END

    base = reference(model)[1]

    class Policy:
        support_window = grip.PREPARED_SUPPORT
        support_feedback = wrist_feedback = lift_feedback = True

        def delta(self, window, means):
            values = np.zeros((window.steps, 29))
            values[:, 15] = 0.0001
            values[window.preset :, 15] += np.mean(means) * 0.0001
            return values

        def support_action(self, x):
            return self.delta(self.support_window, x)

        def wrist_action(self, x):
            return self.delta(grip.WRIST, x)

        def early_action(self, x):
            return self.delta(grip.LIFT, x)

        def __call__(self, x):
            return base[grip.START : CUP_END].copy() + np.mean(x) * 0.0001

    worker = ControlledExecutor()
    actor = Policy()
    sync = ShotController(model, [2.8, 0.0], actor, recovery=motion)
    paced = ShotController(
        model, [2.8, 0.0], actor, recovery=motion, inference_executor=worker
    )
    current = observed = None
    windows = {36: 44, 52: 60, 132: 140, 212: 220}
    for tick in range(STEPS):
        if tick in windows.values():
            task, action, reading = current
            np.testing.assert_array_equal(reading, observed)
            task.set_result(action(reading))
            current = None
        prior = paced._commands.copy() if tick in windows else None
        value = base[tick].copy()
        expected = sync.step(tick, joints=value)
        actual = paced.step(tick, joints=value)
        np.testing.assert_array_equal(expected, actual)
        if tick in windows:
            np.testing.assert_array_equal(prior, paced._commands)
            current = worker.tasks[-1]
            observed = current[2].copy()
            assert np.isfinite(observed).all()
        value[:] = np.nan
    assert len(worker.tasks) == 4 and paced.finished
    np.testing.assert_array_equal(sync._commands, paced._commands)


@pytest.mark.parametrize("failure", ["late", "worker", "invalid"])
def test_queued_launch_never_issues_stale_or_invalid_commands(model, failure):
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.motion import CUP_END

    worker = ControlledExecutor()
    control = ShotController(
        model, [2.8, 0.0], lambda reading: None, inference_executor=worker
    )
    base = reference(model)[1]
    for tick in range(grip.START):
        control.step(tick, joints=base[tick])
    task, _, _ = worker.tasks[0]
    assert task.set_running_or_notify_cancel()
    if failure == "invalid":
        task.set_result(np.array([np.nan]))
        error = ValueError
    elif failure == "worker":
        task.set_exception(ArithmeticError("graph failed"))
        error = ArithmeticError
    else:
        error = TimeoutError
    with pytest.raises(error):
        control.step(grip.START)
    if failure == "late":
        task.set_result(base[grip.START : CUP_END])
    with pytest.raises(error):
        control.step(grip.START)
    np.testing.assert_array_equal(control._commands, base)
