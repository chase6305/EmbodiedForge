"""Reproducible basketball training history and drive-conditioned simulations."""

import json
import os
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from embodiedforge.basketball.snapshots import checkpoints
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def test_training_snapshot_chain(tmp_path):
    root = tmp_path
    with pytest.raises(ValueError, match="completed"):
        write_json(root / "run.json", {"kind": "basketball-apg", "status": "running"})
        checkpoints(root)
    snapshots = root / "snapshots"
    snapshots.mkdir()
    log = root / "metrics.jsonl"
    log.write_text('{"stage": "adaptive-aim", "updates": 1}\n', encoding="utf-8")
    run = {
        "kind": "basketball-apg",
        "status": "complete",
        "snapshots": [],
        "metrics_sha256": file_sha256(log),
    }
    for i, stage in enumerate(("initial", "adaptive-aim")):
        name = f"snapshots/{i:04}.json"
        write_json(root / name, {"weight": i})
        run["snapshots"].append(
            {
                "stage": stage,
                "updates": i,
                "file": name,
                "sha256": file_sha256(root / name),
            }
        )
    final = root / "checkpoint.json"
    write_json(final, {"weight": 1})
    run["checkpoint_sha256"] = file_sha256(final)
    write_json(root / "run.json", run)
    assert [c.updates for c in checkpoints(root)] == [0, 1]
    run["snapshots"][1]["updates"] = 2
    write_json(root / "run.json", run)
    with pytest.raises(ValueError, match="order"):
        checkpoints(root)
    run["snapshots"][1]["updates"] = 1
    write_json(root / "run.json", run)
    write_json(final, {"weight": 0})
    with pytest.raises(ValueError, match="Final"):
        checkpoints(root)
    write_json(snapshots / "0000.json", {"weight": 2})
    with pytest.raises(ValueError, match="digest"):
        checkpoints(root)
    log.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="log digest"):
        checkpoints(root)


@pytest.fixture
def model():
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires a local G1 asset")
    from embodiedforge.basketball.scene import build_scene

    return build_scene(form="adaptive")


def test_joint_target_enclosure_includes_extrema_and_stance(model):
    import torch

    from embodiedforge.basketball.policy import make_policy

    actor = make_policy(model)
    actor.enable_stance_feedback()
    rng = torch.Generator().manual_seed(2401)
    with torch.no_grad():
        actor.direction.normal_(generator=rng)
        actor.stance.normal_(generator=rng)
        actor.stance_rate.normal_(generator=rng)
        actor.stance_sensor[1, 0] = 400
        low, high = actor.command_bounds()
        targets = torch.cartesian_prod(
            torch.linspace(1.5, 3.7, 107, dtype=torch.float64),
            torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64),
        )
        angles = actor.center.expand(len(targets), -1).clone()
        angles[::2, 0] += 0.1
        angles[1::2, 0] -= 0.1
        trial = actor(torch.cat([targets, angles], 1))
    assert (trial >= low - 1e-11).all()
    assert (trial <= high + 1e-11).all()
    assert (high - low).max() > 0.1
    assert actor.command_margin(model)["min_margin_rad"] < 0


def test_stance_feedback_is_bounded_and_only_changes_legs(model, tmp_path):
    import torch

    from embodiedforge.basketball import grip_history
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy
    from embodiedforge.basketball.recovery import PITCH

    actor = make_policy(model)
    actor.enable_stance_feedback()
    with torch.no_grad():
        actor.stance_sensor[-1] = 100
        actor.stance_rate.fill_(0.9)
    targets = actor.base.new_tensor([[3.2, 0], [3.2, 0], [2.1, 0]])
    inputs = torch.cat([targets, actor.center.expand(3, -1)], 1)
    inputs[:, -1] += inputs.new_tensor([-0.3, 0.3, 0.3])
    factors = actor.stance_factors(inputs)
    assert factors.tolist() == [[1, -1], [1, 1], [0, 0]]
    actions = actor(inputs)
    delta = (actions[0] - actions[1]).abs()
    assert delta[: grip_history.STANCE - grip_history.START].max() == 0
    assert torch.nonzero(delta.amax(0)).flatten().tolist() == list(PITCH)
    torch.testing.assert_close(actions[2], actor.base)
    record = checkpoint(actor, model)
    file = tmp_path / "response.json"
    write_json(file, record)
    restored = read_policy(model, file)
    torch.testing.assert_close(restored(inputs), actions, atol=0, rtol=0)
    del record["stance_sensor"]
    write_json(file, record)
    with pytest.raises(ValueError, match="Unexpected"):
        read_policy(model, file)


def test_stance_sensor_and_best_checkpoint(model, tmp_path, monkeypatch):
    import torch

    from embodiedforge.basketball import adaptive_stance, drive_fit
    from embodiedforge.basketball.training import Schedule, train

    monkeypatch.setattr(drive_fit, "SENSOR_PROFILES", 8)
    monkeypatch.setattr(drive_fit, "SENSOR_SHOTS", 2)
    monkeypatch.setattr(
        adaptive_stance, "RESPONSE_PROFILES", adaptive_stance.PROFILES[:2]
    )
    monkeypatch.setattr(adaptive_stance, "RESPONSE_SHOTS", 2)
    root = tmp_path / "stance"
    policy = train(
        root,
        form="adaptive",
        schedule=Schedule(0, 0, 0, stance=3),
        snapshots=True,
        vary_drives=True,
    )
    assert torch.isfinite(policy.stance_sensor).all()
    assert torch.count_nonzero(policy.stance_sensor) > 0
    assert checkpoints(root)[-1].stage == "drive-stance"
    rows = [
        json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 3
    best = rows[0]["initial_loss"]
    for row in rows:
        assert np.isfinite(row["sensor_training_rmse"])
        assert row["batch"] == 4
        best = min(best, row["trial_loss"])
        assert row["loss"] == best
    assert policy.stance.grad is None and policy.stance_rate.grad is None

    monkeypatch.setattr(adaptive_stance, "NEAR_BINS", 2)
    near = tmp_path / "near"
    short = train(
        near, initial=root, schedule=Schedule(0, 0, 0, near_stance=2), snapshots=True
    )
    assert checkpoints(near)[-1].stage == "drive-near-stance"
    assert short.stance_near.shape == (2, *short.stance.shape)
    for key, weight in policy.named_parameters():
        assert torch.equal(short.get_parameter(key), weight)
    runs = json.loads((near / "run.json").read_bytes())
    assert runs["near_stance"]["stratified_range_m"] == [2, 3]
    assert runs["progress"]["batch"] == 4
    with pytest.raises(ValueError, match="fitted"):
        train(
            tmp_path / "bad", form="adaptive", schedule=Schedule(0, 0, 0, near_stance=1)
        )


def test_refine_post_release_without_retraining_aim_input(model, tmp_path, monkeypatch):
    import torch

    from embodiedforge.basketball import adaptive_stance as stance
    from embodiedforge.basketball import drive_fit, grip_history
    from embodiedforge.basketball.adaptive import DRIVE_MODES
    from embodiedforge.basketball.policy import checkpoint, make_policy
    from embodiedforge.basketball.training import Schedule, train

    actor = make_policy(model)
    actor.enable_stance_feedback()
    actor.enable_near_stance()
    actor.reset_feedback(DRIVE_MODES)
    actor.enable_residual()
    with torch.no_grad():
        actor.stance_sensor[-1] = 80
        actor.stance.fill_(0.4)
        actor.stance_rate.fill_(-0.3)
        actor.stance_near.fill_(0.15)
    monkeypatch.setattr(stance, "RESPONSE_PROFILES", stance.PROFILES[:1])
    monkeypatch.setattr(stance, "REFINE_PROFILES", stance.REFINE_PROFILES[:1])
    monkeypatch.setattr(stance, "REFINE_SHOTS", 1)
    monkeypatch.setattr(
        drive_fit, "fit_stance_sensor", lambda *args: pytest.fail("Sensor changed")
    )
    source = tmp_path / "source.json"
    write_json(source, checkpoint(actor, model))
    root = tmp_path / "updated"
    trained = train(
        root, initial=source, schedule=Schedule(0, 0, 0, stance=2), snapshots=True
    )
    run = json.loads((root / "run.json").read_bytes())
    assert run["stance"]["encoder_response"] == "frozen"
    assert run["stance"]["relative_to_checkpoint"]
    assert run["progress"]["batch"] == 2
    assert "sensor_training_rmse" not in run["progress"]
    for name, p in actor.named_parameters():
        if name not in ("stance", "stance_rate"):
            assert torch.equal(trained.get_parameter(name), p)
    obs = torch.cat(
        (actor.base.new_tensor([[3.2, 0], [2, 0]]), actor.center.expand(2, -1)), dim=1
    )
    obs[0, -1] += 0.01
    first = grip_history.STANCE - grip_history.START
    assert torch.equal(trained(obs)[:, :first], actor(obs)[:, :first])
    assert torch.equal(trained(obs)[1], actor(obs)[1])
    assert checkpoints(root)[-1].digest == file_sha256(root / "checkpoint.json")


def test_near_response_interpolates_and_preserves_release(model, tmp_path, monkeypatch):
    import torch

    from embodiedforge.basketball.motion import Spot
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy
    from embodiedforge.basketball.replay import replay

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import stance_check

    a = make_policy(model)
    with pytest.raises(ValueError, match="feedback"):
        a.enable_near_stance()
    a.enable_stance_feedback()
    a.requires_grad_(False)
    a.stance.fill_(0.3)
    a.stance_rate.fill_(0.5)
    a.stance_sensor[-1] = 100
    targets = a.base.new_tensor([[2.05, 0], [2.825, 0], [3.15, 0]])
    x = torch.cat((targets, a.center.expand(3, -1)), 1)
    x[:, -1] += x.new_tensor([0.3, -0.3, 0.3])
    far = a(x)
    spot = Spot("near", 2.15, 21, -1.17)
    before = replay(model, spot, a.act, delay=7)
    a.enable_near_stance()
    torch.testing.assert_close(a(x), far, rtol=0, atol=0)
    a.requires_grad_(False)
    a.stance_near[0].fill_(-1.1)
    a.stance_near[1].fill_(0.9)
    expected = x.new_tensor([[0, 0, 1, 1], [0.5, -0.5, 0.5, -0.5], [1, 1, 0, 0]])
    torch.testing.assert_close(a.stance_factors(x), expected)
    low, high = a.command_bounds()
    u = a(x)
    assert (low <= u + 1e-11).all() and (high >= u - 1e-11).all()
    assert torch.equal(u[-1], far[-1]) and not torch.equal(u[0], far[0])
    path = tmp_path / "near.json"
    record = checkpoint(a, model)
    write_json(path, record)
    restored = read_policy(model, path)
    assert torch.equal(restored(x), u)
    after = replay(model, spot, restored.act, delay=7)
    assert stance_check(before, after, 7)["leg_change_rad"] > 0
    record["stance_near"].pop()
    write_json(path, record)
    with pytest.raises(ValueError, match="stance_near"):
        read_policy(model, path)


def test_real_two_finger_training_is_replayable(model, tmp_path, monkeypatch):
    from embodiedforge.basketball import adaptive_load
    from embodiedforge.basketball.training import Schedule, train

    with pytest.raises(ValueError, match="nonnegative"):
        Schedule(0, 0, 0, share_load=1)
    schedule = Schedule(0, 0, 0, share_load=True)
    with pytest.raises(ValueError, match="adaptive"):
        train(tmp_path / "wrong", form="cupped", schedule=schedule)
    monkeypatch.setattr(adaptive_load, "STEPS", (2, 2))
    root = tmp_path / "grip"
    policy = train(root, form="adaptive", schedule=schedule, snapshots=True)
    steps = checkpoints(root)
    assert steps[1].stage == "adaptive-reach"
    assert steps[-1].stage == "adaptive-load"
    assert np.isfinite(policy.direction.detach().numpy()).all()
    rows = [
        json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()
    ]
    assert all(r["loss"] <= r["initial_loss"] for r in rows)
    assert all(0 <= r["min_pair_ms"] <= 54 for r in rows)
    assert rows[-1]["batch"] == 6


def test_release_and_residual_training(model, tmp_path, monkeypatch):
    import torch

    from embodiedforge.basketball import adaptive_load, adaptive_residual
    from embodiedforge.basketball.adaptive import DRIVE_MODES
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy
    from embodiedforge.basketball.training import Schedule, train

    with pytest.raises(ValueError, match="nonnegative"):
        Schedule(0, 0, 0, release=True)
    for wrong in (True, -1, 0.5):
        with pytest.raises(ValueError, match="nonnegative"):
            Schedule(0, 0, 0, wrist=wrong)
        with pytest.raises(ValueError, match="nonnegative"):
            Schedule(0, 0, 0, arm_effort=wrong)
    with pytest.raises(ValueError, match="drive response"):
        train(
            tmp_path / "empty", form="adaptive", schedule=Schedule(0, 0, 0, residual=1)
        )
    actor = make_policy(model)
    actor.enable_stance_feedback()
    actor.reset_feedback(DRIVE_MODES)
    with torch.no_grad():
        actor.direction[0, 0] = 0.02
        actor.projection[-2, -1] = 30
        actor.stance_sensor[-1] = 100
    source = tmp_path / "parent.json"
    write_json(source, checkpoint(actor, model))
    monkeypatch.setattr(
        adaptive_load, "_RELEASE_PROFILES", adaptive_load._RELEASE_PROFILES[:1]
    )
    with pytest.raises(ValueError, match="at least two"):
        Schedule(0, 0, 0, residual=1, residual_profiles=1)
    root = tmp_path / "release"
    state = torch.get_rng_state()
    policy = train(
        root,
        initial=source,
        schedule=Schedule(0, 0, 0, release=1, residual=1, residual_profiles=4),
        snapshots=True,
    )
    assert torch.equal(state, torch.get_rng_state())
    assert [s.stage for s in checkpoints(root)] == [
        "initial",
        "drive-release",
        "drive-residual",
    ]
    first, last = [
        json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()
    ]
    assert first["batch"] == 6 and first["loss"] <= first["initial_loss"]
    assert last["batch"] == 3 * adaptive_residual.SHOTS
    assert last["validation"] == adaptive_residual.SHOTS
    loaded = read_policy(model, root)
    obs = torch.cat(
        (actor.base.new_tensor([[3.2, 0], [2, 0]]), actor.center.expand(2, -1)), dim=1
    )
    obs[0, -1] -= 0.03
    torch.testing.assert_close(loaded(obs), policy(obs), rtol=0, atol=0)
    assert torch.equal(loaded.stance_sensor, actor.stance_sensor)
    assert torch.equal(loaded.projection, actor.projection)
    with torch.no_grad():
        for p in loaded.residual.parameters():
            p.zero_()
    torch.testing.assert_close(
        loaded.corrected_aim(obs) - obs[:, :2],
        obs.new_tensor([[0.009, 0], [0, 0]]),
        rtol=0,
        atol=1e-12,
    )
    broken = checkpoint(policy, model)
    del broken["residual.4.bias"]
    write_json(source, broken)
    with pytest.raises(ValueError, match="Unexpected"):
        read_policy(model, source)
    loaded.reset_feedback(DRIVE_MODES)
    assert loaded.residual is None

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from record_g1_training import chain

    from embodiedforge.basketball import adaptive_guide

    monkeypatch.setattr(adaptive_guide, "_DISTANCES", np.array([2.2, 2.7, 3.1]))
    final = tmp_path / "guide"
    adjusted = train(
        final, initial=root, schedule=Schedule(0, 0, 0, guide=1), snapshots=True
    )
    wrist = tmp_path / "wrist"
    tuned = train(
        wrist, initial=final, schedule=Schedule(0, 0, 0, wrist=1), snapshots=True
    )
    assert chain(wrist, [root, final])[-1].stage == "drive-wrist"
    params = json.loads((wrist / "run.json").read_bytes())["wrist"]
    assert params["profile_effort_fraction"] > params["nominal_effort_fraction"]
    row = json.loads((wrist / "metrics.jsonl").read_bytes())
    assert row["batch"] == 6 and row["loss"] <= row["initial_loss"]
    assert row["command_margin_rad"] > 0
    for key, value in adjusted.state_dict().items():
        if key != "direction":
            torch.testing.assert_close(tuned.state_dict()[key], value, rtol=0, atol=0)
    arms = tmp_path / "arms"
    combined = train(
        arms, initial=wrist, schedule=Schedule(0, 0, 0, arm_effort=1), snapshots=True
    )
    assert chain(arms, [root, final, wrist])[-1].stage == "drive-arm-effort"
    from embodiedforge.basketball.motion import CUP_END

    params = json.loads((arms / "run.json").read_bytes())["arm_effort"]
    assert params["support_until"] == CUP_END + 20
    stats = json.loads((arms / "metrics.jsonl").read_bytes())
    assert stats["batch"] == 6 and stats["loss"] <= stats["initial_loss"]
    assert stats["min_foot_n"] >= 0
    for key, value in tuned.state_dict().items():
        if key != "direction":
            torch.testing.assert_close(
                combined.state_dict()[key], value, rtol=0, atol=0
            )
    steps = chain(final, [root])
    assert len(steps) == 4 and steps[-1].stage == "drive-guide"
    assert steps[-1].digest == file_sha256(final / "checkpoint.json")
    torch.testing.assert_close(adjusted.feedback, policy.feedback, rtol=0, atol=0)
    assert adjusted.residual is not None
    assert (
        json.loads((final / "run.json").read_bytes())["guide"]["near_depth_mm"] == 0.14
    )
    with pytest.raises(ValueError, match="Discontinuous"):
        chain(final, [final])


def test_loaded_mesh_distinguishes_separated_frames(model, monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_hands import LoadedMesh
    from evaluate_g1_drive_transfer import _mesh_summary

    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.replay import replay

    check = LoadedMesh()
    shot = replay(model, SPOTS[1])
    first = check(shot)
    loads = shot.hand_region_loads_n
    for j, side in enumerate(("left", "right")):
        assert first[side]["loaded_steps"] == (loads[:, j].sum(1) > 1e-6).sum()
    # A deliberately inconsistent recording has a positive gap at an
    # additional loaded frame. Neither hand is carrying the real ball here.
    loads[405, 0, 0] = 15.0
    second = check(shot)
    report = _mesh_summary([first, second])["left"]
    assert (
        sum(report["patch_steps"].values())
        == 2 * (shot.hand_patch_loads_n[:, 0] > 1e-6).sum()
    )
    assert report["max_gap_trial"] == 1
    assert report["max_gap_tick"] == 405
    assert report["positive_gap_steps"] == 2 * first["left"]["positive_gap_steps"] + 1
    assert report["max_separated_force_n"] >= 15.0


def test_queue_aligned_digit_evidence(model, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_finger_loads import finger_loads

    from embodiedforge.basketball.hand_geometry import REGIONS
    from embodiedforge.basketball.scene import DT

    trace = np.zeros((300, 2, len(REGIONS)))
    trace[231:260, 1, :2] = [15.0, 10.0]
    trace[245, 1, -1] = 80.0
    first = finger_loads(trace, 265 * DT)
    assert first["push_pair_ms"] == 58
    assert first["last_60_pair_ms"] == 50
    assert first["right_peak_digit_n"] == 15.0
    assert first["index_share"] == pytest.approx(0.4)
    assert first == finger_loads(np.roll(trace, 8, axis=0), 273 * DT, delay=8)


def test_new_modes_keep_the_actor_contract_and_serialize(model, tmp_path):
    import torch

    from embodiedforge.basketball.adaptive import DRIVE_MODES, MODES
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy

    a = make_policy(model)
    assert a.origin.shape[-1] == MODES
    with torch.no_grad():
        a.direction[0, 0] = 0.02
    old = checkpoint(a, model)
    a.reset_feedback(DRIVE_MODES)
    with torch.no_grad():
        a.projection[-2, -1] = 30
        a.feedback[-1, 0] = 0.03
    new = checkpoint(a, model)
    assert old["contract"] == new["contract"]
    assert old["direction"] == new["direction"]
    assert new["feedback"] != old["feedback"]
    file = tmp_path / "new.json"
    write_json(file, new)
    loaded = read_policy(model, file)
    target = a.center.new_tensor([[2.73, 0.01]])
    obs = torch.cat((target, a.center), dim=1)
    changed = obs.clone()
    changed[0, -2] += 0.01
    assert torch.any(a(changed) != a(obs))
    torch.testing.assert_close(a(changed), loaded(changed), rtol=0, atol=0)
    new["origin"][0].append(0)
    write_json(file, new)
    with pytest.raises(ValueError, match="mode count"):
        read_policy(model, file)


def test_stance_is_delayed_and_preserves_the_shot(model, tmp_path, monkeypatch):
    import torch

    from embodiedforge.basketball.motion import Spot
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy
    from embodiedforge.basketball.recovery import PITCH
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.training import Schedule, train

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import stance_check

    policy = make_policy(model)
    spot = Spot("far", 3.17, -44, 0.83)
    original = replay(model, spot, policy.act, delay=8)
    inputs = torch.cat((policy.base.new_tensor([[2.5, 0.01]]), policy.center), dim=1)
    close = policy(inputs)
    assert "stance" not in checkpoint(policy, model)
    policy.enable_stance()
    with torch.no_grad():
        policy.stance[2:4] = 0.7
    torch.testing.assert_close(policy(inputs), close, rtol=0, atol=0)
    file = tmp_path / "stance.json"
    record = checkpoint(policy, model)
    write_json(file, record)
    copy = read_policy(model, file)
    shot = replay(model, spot, copy.act, delay=8)
    check = stance_check(original, shot, 8)
    assert 0.0 < check["leg_change_rad"] < 0.003
    assert check["release_margin_ms"] > 0
    assert check["ball_position_difference_m"] < 1e-10
    changed = np.flatnonzero(np.any(original.commands != shot.commands, axis=0))
    np.testing.assert_array_equal(changed, PITCH)
    shot.commands[276, 18] += 1e-10
    with pytest.raises(ValueError, match="leg window"):
        stance_check(original, shot, 8)
    record["stance"][0].pop()
    with pytest.raises(ValueError):
        write_json(file, record)
        read_policy(model, file)
    with pytest.raises(ValueError, match="nonnegative"):
        Schedule(0, 0, 0, stance=-1)
    with pytest.raises(ValueError, match="adaptive"):
        train(tmp_path / "wrong", form="cupped", schedule=Schedule(0, 0, 0, stance=1))


def test_drive_samples_and_fit_are_independent_of_worker_order(model):
    import torch

    from embodiedforge.basketball import drive_fit, grip_history
    from embodiedforge.basketball.adaptive import DRIVE_MODES
    from embodiedforge.basketball.policy import make_policy

    a = make_policy(model)
    with torch.no_grad():
        a.direction[0, 0] = 0.03
    first = drive_fit.examples(a, None, 321, 1, count=8)
    second = drive_fit.examples(a, None, 321, 2, count=8)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert first.shape[1] == grip_history.WIDTH + 4
    a.reset_feedback(DRIVE_MODES)
    err = drive_fit._fit(a, first)
    assert torch.isfinite(err).all()
    assert err.square().sum() < first[:, -2:].square().sum()


def test_drive_training_records_actual_weights(model, tmp_path):
    from embodiedforge.basketball.policy import read_policy
    from embodiedforge.basketball.training import Schedule, train

    output = tmp_path / "training"
    fit = train(
        output,
        schedule=Schedule(1, 0, 0),
        form="adaptive",
        snapshots=True,
        vary_drives=True,
    )
    first, last = checkpoints(output)
    assert first.stage == "initial" and last.stage == "drive-aim"
    assert first.digest != last.digest
    assert last.digest == file_sha256(output / "checkpoint.json")
    assert (fit.direction == read_policy(model, last.file).direction).all()
    assert json.loads((output / "run.json").read_bytes())["vary_drives"]
    with pytest.raises(ValueError, match="adaptive"):
        train(tmp_path / "wrong", form="cupped", vary_drives=True)


def test_paired_cases_keep_ball_placement_and_clock(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import cases

    mild = list(cases(920, 6, scale=0))
    varied = list(cases(920, 6))
    assert varied == list(cases(920, 6))
    reduced = list(cases(920, 6, torque_scale=0.90))
    for row in reduced:
        assert row["dynamics"]["torque_scale"] == 0.90
        row["dynamics"]["torque_scale"] = 1.0
    assert reduced == varied
    for value in (0, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="torque"):
            list(cases(920, 1, torque_scale=value))
    for a, b in zip(mild, varied, strict=True):
        for key in ("spot", "mass", "friction", "delay", "offset", "noise_seed"):
            assert a[key] == b[key]
        assert a["encoder_sigma"] == 0 < b["encoder_sigma"]
        assert a["dynamics"]["kp_scale"] == 1
        assert 0.97 <= b["dynamics"]["kp_scale"] <= 1.03
        assert np.isfinite(list(b["dynamics"].values())).all()
    with pytest.raises(ValueError, match="scale"):
        list(cases(920, 1, scale=-1))
    fast, slow = [list(cases(63, 6, response=name)) for name in ("fast", "slow")]
    for a, b in zip(fast, slow, strict=True):
        first, second = a.pop("dynamics"), b.pop("dynamics")
        assert a == b and 3.02 <= a["spot"]["distance"] <= 3.2
        assert first["kp_scale"] > 1.02 > first["kv_scale"]
        assert second["kv_scale"] > 1.02 > second["kp_scale"]
        assert first["kp_scale"] + second["kp_scale"] == pytest.approx(2.0)
        assert first["kv_scale"] + second["kv_scale"] == pytest.approx(2.0)


@pytest.mark.parametrize("damping", [0.0, 0.021])
def test_contact_loss_uses_solver_acceleration(model, damping):
    import torch

    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.contacts import ContactMeasurements
    from embodiedforge.basketball.hand_geometry import REGIONS
    from embodiedforge.basketball.launch import launch_with_acceleration
    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import ArmDynamics

    if damping:
        ArmDynamics(damping=damping, kp_scale=1.02, kv_scale=0.98).apply(model)
    sim = LaunchAdjoint(model)
    measure = ContactMeasurements(model)
    anchor = replay(model, SPOTS[4])
    window = slice(220, 305)
    state = torch.tensor(anchor.states[None, window.start])
    commands = torch.tensor(anchor.commands[None, window], requires_grad=True)
    path, acceleration = launch_with_acceleration(sim, state, commands)
    if damping:
        with pytest.raises(ValueError, match="solver"):
            measure(path)
    values = measure(path, acceleration)[0]
    detail = ContactMeasurements(model, fingers=True)(path, acceleration)
    expected = anchor.hand_region_loads_n[window]
    np.testing.assert_allclose(
        detail.region_n[0].detach(), expected, rtol=2e-6, atol=3e-6
    )
    torch.testing.assert_close(detail.region_n.sum(-1), detail.hand_n)
    torch.testing.assert_close(detail.foot_n[0], values[..., 0])
    assert detail.housing_m.min() > 0 and detail.tips_m.min() < 0
    for i, array in enumerate((anchor.foot_loads_n, anchor.hand_loads_n)):
        np.testing.assert_allclose(
            values[..., i].detach(), array[window], rtol=2e-6, atol=3e-6
        )
    if not damping:
        torch.testing.assert_close(measure(path)[0], values, atol=1e-8, rtol=1e-9)
    with pytest.raises(ValueError, match="per step"):
        measure(path, acceleration[:, 1:])
    (direct,) = torch.autograd.grad(acceleration[0, 5, 18], commands, retain_graph=True)
    assert torch.isfinite(direct).all() and direct[0, 5].norm() > 0
    weights = torch.linspace(0.2, 1.0, len(values), dtype=torch.float64)
    ring = REGIONS.index("ring")
    (finger_grad,) = torch.autograd.grad(
        detail.region_n[0, :, 0, ring] @ weights, commands, retain_graph=True
    )
    (gradient,) = torch.autograd.grad(values[:, 1, 0] @ weights, commands)
    direction = np.zeros_like(anchor.commands)
    direction[277:285, 9] = np.linspace(0.01, 0.15, 8)

    def native(eps):
        controls = anchor.commands + eps * direction
        trial = replay(model, SPOTS[4], applied_controls=controls)
        return trial.foot_loads_n[window, 1] @ weights.numpy()

    eps = 1e-7
    finite = (native(eps) - native(-eps)) / (2 * eps)
    assert abs(finite) > 1e-3
    predicted = (gradient[0].numpy() * direction[window]).sum()
    assert predicted == pytest.approx(finite, rel=4e-4, abs=1e-4)

    direction.fill(0)
    direction[220:227, 20] = 0.08

    def finger(eps):
        controls = anchor.commands + eps * direction
        trial = replay(model, SPOTS[4], applied_controls=controls)
        return trial.hand_region_loads_n[window, 0, ring] @ weights.numpy()

    finite = (finger(eps) - finger(-eps)) / (2 * eps)
    assert abs(finite) > 1e-3
    predicted = (finger_grad[0].numpy() * direction[window]).sum()
    assert predicted == pytest.approx(finite, rel=5e-4, abs=1e-4)


def test_late_post_release_correction_checks_entire_unchanged_prefix(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    from copy import deepcopy
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import stance_check

    from embodiedforge.basketball.recovery import PITCH
    from embodiedforge.basketball.scene import DT

    before = SimpleNamespace(
        states=np.zeros((310, 84)),
        commands=np.zeros((309, 29)),
        hand_region_loads_n=np.zeros((309, 2, 6)),
        hand_loads_n=np.zeros((309, 2)),
        metrics=dict(release_s=269 * DT),
        net=None,
    )
    before.hand_loads_n[268, 1] = before.hand_region_loads_n[268, 1, 0] = 1
    after = deepcopy(before)
    after.commands[272, PITCH[0]] = -0.001
    assert stance_check(before, after, 0)["release_margin_ms"] == pytest.approx(6)
    after.states[271, 2] = 1e-11
    with pytest.raises(AssertionError):
        stance_check(before, after, 0)
    after.states[271, 2] = 0
    after.hand_loads_n[273, 1] = 1
    with pytest.raises(ValueError, match="Incomplete release"):
        stance_check(before, after, 0)
    after.hand_loads_n[273, 1] = 0
    after.commands[268, PITCH[0]] = -0.00001
    with pytest.raises(ValueError, match="Incomplete release"):
        stance_check(before, after, 0)
