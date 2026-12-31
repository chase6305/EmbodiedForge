"""Offline checks for the fine G1 hand guard experiment."""

from pathlib import Path

import numpy as np
import pytest

from embodiedforge.basketball import grip_history as grip


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_subsets_preserve_encoder_jitter_and_motor_queue():
    pytest.importorskip("mujoco", minversion="3.10")
    from g1_hold_replay import subset
    from g1_rise_cases import Trial

    rng = np.random.default_rng(71403)
    trial = Trial(
        rng.normal(size=(5, 3)),
        np.array([1, 3, 4, 8, 10]),
        rng.normal(size=(5, 2)),
        0.0002,
        rng,
        np.ones(6),
        np.ones(3),
        rng.normal(size=(5, 4)),
    )
    idx = [3, 0, 4]
    part, noise = subset(trial, idx)
    _, again = subset(trial, idx)
    np.testing.assert_array_equal(noise, again)
    np.testing.assert_array_equal(noise, grip.encoder_noise((5,), rng)[idx])
    for field in ("positions", "delay", "targets", "previous"):
        np.testing.assert_array_equal(getattr(part, field), getattr(trial, field)[idx])
    for bad in ([], True, [True], [1.5], [2, 2], [0, 5], [-1, 0], [[1]]):
        with pytest.raises(ValueError, match="reset indices"):
            subset(trial, bad)


def test_key_frame_comparisons_reject_misaligned_timecodes():
    from g1_balance_review import chapters

    film = dict(
        fps=50,
        count=40,
        chapters=[
            dict(
                number=k + 1,
                first=4 * k,
                stop=4 * k + 4,
                title="shot",
                label=str(k),
                frames=[[0, 1], [1, 3]],
            )
            for k in range(10)
        ],
    )
    view = chapters(film)
    assert view[2]["marks"] == [[1, 10]]
    film["chapters"][3]["frames"][1][0] = 2
    with pytest.raises(ValueError, match="aligned"):
        chapters(film)
    film["chapters"][3]["frames"][1][1] = 2
    with pytest.raises(ValueError, match="duration"):
        chapters(film)


def test_clearance_gate_is_bounded_and_independent_of_future_encoders():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from embodiedforge.basketball.wrist_clearance import WristClearance

    actor = SimpleNamespace(
        base=torch.zeros(1, dtype=torch.double), support_window=grip.QUICK_SUPPORT
    )
    with pytest.raises(ValueError, match="prepared"):
        WristClearance(actor)
    actor.support_window = grip.PREPARED_SUPPORT
    model = WristClearance(actor).requires_grad_(False)
    raw = (
        torch.randn(
            (9, grip.WIDTH),
            generator=torch.Generator().manual_seed(76),
            dtype=torch.double,
        )
        * 0.003
    )
    model.queue[0] = 9.5
    model.initial[-1].weight.zero_()
    model.initial[-1].bias.fill_(0.295)
    model.refined[-1].weight.zero_()
    model.refined[-1].bias.fill_(-0.3)
    model.pulse[1:-1, 6] = 0.026
    a, b = model.gains(raw)
    assert torch.all(a >= 0) and torch.all(b >= 0) and torch.all(a + b <= 1)
    support = model.support_delta(raw)
    wrist = model.wrist_delta(raw)
    assert torch.count_nonzero(support[:, :11]) == 0
    assert torch.count_nonzero(support[:, 104:]) == 0
    assert torch.count_nonzero(wrist[:, 0]) == 0
    total = support[:, 24:104] + wrist
    torch.testing.assert_close(total[:, 9:-1, 21], raw.new_full((len(raw), 70), 0.026))
    raw[:, 45:] = torch.nan
    torch.testing.assert_close(model.wrist_delta(raw), wrist)
    raw[:, 30:] = torch.nan
    torch.testing.assert_close(model.support_delta(raw), support)
    model.validate()
    for v in (0.041, float("nan")):
        model.pulse[8, 1] = v
        with pytest.raises(ValueError):
            model.validate()


def test_finger_reserve_only_uses_the_first_two_encoder_windows():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from embodiedforge.basketball.wrist_clearance import (
        CARRY_START,
        CARRY_STOP,
        WristClearance,
    )

    support = grip.PREPARED_SUPPORT
    actor = SimpleNamespace(
        base=torch.zeros(1, dtype=torch.double), support_window=support
    )
    arm = WristClearance(actor).requires_grad_(False)
    x = torch.zeros(6, grip.WIDTH, dtype=torch.double)
    x[:, support.width :] = torch.nan
    arm.pulse[2:-2, 3] = 0.03
    arm.carry[1:-1, 4] = -0.011
    arm.queue[0] = 9
    for head in (arm.initial, arm.reserve):
        head[-1].weight.zero_()
    arm.reserve[-1].bias.fill_(1.0)
    arm.initial[-1].bias.fill_(-0.2)
    withdrawal = arm.support_delta(x)
    assert torch.isfinite(withdrawal).all()
    assert not torch.count_nonzero(withdrawal[:, :, 19])
    assert torch.count_nonzero(withdrawal[:, :, 18])
    arm.initial[-1].bias.fill_(1.34)
    carry = arm.support_delta(x)
    assert not torch.count_nonzero(carry[:, :, 18])
    first = CARRY_START - support.start
    end = CARRY_STOP - support.start
    assert not torch.count_nonzero(carry[:, : first + 1])
    assert not torch.count_nonzero(carry[:, end - 1 :])
    torch.testing.assert_close(
        carry[:, first + 1 : end - 1, 19],
        x.new_full((len(x), end - first - 2), -0.0055),
    )
    arm.initial[-1].bias.fill_(3.0)
    arm.reserve[-1].bias.fill_(-0.1)
    assert torch.count_nonzero(arm.support_delta(x)) == 0
    for idx, v in [(0, 0.34), (1, 0.78)]:
        arm.reserve[-1].bias.fill_(-0.1)
        arm.reserve[-1].bias[idx] = v
        torch.testing.assert_close(arm.support_delta(x), 2 * carry)
    arm.validate()
    arm.carry[1, 2] = 0.0120001
    with pytest.raises(ValueError, match="support pulse"):
        arm.validate()


def test_grip_partitions_keep_both_clocks_out_of_the_fit(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import g1_fine_grip_cases as cases
    import g1_fine_grip_forecast as fit

    held = cases.sample([], validation=True)
    train = cases.sample([])
    assert len(held) == 512 and len(train) == 632
    for split, rows in [("train", train), ("validation", held)]:
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            assert left[2:5] == right[2:5] and left[2] == split
            assert (left[-1], right[-1]) == (2, 4)
    assert not set(tuple(k[3:5]) for k in train) & set(tuple(k[3:5]) for k in held)
    empty = np.zeros((len(held), 28))
    with pytest.raises(ValueError, match="held-out"):
        fit.fit(tmp_path, None, held, empty, empty)
    with pytest.raises(ValueError, match="Repeated"):
        cases.scan(tmp_path, tmp_path, [held[0], held[0]], 1)
    with pytest.raises(ValueError, match="positive"):
        cases.scan(tmp_path, tmp_path, held, 0)


def test_reserve_network_fit_ignores_excluded_labels_and_readings():
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import g1_fine_grip_forecast as fit

    rng = np.random.default_rng(127)
    angles = rng.normal(size=(128, 45))
    names = ("six_n", "motor", "demand_tick", "demand", "shell_mm")
    scores = np.zeros(128, dtype=[(n, "f8") for n in names])
    scores["six_n"] = rng.random(128)
    scores["shell_mm"] = rng.normal(size=128)
    scores["motor"][::2] = 28
    scores["demand_tick"] = 102
    scores["demand"] = 0.966
    keep = np.arange(128) % 3 != 0
    weights = fit.train_head(angles, scores, keep, 30, epochs=2, reserve=True)
    angles[~keep] = 123.0
    angles[:, 30:] = -456.0
    scores["shell_mm"][~keep] = 27.0
    scores["six_n"][~keep] = 0.1
    scores["demand"][~keep] = 1.8
    repeat = fit.train_head(angles, scores, keep, 30, epochs=2, reserve=True)
    assert weights.keys() == repeat.keys()
    for name in weights:
        np.testing.assert_array_equal(weights[name], repeat[name])
    with pytest.raises(ValueError, match="first two"):
        fit.train_head(angles, scores, keep, 45, epochs=1, reserve=True)


def test_aim_calibration_excludes_development_features_and_labels():
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import g1_fine_grip_aim as fit

    rng = np.random.default_rng(2861)
    x = rng.normal(size=(336, fit.AIM_WIDTH))
    y = rng.normal(size=(len(x), 2))
    margin = rng.uniform(-4, 80, len(x))
    mask = np.arange(len(x)) % 4 != 0
    weights = fit.learn(x, y, mask, margin, epochs=2)
    for data in (x, y, margin):
        data[~mask] = np.nan
    held = fit.learn(x, y, mask, margin, epochs=2)
    assert held.keys() == weights.keys()
    for k in held:
        np.testing.assert_array_equal(held[k], weights[k])
    for bad in [np.ones_like(mask), ~mask, mask.astype(int), mask[:1], mask[:] & False]:
        with pytest.raises(ValueError, match="aim calibration"):
            fit.learn(x, y, bad, margin, epochs=1)


def test_local_controls_only_change_the_intended_arm_and_command_window():
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import g1_fine_grip_lift as lift
    import g1_fine_grip_release as release
    import g1_fine_grip_transition as handoff

    p = lift.reserve_basis()
    assert p.shape[:2] == (80, 29)
    assert not np.any(p[:28]) and not np.any(p[78:])
    assert not np.any(p[:, :15]) and not np.any(p[:, [19, 24, 26]])
    u = release.basis()
    assert u.shape[:2] == (84, 29) and not np.any(u[58:])
    assert not np.any(u[:, :15]) and not np.any(u[:, [19, 26]])
    early = handoff.controls(False)
    assert (
        early.shape[:2] == (20, 29)
        and not np.any(early[:, :22])
        and not np.any(early[:, 26])
    )
    guide = handoff.controls(True)
    assert guide.shape[:2] == (24, 29)
    assert not np.any(guide[:, :15]) and not np.any(guide[:, 22:])
    assert not np.any(guide[0])
    assert np.any(early[0])
    for tensor in [p, u, early, guide]:
        assert np.isfinite(tensor).all()
        assert np.linalg.norm(tensor, axis=(0, 1)).min() > 0.0


def test_guide_return_peak_and_weak_pressure_have_distinct_aggregation():
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import g1_fine_grip_transition as transition

    a = dict(contacts=3, pair=0.11, peak=0.92, max_bump=0.112, out=0.7, early=0.31)
    b = dict(contacts=1, pair=0.13, peak=0.97, max_bump=0.013, out=0.2, early=0.24)
    assert transition.summarize([a, b]) == dict(
        contacts=4, pair=0.11, peak=0.97, max_bump=0.112, out=0.2, early=0.24
    )
    assert transition.accept(b, a, 4, True)
    assert not transition.accept(a, b, 4, True)
    assert not transition.accept(dict(b, peak=1.0), a, 4, True)
    assert not transition.accept(dict(b, early=0.1), a, 4, True)


def test_retreat_uses_only_the_longitudinal_residual_and_has_a_four_cm_cap():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from embodiedforge.basketball.wrist_clearance import WristClearance

    actor = SimpleNamespace(
        base=torch.zeros(1, dtype=torch.double), support_window=grip.PREPARED_SUPPORT
    )
    gate = WristClearance(actor)
    with pytest.raises(ValueError, match="requires an aim"):
        gate.enable_retreat_limit()
    gate.enable_aim()
    gate.enable_retreat_limit()
    target = actor.base.new_tensor([[2.0, 0.04], [2.6, -0.04], [3.2, 0.0]])
    prior = target + actor.base.new_tensor([[0.0, 0.0], [0.2, 0.0], [0.3, 0.0]])
    desired = target + actor.base.new_tensor(
        [[-0.08, 0.03], [0.11, -0.02], [-0.01, 0.09]]
    )
    corrected = gate.limit_retreat(target, prior, desired)
    assert torch.equal(corrected[:, 1], desired[:, 1])
    torch.testing.assert_close(
        corrected[:, 0] - desired[:, 0], target.new_tensor([0.0, 0.02, 0.04])
    )
    assert torch.equal(corrected[0], desired[0])
    gate.retreat_cm.fill_(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        gate.validate()


def test_pressure_fit_excludes_development_and_interpolates_right_arm_only():
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import g1_fine_grip_transfer as transfer

    rng = np.random.default_rng(98210)
    rows = np.empty((6, 28), dtype=[("dynamic", "f8", (7,)), ("angles", "f8", (195,))])
    keys = [
        ("grid", i, "development" if i < 2 else "train", "lower", i, i % 2 * 2 + 2)
        for i in range(len(rows))
    ]
    rows["dynamic"] = rng.normal(size=(6, 28, 7)) * transfer.DRIVE + transfer.CENTER
    rows["angles"] = rng.normal(0, 0.002, (6, 28, 195))
    w = transfer.fit(keys, rows)
    rows["angles"][:2] = np.nan
    rows["dynamic"][:2] = np.nan
    again = transfer.fit(keys, rows)
    for k in w:
        np.testing.assert_array_equal(w[k], again[k])
    valid = rows[-1]
    low = np.zeros((20, 29))
    high = np.zeros_like(low)
    low[:, 22] = -0.02
    high[:, 22] = 0.01
    pulses = transfer.apply(w, valid, low, high)
    assert pulses.shape == (28, 20, 29)
    assert np.count_nonzero(pulses[:, :, :22]) == 0
    assert np.count_nonzero(pulses[:, :, 23:]) == 0
    assert np.all(pulses >= low - 1e-15) and np.all(pulses <= high + 1e-15)
    assert np.ptp(pulses[:, 0, 22]) > 0.02
    bad = [(*k[:2], "validation", *k[3:]) for k in keys]
    with pytest.raises(ValueError, match="Unexpected"):
        transfer.fit(bad, rows)


def test_calibration_selection_rejects_held_out_and_duplicate_sample_keys():
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import fit_g1_fine_grip as pipeline
    import g1_fine_grip_calibration as calibration
    import g1_fine_grip_cases as cases
    import g1_fine_grip_training as training

    train = cases.sample([])
    held = cases.sample([], validation=True)
    keys = train + [(*k[:2], "development", *k[3:]) for k in held[:16]]
    x = np.zeros((len(keys), 28), dtype=[("swept_mm", "f8"), ("error_mm", "f8")])
    before = calibration.choose(keys, x)
    x["swept_mm"][len(train) :] = -1000.0
    x["error_mm"][len(train) :] = 2000.0
    assert before == calibration.choose(keys, x)
    assert len(before) == len(set(before)) == 256
    assert all(k in train for k in before)
    for a, b in zip(
        calibration.reset(before[0])[1:], calibration.reset(before[0])[1:], strict=True
    ):
        np.testing.assert_array_equal(a, b)
    for key in [held[0], keys[-1]]:
        with pytest.raises(ValueError, match="training profile"):
            calibration.reset(key)
        with pytest.raises(ValueError, match="reset"):
            training.indices([(key, [0])], keys)
    with pytest.raises(ValueError, match="repeated"):
        training.indices([(keys[0], [0, 0])], keys)
    with pytest.raises(ValueError, match="positive"):
        pipeline.run(None, None, 0)


def test_overlap_has_six_causal_steps_and_five_free_motors():
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    from types import SimpleNamespace

    import g1_fine_grip_overlap as bridge

    from embodiedforge.basketball.wrist_clearance import WristClearance

    before = grip.READOUT + 1 - grip.LIFT.start
    actor = SimpleNamespace(
        base=torch.zeros(1, dtype=torch.float64), support_window=grip.PREPARED_SUPPORT
    )
    gate = WristClearance(actor)
    actor.palm_feedback = SimpleNamespace(avoidance=gate)
    design = bridge.basis()
    assert design.shape == (20, 29, 30)
    assert not np.any(design[6:]) and not np.any(design[:, :22])
    assert not np.any(design[:, [24, 26]])
    flat = design.reshape(-1, 30)
    np.testing.assert_array_equal(flat.T @ flat, np.eye(30))
    pulse = design @ np.linspace(-0.01, 0.01, 30)
    for i, j, val in [
        (0, 21, 0.001),
        (1, 24, 1.0e-7),
        (3, 26, 0.004),
        (6, 27, 0.001),
        (1, 25, np.inf),
    ]:
        bad = pulse.copy()
        bad[i, j] = val
        with pytest.raises(ValueError, match="handoff waveform"):
            bridge.install(actor, bad)
    assert gate.overlap is None
    bridge.install(actor, pulse)
    stored = gate.overlap_wave().detach().numpy()
    assert stored.shape == (grip.LIFT.steps, 29)
    np.testing.assert_array_equal(stored[before:-1], pulse[:6])
    assert not np.any(stored[:before]) and not np.any(stored[-1])


def test_grip_comparison_deduplicates_resets_but_tracks_joint_failures():
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import compare_g1_fine_grip as study

    names = "six_n pair_n guard_n guard_mm shell_mm arm_mm foot_n demand speed swept_mm guide_recontacts".split()
    a = np.full((4, 3), 0.5, dtype=[(k, "f8") for k in names])
    a["guard_n"] = 0
    a["guide_recontacts"] = 0
    b = a.copy()
    a["six_n"][:2, 1] = 0.1
    a["pair_n"][0, 1] = 0.0
    a["shell_mm"][2, 1] = 0.0
    b["guard_n"][2, 1] = 0.01
    b["speed"][3, 2] = 1.0
    score = study.paired(a, b)
    assert score["unique_resets"] == 6
    assert score["before_clocks"] == dict(either=2, both=1, only_1ms=1, only_half_ms=0)
    assert score["after_clocks"] == dict(either=2, both=0, only_1ms=1, only_half_ms=1)
    assert score["changes"]["any_failure"] == dict(
        resolved=[[0, 1], [1, 1]], new=[[3, 2]], both=[[2, 1]]
    )
    with pytest.raises(ValueError, match="paired"):
        study.paired(a[:-1], b[:-1])
    x = np.zeros(
        (4, 3),
        dtype=[
            ("angles", "f8", 195),
            *((k, "f8") for k in ("shift", "target", "lag", "dynamic", "offset")),
        ],
    )
    y = x.copy()
    y["angles"][:, :, 30:] = 1
    study.check_resets(x, y)
    y["angles"][0, 0, 29] = 0.1
    with pytest.raises(ValueError, match="angles"):
        study.check_resets(x, y)
    x["lag"][3, 1] = 1.0
    with pytest.raises(ValueError, match="solver clocks"):
        study.check_resets(x, x)


def test_grip_movie_aligns_physics_samples_and_section_time_without_video():
    import g1_grip_review as player

    chapters = []
    names = "wide lift lift lift wrist wrist shoot shoot guide guide grip rim rim wide".split()
    offset = 0
    for number, view in enumerate(names, 1):
        repeat = 1 if view == "wide" else 75
        item = dict(
            view=view,
            label="test",
            title="test",
            name=view,
            update=0,
            start_ms=136.0 if view == "lift" else 0.0,
            dt_ms=0.5,
            step=2,
            first=offset,
            stop=offset + 2 + repeat,
            number=number,
            frames=[[8, 1], [10, repeat], [12, 1]],
            focus=offset + (38 if repeat > 1 else 0),
        )
        if view not in ("wide", "rim"):
            item["section"] = dict(tick=10, path=f"cut-{number:02d}.png")
        offset = item["stop"]
        chapters.append(item)
    doc = dict(count=offset, chapters=chapters, fps=50)
    result = player.chapters(doc)
    assert result[3]["focus_ms"] == 141.0
    assert result[3]["samples"][-1][0] - result[3]["start"] == 76
    chapters[3]["start_ms"] += 0.5
    with pytest.raises(ValueError, match="aligned"):
        player.chapters(doc)
    chapters[3]["start_ms"] -= 0.5
    chapters[4]["section"]["tick"] = 9
    with pytest.raises(ValueError, match="solver step"):
        player.chapters(doc)
    chapters[4]["section"]["tick"] = 10
    chapters[4]["frames"][2][0] = 13
    with pytest.raises(ValueError, match="clock"):
        player.chapters(doc)


def test_pressure_recording_rejects_misaligned_clocks_and_damaged_forces(tmp_path):
    pytest.importorskip("mujoco", minversion="3.10")
    import json

    from record_g1_fine_grip import SIDES, TIPS, Capture, load

    from embodiedforge.runtime.hashing import file_sha256

    base = dict(poses=np.zeros((6, 43)), load=np.zeros((6, 2, 3)))
    rec = Capture(
        **base, summary={}, factor=4, trial={"delay": 10}, start_ms=136.0, details={}
    )
    assert rec.time(267) == 269.5 and rec.at(58) == 0
    base["load"][1, 0, 1] = -0.0001
    with pytest.raises(ValueError, match="force series"):
        Capture(
            **base,
            summary={},
            factor=4,
            trial={"delay": 10},
            start_ms=136.0,
            details={},
        )
    base["load"].fill(0)
    entries = []
    for i in range(2):
        path = tmp_path / f"carry-{i}.npz"
        np.savez(path, **base)
        entries.append(
            dict(
                summary={},
                factor=4,
                trial=dict(delay=10 + i),
                start_ms=136.0,
                sha256=file_sha256(path),
            )
        )
    doc = dict(
        kind="g1-fine-grip-recording",
        simulation_only=True,
        parts=list(TIPS),
        sides=list(SIDES),
        clips=dict(carry=entries),
    )
    (tmp_path / "run.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Misaligned"):
        load(tmp_path)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Changed recording"):
        load(tmp_path)


def test_native_wrist_intervals_keep_both_bounds_and_separate_force():
    pytest.importorskip("mujoco", minversion="3.10")
    from audit_g1_grip_exceptions import contacts, span

    gap = np.array([[-0.1, 0.1], [-0.1, -0.2], [0.012, 0.08], [0.0, -0.05]])
    guard = np.zeros_like(gap)
    guard[1, 1] = 0.41
    guard[3, 1] = 1.0e-6
    r = contacts(gap, guard, 4)
    assert r["side"] == "right" and r["at_ms"] == 0.5 and r["peak_n"] == 0.41
    assert r["overlap"] == dict(
        duration_ms=1.5, longest_ms=1.0, intervals_ms=[[0.0, 1.0], [1.5, 2.0]]
    )
    assert r["unsupported_overlap"]["duration_ms"] == 1.5
    assert r["load"]["duration_ms"] == 0.5
    assert not span(np.zeros(3, bool), 2)["intervals_ms"]
    assert span(np.ones(3, bool), 2)["longest_ms"] == 3.0
    for bad in (np.zeros((1, 3), bool), np.zeros(0, bool), np.ones(3)):
        with pytest.raises(ValueError):
            span(bad, 4)
    with pytest.raises(ValueError):
        contacts(gap, -guard, 4)


def test_queue_comparison_keeps_the_noise_stream_and_is_disjoint():
    pytest.importorskip("mujoco", minversion="3.10")
    from dataclasses import replace

    from compare_g1_grip_latency import constrained, fresh
    from g1_fine_grip_cases import sample, trial

    previous = {(k[3], k[4]) for k in sample([], validation=True)}
    keys = fresh()
    assert len(keys) == 256 and keys == fresh()
    assert not previous.intersection((k[3], k[4]) for k in keys)
    assert len({(k[3], k[4]) for k in keys}) == 128
    assert all(
        a[3:5] == b[3:5] and (a[-1], b[-1]) == (2, 4)
        for a, b in zip(keys[::2], keys[1::2], strict=True)
    )
    src = trial(keys[0])
    raw = np.resize([0, 3, 4, 5, 10], len(src.delay))
    src = replace(src, delay=raw.copy())
    dst = constrained(src)
    assert (
        dst.seed is src.seed
        and dst.shift is src.shift
        and dst.targets is src.targets
        and dst.positions is src.positions
        and dst.dynamics is src.dynamics
    )
    np.testing.assert_array_equal(src.delay, raw)
    np.testing.assert_array_equal(dst.delay, np.minimum(raw, 4))
    for lag in (
        np.array([-1, 2]),
        np.array([0.0, 1.0]),
        np.array([11]),
        np.array([[1, 2]]),
    ):
        with pytest.raises(ValueError):
            constrained(replace(src, delay=lag))


@pytest.mark.parametrize("substeps", [1, 2, 4])
def test_physical_hold_uses_named_fingers_after_motor_queue(substeps):
    pytest.importorskip("mujoco", minversion="3.10")
    from types import SimpleNamespace

    import audit_g1_substeps as audit
    from audit_g1_queue_sweep import push

    from embodiedforge.basketball.finger_loads import RISE

    lag = 3
    r = np.zeros((substeps * audit.STEPS, 2, len(audit.REGIONS)))
    idx = audit.REGIONS.index("index")
    mid = audit.REGIONS.index("middle")
    r[..., idx] = 1.3
    r[..., mid] = 2.5
    start = (RISE.start + lag) * substeps
    r[start - 1, 1, mid] = 0
    r[start + 4, 1, idx] = 0.093
    result = audit.contact_metrics(r, r[..., :3], lag, substeps)["hold"]
    assert result["index_n"] == result["pair_n"] == 0.093
    assert result["middle_n"] == 2.5
    assert result["pair_missing_ms"] == 2 / substeps
    if substeps == 1:
        # The reserve sweep covers only the two fine integration clocks.
        with pytest.raises(ValueError, match="fine contact clock"):
            push(SimpleNamespace(distal_n=r), lag, substeps)
        return
    series, missing = push(SimpleNamespace(distal_n=r), lag, substeps)
    assert series[start + 4].tolist() == [0.093, 2.5]
    assert missing["duration_ms"] == result["pair_missing_ms"] == 2 / substeps


def test_fixed_command_latency_changes_only_queue_and_reserve_is_new():
    pytest.importorskip("mujoco", minversion="3.10")
    import compare_g1_grip_latency as lat

    previous = lat.cases.sample([], validation=True) + lat.fresh()
    keys = lat.reserve()
    assert keys == lat.reserve() and len(keys) == 256
    assert len({k[3:5] for k in previous + keys}) == 512
    src = lat.cases.trial(keys[0])
    q = lat.constrained(src, 3)
    assert np.all(q.delay == 3) and q.seed is src.seed
    assert q.positions is src.positions and q.targets is src.targets
    for bad in (True, 1.2, -1, 11):
        with pytest.raises(ValueError, match="fixed motor queue"):
            lat.constrained(src, bad)


def test_margin_player_rejects_wrong_pause_and_misaligned_samples():
    pytest.importorskip("mujoco", minversion="3.10")
    from g1_margin_review import sample_times

    c = dict(
        first=4,
        stop=10,
        stride=3,
        hold=5,
        focus=5,
        mode="ring",
        frames=[[2, 1], [5, 4], [8, 1]],
    )
    assert sample_times(c, 4, 9) == [[4, 2], [5, 5], [9, 8]]
    for field, v in [
        ("stride", 2),
        ("hold", 8),
        ("stop", 8),
        ("focus", 6),
        ("first", 0),
        ("mode", "wide"),
    ]:
        with pytest.raises(ValueError):
            sample_times({**c, field: v}, 4, 9)


def test_margin_reuse_requires_all_four_outputs_to_be_exact():
    pytest.importorskip("mujoco", minversion="3.10")
    from compare_g1_fine_margin import unchanged

    class Stub:
        def __init__(self, diff=None):
            self.diff = diff

        def check(self, x, tick, n):
            assert x.shape == (n,)
            return np.array([np.nextafter(0.0, 1.0) if self.diff == tick else 0.0])

        def support_action(self, x):
            return self.check(x, 1, grip.PREPARED_SUPPORT.width)

        def wrist_action(self, x):
            return self.check(x, 2, grip.WRIST.width)

        def early_action(self, x):
            return self.check(x, 3, grip.LIFT.width)

        def __call__(self, x):
            return self.check(x, 4, grip.WIDTH + 2)

    row = dict(target=np.ones(2), angles=np.zeros(grip.WIDTH))
    assert unchanged(Stub(), Stub(), row)
    for i in range(1, 5):
        assert not unchanged(Stub(), Stub(i), row)
