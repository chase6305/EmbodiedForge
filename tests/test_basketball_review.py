"""Validate selection, alignment and sensor events in paired 500 Hz replays."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def review(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import review_g1_trial

    return review_g1_trial


def test_fingertip_section_and_release_event(review):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    pytest.importorskip("PIL")
    from render_g1_fingertip_fit import R, impact_point, local_patch, section

    from embodiedforge.basketball.hand_geometry import PATCHES

    face = np.array([[[-1, -1, 0], [1, -1, 0], [0, 1, 0]]], dtype=float) * 0.01
    for gap in (0.04, -0.12):
        for u in (0, 0.5):
            value, center, lines = section(
                face, np.array([0, 0, (R + gap) / 1000]), np.array([u, 0, -2.5]) / 1000
            )
            assert value == pytest.approx(gap, abs=1e-10)
            np.testing.assert_allclose(center, [u, -2.5], atol=1e-10)
            assert lines.shape == (1, 2, 2)
            assert np.min(lines[..., 0]) < 0 < np.max(lines[..., 0])
            np.testing.assert_allclose(lines[..., 1], 0, atol=1e-10)
    close = face + [0.015, 0, 0.003]
    ball = np.array([0, 0, (R + 0.05) / 1000])
    tip = np.array([0, 0, -0.002])
    region = local_patch(np.vstack((face, close)), ball, tip)
    np.testing.assert_allclose(region, face)
    assert section(region, ball, tip)[0] == pytest.approx(0.05)
    assert section(np.vstack((face, close)), ball, tip)[0] < 0
    with pytest.raises(ValueError, match="No visual triangles"):
        local_patch(close, ball, tip)
    shot = SimpleNamespace(hand_patch_loads_n=np.zeros((6, 2, len(PATCHES))))
    evidence = {
        "left": dict(max_signed_gap_mm=-0.11, max_gap_tick=3),
        "right": dict(max_signed_gap_mm=0.05, max_gap_tick=4),
    }
    with pytest.raises(ValueError, match="separated"):
        impact_point(shot, evidence)
    shot.hand_patch_loads_n[4, 1, list(PATCHES).index("index")] = 1
    assert impact_point(shot, evidence) == ("right", 4, "index")
    evidence["right"]["max_signed_gap_mm"] = -0.01
    with pytest.raises(ValueError, match="separated"):
        impact_point(shot, evidence)


def test_hand_phases_align_delayed_commands_and_exclude_unloaded_samples(review):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    from audit_g1_contact_phases import aggregate, phases

    from embodiedforge.basketball.grip_history import START
    from embodiedforge.basketball.motion import SETTLE

    gaps = np.full((START + 8, 2), np.nan)
    gaps[0, 0] = -4.1
    gaps[SETTLE + 2, 1] = -2.3
    gaps[SETTLE + 3, 1] = -1.4
    gaps[START + 2, 0] = 0.1
    gaps[START + 3, 0] = -0.5
    r = phases(gaps, 3, 7)
    assert r["initial"]["minimum"]["mm"] == -4.1
    assert r["settle"]["minimum"]["mm"] == -2.3
    assert r["lift"]["positive_gap_steps"] == 1
    assert r["throw"]["maximum"] == dict(tick=START + 3, index=7, side="left", mm=-0.5)
    gaps[START + 4, 1] = -1
    merged = aggregate([r, phases(gaps, 3, 8)])
    assert merged["throw"]["minimum"]["index"] == 8
    assert merged["throw"]["loaded_steps"] == 3
    assert sum(row["loaded_steps"] for row in merged.values()) == 11
    gaps[0, 0] = np.nan
    free = phases(gaps, 3, 9)
    assert "initial" not in free and free["settle"]["loaded_steps"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        phases(gaps, 10, 0)


def test_geometry_comparison_checks_both_paired_runs(review):
    from copy import deepcopy

    from compare_g1_hands import _join

    digits = {"right_peak_digit_n": 33.5}
    trial = {"delay": 7}
    row = {
        "trial": trial,
        "current": {"swish": True},
        "digits": {"current": digits},
        "hand_mesh": {"current": {"left": {"positive_gap_steps": 0}}},
    }
    check = {
        "trial": trial,
        "previous": row["current"],
        "current": {"motion_valid": True},
        "digits": {"previous": digits, "current": dict(digits)},
        "stance": {"release_margin_ms": 4},
    }
    assert _join(row, check) == (
        trial,
        check["current"],
        digits,
        row["hand_mesh"]["current"],
    )
    for field, key, value in (
        ("trial", "delay", 8),
        ("previous", "swish", False),
        ("digits", "previous", {}),
        ("digits", "current", {}),
        ("stance", "release_margin_ms", 0),
    ):
        broken = deepcopy(check)
        broken[field][key] = value
        with pytest.raises(ValueError, match="does not match"):
            _join(row, broken)


def test_precision_replay_preserves_ticks_and_actual_weights(
    review, monkeypatch, tmp_path
):
    pytest.importorskip("PIL")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from render_g1_progress import precision_timeline
    from train_g1_fingertips import highlights, pipeline

    ticks = list(precision_timeline())
    assert len(ticks) == 190 and ticks == sorted(ticks)
    assert ticks[0] == 0 and ticks[-1] == 940 and ticks.count(250) == 24
    assert set(ticks[49:73]) == {250} and ticks[164] == 940
    slow = list(precision_timeline(every_tick=True))
    assert len(slow) == 230 and slow == sorted(slow)
    assert set(range(190, 271)) <= set(slow) and slow.count(250) == 24
    names = (
        ["initial"]
        + ["drive-release"] * 4
        + ["drive-feedback"] * 3
        + ["drive-robust"] * 3
        + ["drive-residual"] * 8
        + ["drive-guide"] * 5
    )
    rows = [dict(stage=name, index=i) for i, name in enumerate(names)]
    assert highlights(dict(snapshots=rows)) == [0, 2, 4, 5, 10, 14, 18, 23]
    # Earlier convergence can give a shorter history. Never reference an absent step.
    assert highlights(dict(snapshots=rows[:-4])) == [0, 2, 4, 5, 10, 14, 18, 19]
    steps = dict(pipeline(tmp_path, balance=tmp_path / "base", videos=True))
    assert "aim" not in steps
    assert (
        steps["geometry"][steps["geometry"].index("--initial") + 1] == tmp_path / "base"
    )
    for key in (
        "pressure",
        "physical",
        "residual",
        "withdraw",
        "steady",
        "surface-export",
        "steady-export",
        "gradcheck",
    ):
        args = steps[key]
        assert args[args.index("--g1") + 1] == tmp_path / "surface/fit/court.xml"
    assert "--post-release" in steps["holdout"] and "--hand-mesh" in steps["holdout"]
    assert steps["clean"][-1] == "--clean"
    assert (
        steps["steady"][steps["steady"].index("--initial") + 1]
        == tmp_path / "surface/train"
    )


def test_free_shot_highlights_and_reproduction(review, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_fingertips import catch_highlights, command, pipeline

    stages = (
        ["initial"]
        + ["drive-feedback"] * 3
        + ["drive-robust"] * 3
        + ["drive-residual"] * 8
        + ["drive-guide"] * 6
        + ["drive-release"] * 6
        + ["drive-residual"] * 8
    )
    rows = [dict(index=i, stage=s) for i, s in enumerate(stages)]
    assert catch_highlights(dict(snapshots=rows)) == [0, 1, 6, 14, 20, 21, 26, 34]
    out = tmp_path / "shot with spaces"
    calls = list(pipeline(out, arm_effort=True, videos=True, workers=3))
    steps = dict(calls)
    assert len(steps) == len(calls)
    for stage in (
        "settle-feedback",
        "catch-calibrate",
        "ready-stance",
        "wrist-torque",
        "wrist-export",
        "aimed-fit",
        "arms-fit",
        "power-fit",
        "plant-fit",
        "plant-export",
    ):
        args = steps[stage]
        assert args[args.index("--g1") + 1] == out / "settle/fit/court.xml"
    assert "--post-release" in steps["ready-holdout"]
    assert "--post-release" not in steps["wrist-holdout"]
    assert "--wrist-updates" in steps["wrist-torque"]
    for branch in ("aimed-fit", "arms-fit"):
        call = steps[branch]
        assert call[call.index("--initial") + 1] == out / "wrist/train"
    assert "--arm-effort-updates" in steps["arms-fit"]
    assert steps["power-holdout"][1:3] == [out / "aimed/deploy", out / "power/deploy"]
    assert "--torque-scale" in steps["power-reduced-fast"]
    assert "--post-release" not in steps["power-reduced-fast"]
    for name in ("power-blind-fast", "power-blind-slow"):
        assert steps[name][steps[name].index("--torque-scale") + 1] == 0.9
    assert steps["power-effort"][1:] == [
        out / "power",
        out / "aimed",
        out / "power/effort",
        "--paired",
    ]
    grid = command("power-grid", steps["power-grid"], out, True)
    assert list(map(int, grid[-8:])) == [0, 1, 2, 6, 7, 8, 12, 16]
    assert "power-inspect" not in steps
    assert "power-section" in steps and "balance-padmatch" in steps
    assert "--patch-rays" in steps["power-phases"]
    assert "--patches" in steps["power-patches"]
    assert (
        steps["plant-fit"][steps["plant-fit"].index("--initial") + 1]
        == out / "power/train"
    )
    for stage in ("recheck", "holdout", "reduced", "slow", "fast"):
        assert "--post-release" in steps[f"plant-{stage}"]
    assert "--training" in steps["plant-feet"]
    assert "--patch-rays" in steps["plant-phases"]
    assert command("plant-feet", steps["plant-feet"], out, True)[-1] == "636"
    assert "plant-support" not in steps
    (out / "notices").mkdir(parents=True)
    extra = dict(pipeline(out, arm_effort=True, videos=True))
    assert "power-inspect" in extra and "plant-support" in extra
    assert not dict(pipeline(out, free_start=True)).get("wrist-torque")
    for name, args in calls:
        flags = command(name, args, out, True)
        assert flags
        if "--threads" in flags:
            assert 0 < int(flags[flags.index("--threads") + 1]) <= 3
    sample = out / "ready/holdout/pairs.jsonl"
    sample.parent.mkdir(parents=True)
    with sample.open("w") as f:
        for a, b in ((5, 9), (0, 6), (0, 0), (0, 7)):
            print(
                json.dumps(
                    dict(
                        previous=dict(foot_min_n=a),
                        current=dict(foot_min_n=b, motion_valid=True),
                    )
                ),
                file=f,
            )
    assert command("ready-feet", steps["ready-feet"], out, False)[-2:] == ["1", "3"]
    pair = out / "plant/recheck/pairs.jsonl"
    pair.parent.mkdir(parents=True)
    pair.write_bytes(sample.read_bytes())
    for step in ("plant-feet", "plant-support"):
        assert command(step, extra[step], out, False)[-2:] == ["--indices", "1"]
    pair.write_text("")
    assert command("plant-feet", steps["plant-feet"], out, False) is None
    sample.write_text("")
    assert command("ready-feet", steps["ready-feet"], out, False) is None


def test_direct_contact_comparison_hash_and_alignment(review, tmp_path):
    from compare_g1_hands import compare

    hands = dict(left=dict(loaded_steps=3, positive_gap_steps=0))
    for folder, seed in (("balance/padmatch", 1), ("power/matched", 2)):
        path = tmp_path / folder
        deploy = path.parent / "deploy"
        path.mkdir(parents=True)
        deploy.mkdir()
        actor = dict(hand_mesh=hands)
        for key, file in (("policy", "policy.onnx"), ("court", "court.xml")):
            blob = f"{key}{seed}".encode()
            (deploy / file).write_bytes(blob)
            actor[key + "_sha256"] = sha256(blob).hexdigest()
        row = dict(
            trial=dict(delay=1),
            current={"value": seed},
            hand_mesh={"current": hands},
            digits={"current": {}},
        )
        data = json.dumps(row).encode()
        (path / "pairs.jsonl").write_bytes(data)
        report = dict(
            trials=1,
            seed=5,
            court="arena",
            response=None,
            scale=1.0,
            mujoco="3.11",
            current=actor,
            pairs_sha256=sha256(data).hexdigest(),
        )
        (path / "summary.json").write_text(json.dumps(report))
    assert compare(tmp_path, tmp_path / "compare", patches=True) == 1
    result = json.loads((tmp_path / "compare/pairs.jsonl").read_text())
    assert (result["previous"]["value"], result["current"]["value"]) == (1, 2)
    row["trial"]["delay"] = 3
    data = json.dumps(row).encode()
    (path / "pairs.jsonl").write_bytes(data)
    with pytest.raises(ValueError, match="arena log"):
        compare(tmp_path, tmp_path / "bad", patches=True)
    report["pairs_sha256"] = sha256(data).hexdigest()
    (path / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="perturbation"):
        compare(tmp_path, tmp_path / "mismatch", patches=True)


def test_paired_effort_review_rejects_misaligned_inputs(review, tmp_path):
    pytest.importorskip("PIL")
    from render_g1_wrist import compare_drives, render
    from review_g1_session import pairs

    with pytest.raises(ValueError, match="fast or slow"):
        compare_drives(tmp_path, tmp_path, "random")
    with pytest.raises(ValueError, match="choose a case"):
        render(tmp_path, tmp_path, tmp_path, index=0, paired=True)
    folder = tmp_path / "reduced-fast"
    folder.mkdir()
    row = dict(
        trial=dict(spot=dict(distance=3.14), dynamics=dict(torque_scale=0.9)), digits={}
    )
    stats = dict(valid_swishes=1, digits={})
    report = dict(trials=1)
    for key, actor, ms in [("previous", "aimed", 16), ("current", "power", 0)]:
        row["digits"][key] = dict(right_peak_digit_n=24, last_60_pair_ms=56)
        row[key] = dict(
            swish=True,
            motion_valid=True,
            radial_cm=0.6,
            foot_min_n=20,
            longest_saturation_ms=ms,
        )
        stats["digits"] = {
            k: dict(mean=v, min=v, max=v) for k, v in row["digits"][key].items()
        }
        report[key] = dict(
            stats, policy_sha256=actor, shots_with_saturation=int(ms > 0)
        )
    log = folder / "pairs.jsonl"
    log.write_text(json.dumps(row) + "\n")
    report["pairs_sha256"] = sha256(log.read_bytes()).hexdigest()
    summary = folder / "summary.json"
    summary.write_text(json.dumps(report))
    args = folder, dict(aimed="aimed", power="power"), "aimed", "power"
    assert pairs(*args)[0][11:] == [1, 0]
    report["current"]["shots_with_saturation"] = 1
    summary.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="saturation count"):
        pairs(*args)


def test_closeup_timing_and_measured_torque(review):
    pytest.importorskip("PIL")
    from render_g1_contact_shapes import sequence
    from render_g1_wrist import END, START, timeline

    from embodiedforge.basketball.replay import actuator_demand

    for onsets in ([13, 12], [12, 13], [12, 12], [1, 1], [12, 59]):
        shots = sequence(222, 265, onsets)
        assert [i for c in shots for i in range(c.start, c.end + 1)] == list(range(285))
        assert next(c.start for c in shots if c.label == "双手接球") == max(onsets)
    with pytest.raises(ValueError, match="free ball"):
        sequence(222, 265, [0, 13])
    train = list(timeline(234, [234, 261, 235]))
    assert train[1][2][-1] == 234 and train[1][3] > 0
    for i, peak in enumerate([234, 261, 235]):
        close, follow = (s for s in train if s[1] == i)
        assert close[2][-1] == peak and close[3] > 0
        assert [*close[2], *follow[2]] == list(range(START, END + 1))
    with pytest.raises(ValueError, match="Invalid peak"):
        list(timeline(234, [END + 1]))
    # The plotted value is the absolute value of a signed request before clipping.
    model = SimpleNamespace(
        actuator_gainprm=np.ones((29, 1)) * 4, actuator_biasprm=np.zeros((29, 3))
    )
    model.actuator_biasprm[:, 2] = -0.1
    states = np.zeros((3, 84))
    states[0, 35] = 1.1
    states[0, 77] = 3
    request = actuator_demand(model, states, np.zeros((2, 29)))
    assert request[0, 28] == pytest.approx(-4.7)
    assert np.count_nonzero(request) == 1


def test_transfer_captions_follow_loaded_fingers_each_frame(review):
    pytest.importorskip("PIL")
    from render_g1_contact_shapes import (
        ACTIVE,
        contact_sequence,
        contact_timeline,
        load_caption,
        title,
    )

    from embodiedforge.basketball.hand_geometry import REGIONS
    from embodiedforge.basketball.scene import DT

    force = np.zeros((290, 2, len(REGIONS)))
    force[13:243, 0, REGIONS.index("index")] = 1.0
    force[15:267, 1, REGIONS.index("middle")] = 16.34
    force[193:195, 1, REGIONS.index("index")] = [0.34, ACTIVE]
    clip = SimpleNamespace(
        free_start=True,
        hand_region_loads_n=force[None],
        shots=[
            dict(
                hands=dict(
                    left=dict(last_load_s=243 * DT), right=dict(last_load_s=267 * DT)
                )
            )
        ],
    )
    cuts = contact_sequence(clip, 0, transfer=True)
    old = contact_sequence(clip, 0, transfer=True, measured=False)
    assert contact_timeline(cuts)[1:] == contact_timeline(old)[1:]
    piece = next(s for s in cuts if s.end == 194)
    assert piece.label == "右手中指承力"
    assert title(piece, 193, force) == "右手食指、中指承力"
    assert title(piece, 194, force) == piece.label
    assert "≤" in load_caption(np.zeros(6))
    for x in (np.zeros(5), np.full(6, np.nan), np.full(6, -1.0)):
        with pytest.raises(ValueError):
            load_caption(x)


@pytest.mark.parametrize("guide", [183, 222, 243, 247, 249])
def test_entry_shape_holds_preserve_every_contact_step(review, guide):
    pytest.importorskip("PIL")
    from render_g1_contact_shapes import contact_timeline, sequence
    from review_g1_shot import chapters

    cuts = sequence(guide, 267, [13, 12], transfer=True)
    timeline, starts, count = contact_timeline(cuts)
    assert len(starts) == 287
    assert count == len(starts) + sum(c.hold for c in cuts)
    assert [i for c in cuts for i in range(c.start, c.end + 1)] == list(range(287))
    if guide == 243:
        assert [c.end for c in cuts if c.view == "right" and c.end < guide] == [
            190,
            194,
            200,
            213,
            217,
            228,
        ]
    marks = chapters(dict(chapters=timeline, fps=50, dt=0.002), "near/entry/shapes")
    assert marks == [
        [(starts[c.end] + 1) / 50, f"{c.label} · {2 * c.end} ms"]
        for c in cuts
        if c.hold
    ]
    for cut, row in zip(cuts, timeline, strict=True):
        assert row["start_frame"] == starts[cut.start]
        assert starts[cut.end] - starts[cut.start] == cut.end - cut.start
        assert (starts + [count])[cut.end + 1] == starts[cut.end] + 1 + cut.hold
    with pytest.raises(ValueError, match="continuous"):
        contact_timeline(cuts[1:])


def test_late_completion_is_separate_from_the_release_window(review):
    from review_g1_3d import late_tick

    from embodiedforge.basketball.scene import BALL_RADIUS, RIM_HEIGHT

    path = np.zeros((9, 3))
    path[:, 2] = RIM_HEIGHT + np.array(
        [0.4, 0.1, -0.01, 0.08, 0.04, -0.02, -0.3, -1, -2]
    )
    # The first dip rebounds. The second clears the entire ball at step 6.
    assert late_tick(path, 0, 2) == late_tick(path, 0, 5) == 6
    with pytest.raises(ValueError, match="standard cutoff"):
        late_tick(path, 0, 6)
    path[:, 0] = 1.0
    assert late_tick(path, 0, 2) is None
    path[3, 2] = BALL_RADIUS
    path[4:, 0] = 0.0
    path[4, 2] = RIM_HEIGHT + 0.4
    assert late_tick(path, 0, 2) is None


def test_diagnostic_requires_matching_measurement_timing(review):
    from review_g1_diagnostic import _trial

    cfg = dict(
        camera_hz=30,
        plant="ball",
        delay_ticks=4,
        seed=123,
        index=17,
        encoder_mrad=0.8,
        camera_mm=2,
        yaw_band_deg=[3, 4],
        phase_ticks=7,
        latency_ticks=6,
        cut_tick=99,
        loss=0.1,
    )
    selection = dict(distance_band_m=[2, 3.2], yaw_band_deg=[0, 5])
    policy = SimpleNamespace(court_xml=lambda **kwargs: "<mujoco/>")
    row = dict(phase_ticks=7, delay_ticks=4)
    pair = dict(settings=cfg, previous=row)
    index, meta, rows = _trial(pair, selection, policy, "report", "previous")
    assert index == 17 and rows["30hz"]["feedback"] == "30hz"
    assert meta["camera_cut_tick"] == 99 and meta["yaw_band_deg"] == [3, 4]
    assert meta["distance_band_m"] == [2, 3.2]
    assert "feedback" not in row
    row["phase_ticks"] = 6
    with pytest.raises(ValueError, match="timing"):
        _trial(pair, selection, policy, "report", "previous")


def test_selected_spots_share_the_same_track_order(review):
    from review_g1_3d import SPOTS, _spot_indices

    assert _spot_indices(None) == list(range(len(SPOTS)))
    assert _spot_indices(["R-Elbow", "L-Baseline", "Top-Key-L"]) == [5, 0, 11]
    for bad in ([], ["unknown"], ["R-Elbow", "R-Elbow"]):
        with pytest.raises(ValueError):
            _spot_indices(bad)


def test_stream_comparison_rejects_changed_conditions_or_duplicate_rows(review):
    from compare_g1_stream import _pair

    a = {"key": ("stream-0001", "30hz"), "start": (2.8, 30, 10)}
    b = {**a, "key": ("stream-0001", "joints")}
    assert _pair([a, b], [b, a]) == [(a, a), (b, b)]
    for bad in ([b, b], [a], [a, {**b, "start": (2.8, 30, 9)}]):
        with pytest.raises(ValueError):
            _pair([a, b], bad)


def audit(path, *, change=None, **options):
    """Column values sufficient to check provenance before running physics."""
    path.mkdir(exist_ok=True)
    rates = options.get("camera_rates_hz", [60])
    phases = {
        f"{hz}hz": np.random.default_rng(901).integers((500 + hz - 1) // hz, size=2)
        for hz in rates
    }
    modes = [*phases, "joints"]
    rows = [
        dict(
            feedback=mode,
            name=f"stream-{i:04d}",
            distance=2.9 + i / 10,
            angle=-20,
            aim_error=4.2,
            offset_m=[0.001, -0.002, 0.0],
            bearing_error_deg=0.11,
            range_error_m=0.02,
            phase_ticks=int(phases[mode][i]) if mode in phases else None,
            delay_ticks=i,
            made=True,
            motion_valid=True,
            stable_return=True,
            swish=True,
        )
        for mode in modes
        for i in (0, 1)
    ]
    if change:
        change(rows)
    shots = "".join(json.dumps(row) + "\n" for row in rows).encode()
    scores = json.dumps(
        {k: dict(shots=2, made=2, valid_swishes=2, stable_returns=2) for k in modes}
    ).encode()
    (path / "shots.jsonl").write_bytes(shots)
    (path / "summary.json").write_bytes(scores)
    meta = dict(
        seed=901,
        trials=2,
        settle=True,
        status="complete",
        sweep_delay=True,
        manifest_sha256="manifest",
        world_sha256="court",
        encoder_sigma_mrad=0.8,
        encoder_bias_std_mrad=0.2,
        return_test={"hold_ticks": 1350},
        run_contract={"operation": "audit-stream"},
        shots_sha256=sha256(shots).hexdigest(),
        summary_sha256=sha256(scores).hexdigest(),
    )
    (path / "run.json").write_text(json.dumps(meta | options))
    return path


def test_select_in_request_order_and_load_once(review, tmp_path, monkeypatch):
    first, other = audit(tmp_path / "a"), audit(tmp_path / "b")
    calls = []
    read = review.read_audit

    def logged(path, *args):
        calls.append(path)
        return read(path, *args)

    monkeypatch.setattr(review, "read_audit", logged)
    trials = review._trials([(first, 1), (other, 0), (first, 0)], "manifest", 60)
    assert [row[0] for row in trials] == [1, 0, 0]
    assert calls == [first, other]
    assert trials[0][1]["camera_latency_ticks"] == 6
    assert trials[0][2]["joints"]["distance"] == 3
    assert review._paired_trials(trials, [other], "manifest", 60) == trials
    assert calls == [first, other, other]
    assert review._paired_trials(trials, [other], "manifest", 60, camera=True) == trials
    audit(other, camera_cut_tick=99)
    with pytest.raises(ValueError, match="camera_cut_tick"):
        review._paired_trials(trials, [other], "manifest", 60, camera=True)
    audit(other, world_sha256="another-court")
    with pytest.raises(ValueError, match="world_sha256"):
        review._paired_trials(trials, [other], "manifest", 60)
    with pytest.raises(ValueError, match="unavailable"):
        review._trials([(first, 0), (first, -1)], "manifest", 60)
    with pytest.raises(ValueError, match="unavailable"):
        review._trials([(first, 0)], "manifest", 30)


def test_verify_both_camera_phases(review, tmp_path):
    pair = audit(tmp_path, camera_rates_hz=[30, 60])
    requests = [(pair, 1)]
    runs = review._trials(requests, "manifest", 30, second_rate=60)
    assert set(runs[0][2]) == {"joints", "30hz", "60hz"}
    with pytest.raises(ValueError, match="distinct"):
        review._trials(requests, "manifest", 60, second_rate=60)
    with pytest.raises(ValueError, match="unavailable"):
        review._trials(requests, "manifest", 60, second_rate=100)

    def alter_second(rows):
        rows[3]["phase_ticks"] = (rows[3]["phase_ticks"] + 1) % 9

    audit(tmp_path, camera_rates_hz=[30, 60], change=alter_second)
    with pytest.raises(ValueError, match="Camera phase"):
        review._trials(requests, "manifest", 30, second_rate=60)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda r: r[2].update(delay_ticks=1), "Motor delay"),
        (lambda r: r[2].update(aim_error=-4.2), "Different starts"),
        (lambda r: r[2].update(offset_m=[0.002, -0.002, 0.0]), "Different starts"),
        (lambda r: r[1].update(name="stream-0000"), "duplicate"),
        (lambda r: r.pop(), "Missing"),
        (lambda r: r[0].update(phase_ticks=25), "Camera phase"),
        (lambda r: r[3].update(stable_return=False), "totals"),
    ],
)
def test_reject_inconsistent_metadata_even_for_unselected_rows(
    review, tmp_path, change, error
):
    path = audit(tmp_path, change=change)
    with pytest.raises(ValueError, match=error):
        review._trials([(path, 0)], "manifest", 60)


def test_require_complete_unmodified_logs(review, tmp_path):
    for key in ("summary.json", "shots.jsonl"):
        audit(tmp_path)
        with (tmp_path / key).open("ab") as out:
            out.write(b" ")
        with pytest.raises(ValueError, match="intact"):
            review._trials([(tmp_path, 0)], "manifest", 60)
    audit(tmp_path, camera_rates_hz=[60, 60])
    with pytest.raises(ValueError, match="rates"):
        review._trials([(tmp_path, 0)], "manifest", 60)
    audit(tmp_path, settle=False)
    with pytest.raises(ValueError, match="intact"):
        review._trials([(tmp_path, 0)], "manifest", 60)


def test_camera_cut_and_detected_loss_have_separate_clocks(review):
    captures = np.array([43, 60, 76, 93])
    actor = SimpleNamespace(
        camera_filter=lambda p: SimpleNamespace(late=SimpleNamespace(ticks=captures))
    )
    result = dict(
        phase_ticks=9, received=3, missing_camera_packets=1, encoder_fallback_tick=113
    )
    meta = dict(camera_latency_ticks=20, camera_cut_tick=99)
    tape = dict(delivery_ticks=np.array([63, 80, 96]))
    events = review._camera_events(actor, tape, result, 30, meta)
    assert events["cut"] == 99 and events["fallback"] == 113
    assert events["missing"] == [113] and events["latency"] == 20
    for ticks in ([63, 80, 80], [80, 63, 96], [63, 80, 95]):
        with pytest.raises(ValueError, match="Packet times"):
            review._camera_events(
                actor, dict(delivery_ticks=np.array(ticks)), result, 30, meta
            )


def test_preserve_discrete_events_in_checked_replay(review):
    row = dict(feedback="60hz", made=True, nested={"measurements": [1.0, 2, None]})
    review._check_row(
        row, dict(made=True, nested={"measurements": [1 + 5.0e-9, 2, None]})
    )
    for altered in [
        dict(made=1),
        dict(made=False),
        dict(nested={"measurements": [1.0000001, 2, None]}),
        dict(nested={"measurements": [1.0, 2.0, None]}),
        dict(nested={"measurements": [1.0, 2]}),
    ]:
        with pytest.raises(ValueError, match="Regenerated trial"):
            review._check_row(row, row | altered)


def test_signed_target_and_next_random_draws_unchanged(review):
    from audit_g1_stream import sample_spot

    def draw(sign):
        rng = np.random.default_rng([143, 71])
        spot = sample_spot(rng, 71, (4.0, 5.0), (3.12, 3.22), sign)
        return spot, rng.random(20)

    positive, a = draw("positive")
    negative, b = draw("negative")
    assert positive.distance == negative.distance and positive.angle == negative.angle
    assert 4 <= positive.aim_error == -negative.aim_error <= 5
    np.testing.assert_array_equal(a, b)


def test_elevation_time_window_does_not_impute_unobserved_turns(review):
    from audit_g1_wrist import _summary, follow_through

    coordinates = np.column_stack(
        (np.arange(80, -46, -1), np.arange(54, -72, -1), np.full(126, 55.0))
    )
    row = follow_through(coordinates)
    assert row["finger_below_ms"] == 162
    assert row["contact_below_ms"] == 110
    assert row["finger_120_deg"] == 20 and row["contact_120_deg"] == -6
    assert not row["returned_above"] and row["largest_20ms_drop_deg"] == 10
    coordinates[-1, 0] = 0
    assert follow_through(coordinates)["returned_above"]
    coordinates[:, 0] = 4
    held = follow_through(coordinates)
    assert held["finger_below_ms"] is None and held["largest_20ms_drop_deg"] == 0
    stats = _summary({"early": row, "held": held})
    assert stats["finger_axis"]["median_ms"] == 162
    assert stats["finger_axis"]["not_observed"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        follow_through(coordinates[:-1])
    coordinates[33, 1] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        follow_through(coordinates)


def test_tip_probe_measures_deployed_radius_and_unloaded_occlusion(review, monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    import mujoco as mj
    from review_g1_contact import TipProbe

    from embodiedforge.basketball.hand_geometry import TIPS, contact_name
    from embodiedforge.basketball.scene import BALL_RADIUS, SIDES

    def model(radius):
        probes = "".join(
            f'<geom name="{contact_name(side, tip)}" type="sphere" size="{radius}"/>'
            for side in SIDES
            for tip in TIPS
        )
        return mj.MjModel.from_xml_string(
            '<mujoco><asset><mesh name="tip" scale=".002 .002 .002" '
            'vertex="-1 -1 -1 -1 -1 1 -1 1 -1 -1 1 1 1 -1 -1 1 -1 1 1 1 -1 1 1 1"/>'
            '</asset><worldbody><geom name="hand" type="mesh" mesh="tip"/>'
            f'{probes}<geom name="ball" size="{BALL_RADIUS}" pos=".121 0 0"/>'
            "</worldbody></mujoco>"
        )

    visual, deployed = model(0.0025), model(0.0015)
    data = mj.MjData(visual)
    mj.mj_fwdPosition(visual, data)
    mesh = SimpleNamespace(
        model=visual,
        data=data,
        ball=visual.geom("ball").id,
        meshes=[SimpleNamespace(geom=visual.geom("hand").id)] * 2,
    )
    forces = np.zeros((3, 2, len(TIPS)))
    forces[0, 0, 0] = 5
    probe = TipProbe(mesh, deployed, forces)
    probe(0)
    data.geom_xpos[mesh.ball, 0] += 0.003
    probe(1)
    with pytest.raises(ArithmeticError, match="Incomplete"):
        probe.report()
    monkeypatch.setattr(mj, "mj_rayMesh", lambda *args: -1)
    probe(2)
    info = probe.report()
    np.testing.assert_allclose(
        probe.samples[:, 0, 0], [[-1, -0.5, 1], [2, 2.5, 1], [0, 2.5, 0]], atol=1e-5
    )
    assert info["left"]["middle"]["max_gap_tick"] == 0
    assert info["left"]["middle"]["occluded_samples"] == 1
    assert info["left"]["middle"]["positive_loaded_samples"] == 0
    assert "max_gap_tick" not in info["right"]["middle"]
    with pytest.raises(ValueError, match="Ambiguous ray"):
        probe(0)


def test_firmness_readings_reject_joined_holds_and_wrong_motor_time(review, tmp_path):
    from g1_finger_loads import LIFT
    from review_g1_shot import verify_firmness

    from embodiedforge.basketball.finger_loads import sustained

    forces = np.zeros((LIFT.stop - LIFT.start, 2, 3))
    forces[10:120] = 1
    forces[50:55, 0, 0] = 0.5
    tips = {k: float(v) for k, v in sustained(forces.min((1, 2))).items()}
    tips["outside_tip_samples"] = 0
    row = dict(
        trial={"delay": 7}, lift={k: {"tips": tips} for k in ("previous", "current")}
    )
    grid = tmp_path / "support_grid"
    grid.mkdir()
    (grid / "pairs.jsonl").write_text(json.dumps(row) + "\n")
    reading = dict(
        threshold_n=0.5,
        tips=tips,
        hold_ticks=[LIFT.start + 55, LIFT.start + 120],
        both=dict(six_ms=210, longest_ms=130),
        loads_n=forces.tolist(),
        tip_n=0.5,
        force_n=forces[52].tolist(),
    )
    entry = dict(
        index=0,
        trial=row["trial"],
        hand="left",
        digit="index",
        focus_tick=LIFT.start + 52,
        physics_tick=LIFT.start + 59,
        threshold_n=0.5,
        previous=reading,
        current=reading,
    )
    run = dict(dt=0.002, report="support_grid", chapters=[entry])
    verify_firmness(tmp_path, run)
    reading["both"]["longest_ms"] = 210
    with pytest.raises(ValueError, match="intervals"):
        verify_firmness(tmp_path, run)
    reading["both"]["longest_ms"] = 130
    entry["physics_tick"] = entry["focus_tick"]
    with pytest.raises(ValueError, match="alignment"):
        verify_firmness(tmp_path, run)


def test_link_charts_only_to_matching_3d_frames(review, tmp_path):
    from review_g1_shot import hand_viewer

    from embodiedforge.basketball.motion import CUP_END
    from embodiedforge.basketball.scene import DT

    arena, viewer = tmp_path / "arena", tmp_path / "inspect"
    arena.mkdir()
    viewer.mkdir()
    manifest = {"policy_sha256": "trained"}
    assert hand_viewer(tmp_path, manifest) is None
    src, html = b"same 500 Hz replay", b"3D"
    recording = sha256(src).hexdigest()
    (arena / "replays.npz").write_bytes(src)
    (viewer / "index.html").write_bytes(html)
    (arena / "run.json").write_text(
        json.dumps({"recordings": {"policy": {"sha256": recording}}})
    )
    shots = [{"spot": "L-Elbow"}, {"spot": "R-Elbow"}]
    current = dict(manifest, recording_sha256=recording, shots=shots)
    data = dict(
        current=current,
        dt_s=DT,
        last_gap_tick=CUP_END,
        viewer_sha256=sha256(html).hexdigest(),
    )

    def link():
        (viewer / "gaps.json").write_text(json.dumps(data))
        return hand_viewer(tmp_path, manifest)

    assert link() is None
    for shot in shots:
        shot["palms"] = {"left": {}, "right": {}}
    assert link() == dict(spots=["L-Elbow", "R-Elbow"], end=CUP_END, step=2)
    html = b'<button id="sectionView"></button>'
    (viewer / "index.html").write_bytes(html)
    data["viewer_sha256"] = sha256(html).hexdigest()
    assert link()["section"] is True
    for container, key, value in (
        (current, "policy_sha256", "other"),
        (data, "dt_s", DT * 2),
        (data, "last_gap_tick", CUP_END + 1),
        (shots[1], "spot", "L-Elbow"),
    ):
        old = container[key]
        container[key] = value
        with pytest.raises(ValueError, match="disagree"):
            link()
        container[key] = old
    (arena / "replays.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="replays.npz"):
        link()


def test_recovery_clip_checks_shot_weights_and_command_clock(review, tmp_path):
    from copy import deepcopy

    from review_g1_shot import chapters, verify_recovery

    def store(name, value):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        raw = value if isinstance(value, bytes) else json.dumps(value).encode()
        p.write_bytes(raw)
        return sha256(raw).hexdigest()

    manifest = dict(policy_sha256="new", checkpoint_sha256="checkpoint")
    foot = dict(
        measurements_sha256=store("train/foot-load.npz", b"pitch"),
        initial_sha256=store("train/before-stance.json", b"prior"),
        before=dict(launches=6144, unloaded=6),
        after=dict(unloaded=0),
        history=[dict(step=0), dict(step=1)],
    )
    train = store(
        "train/run.json", dict(foot_load=foot, checkpoint_sha256="checkpoint")
    )
    audit = dict(release_margin_ms=10.0)
    row = dict(
        trial=dict(delay=4),
        previous=dict(foot_min_n=0.0),
        current=dict(foot_min_n=14.0),
        stance=audit,
    )
    pairs = store("stance/pairs.jsonl", row)
    group = store(
        "stance/summary.json",
        dict(
            trials=1,
            stance=dict(verified=1),
            current=manifest,
            previous=dict(policy_sha256="old"),
            pairs_sha256=pairs,
        ),
    )
    first = dict(
        step=1,
        start_frame=0,
        focus_frame=36,
        end_frame=106,
        index=0,
        event=291,
        audit=audit,
        before_n=[0.0, 32.51],
        after_n=[42.0, 30.01],
        min_n=14.01,
    )
    last = dict(
        first,
        step=None,
        start_frame=106,
        focus_frame=205,
        end_frame=481,
        before_n=[0.0, 32.50],
        after_n=[42.0, 30.0],
        min_n=14.0,
    )
    run = dict(
        kind="g1-foot-load-film",
        fps=50,
        dt=0.002,
        trial=row["trial"],
        chapters=[first, last],
        frames=481,
        training_sha256=train,
        summary_sha256=group,
        pairs_sha256=pairs,
        previous_sha256="old",
    )
    result = verify_recovery(tmp_path, run, manifest)
    assert result["ms"] == 582 and result["after"] == [42.0, 30.0]
    assert chapters(run, "recovery") == [[0.72, "更新 1"], [4.1, "部署复测"]]
    for key, value in (
        ("index", 1),
        ("event", 292),
        ("step", 2),
        ("focus_frame", 206),
        ("before_n", [1.0, 32.5]),
        ("min_n", 14.1),
        ("after_n", [41.7, 30.0]),
    ):
        bad = deepcopy(run)
        bad["chapters"][-1][key] = value
        with pytest.raises(ValueError):
            verify_recovery(tmp_path, bad, manifest)
    with pytest.raises(ValueError, match="Unrecognized"):
        verify_recovery(tmp_path, dict(run, report="../other"), manifest)
    (tmp_path / "stance").rename(tmp_path / "stance_extreme")
    run["report"] = "stance_extreme"
    assert verify_recovery(tmp_path, run, manifest) == dict(
        result, group="stance_extreme"
    )
    store("train/foot-load.npz", b"replaced")
    with pytest.raises(ValueError, match="foot-load.npz"):
        verify_recovery(tmp_path, run, manifest)


def test_ball_centre_rays_reach_both_hands_and_respect_orientation(review):
    pytest.importorskip("PIL")
    from render_g1_inside import basis, project, rays

    origin = np.array([0.33, -0.22, 1.77])
    fingers = np.array(
        [
            [0.12, 0.034, 0.03],
            [0.13, 0.013, 0.031],
            [0.12, -0.012, 0.02],
            [0.14, -0.037, 0.012],
            [0.15, 0.061, -0.058],
        ]
    )
    for side, sign in (("left", -1), ("right", 1)):
        offset = fingers * [1, sign, 1]
        points = origin + offset
        camera = basis(points, origin, side)
        np.testing.assert_allclose(camera @ camera.T, np.eye(3), atol=1e-14)
        xy = project(points, origin, camera)
        assert np.sign(xy[0, 0] - xy[3, 0]) == sign
        np.testing.assert_allclose(
            rays(xy, camera),
            offset / np.linalg.norm(offset, axis=1, keepdims=True),
            atol=2e-14,
        )
        with pytest.raises(ValueError, match="behind"):
            project(2 * origin - points, origin, camera)
    with pytest.raises(ValueError, match="Indeterminate"):
        basis(np.repeat(origin[None], 5, axis=0), origin, "left")


def test_inside_film_verifies_finger_force_visibility_and_timing(review, tmp_path):
    from g1_finger_loads import tip_events
    from review_g1_shot import inside_chart

    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.scene import DT, SIDES

    loads = np.zeros((54, 2, 5))
    loads[2:27, 0, 4] = 0.7
    loads[4:24, :, :3] = 0.54
    loads[5:7, 1, 0] = 0.1
    loads[11:15, 0, 1] = 0.100000001
    loads[11:15, 1, 2] = 0.1
    loads[20, :, :3] = 2
    loads[24:38, 1, :2] = 0.81
    loads[38:40, 1, 0] = 0.36
    events, stop = tip_events(loads)
    assert stop == 53
    assert [k for k, title in events.items() if "中断" in title or "恢复" in title] == [
        11,
        15,
    ]
    assert events[37] == "右手双指最后承力"
    assert events[40] == "指尖卸力"
    with pytest.raises(ValueError, match="six-fingertip"):
        tip_events(np.zeros_like(loads))
    bad = loads.copy()
    bad[42, 0, 1] = 1
    with pytest.raises(ValueError, match="order"):
        tip_events(bad)
    for folder in ("arena", "inside", "points"):
        (tmp_path / folder).mkdir()
    name = SPOTS[5].name
    parts = ["index", "middle", "ring", "little", "thumb"]
    replay = tmp_path / "arena/replays.npz"
    replay.write_bytes(b"recording")
    digest = sha256(replay.read_bytes()).hexdigest()
    (replay.parent / "run.json").write_text(
        json.dumps(dict(policy_sha256="p", recordings={"policy": {"sha256": digest}}))
    )
    points = tmp_path / "points/points.csv"
    points.write_text(
        "shot,time_ms,side,part,force_n\n"
        + "".join(
            f"{name},{2 * k},{SIDES[side]},{parts[part]},{loads[k, side, part]}\n"
            for k, side, part in np.argwhere(loads > 0)
        )
    )
    force = loads[:stop].copy()
    gaps = np.where(force > 0, -0.35, 3.0)
    mesh = gaps.copy()
    mesh[0, 1, 2] = np.nan
    hold = 5
    data = tmp_path / "inside/tips.npz"
    manifest = dict(policy_sha256="p")
    run = dict(
        kind="g1-ball-centre-film",
        name=name,
        spot=5,
        dt=DT,
        parts=parts,
        threshold_n=0.1,
        recording_sha256=digest,
        points_sha256=sha256(points.read_bytes()).hexdigest(),
        stop=stop,
        hold=hold,
        frames=stop + hold * len(events),
        chapters=[
            dict(tick=k, focus_frame=k + j * hold, title=title)
            for j, (k, title) in enumerate(events.items())
        ],
    )

    def save():
        np.savez(data, force_n=force, visible_mm=mesh, collision_mm=gaps)
        run["data_sha256"] = sha256(data.read_bytes()).hexdigest()

    save()
    result = inside_chart(tmp_path, run, manifest)
    assert result["data"][0][22] is None
    assert result["data"][11][3] > 0.1
    assert result["data"][39][15:18] == [0.36, -0.35, -0.35]
    assert result["ticks"] == list(events)
    for bad in (
        dict(hold=4),
        dict(frames=run["frames"] + 1),
        dict(parts=parts[::-1]),
        dict(spot=1),
    ):
        with pytest.raises(ValueError):
            inside_chart(tmp_path, {**run, **bad}, manifest)
    for array, value in ((force, 0.355), (mesh, np.nan), (gaps, 0.003)):
        prior = array[39, 1, 0]
        array[39, 1, 0] = value
        save()
        with pytest.raises(ValueError, match="measurements"):
            inside_chart(tmp_path, run, manifest)
        array[39, 1, 0] = prior
    save()
    data.write_bytes(b"different")
    with pytest.raises(ValueError):
        inside_chart(tmp_path, run, manifest)


def test_tip_intervals_exclude_guide_patches_and_shift_with_motor_delay(review):
    from g1_finger_loads import LIFT, SUPPORT, tip_intervals

    from embodiedforge.basketball.hand_geometry import PATCHES

    active = [list(PATCHES).index(k) for k in SUPPORT]
    for delay in (0, 4, 7, 10):
        values = np.zeros((LIFT.stop + delay, 2, len(PATCHES)))
        values[delay:, :, active] = 1.0
        values[delay + 51 : delay + 55, 0, active[0]] = 0.1
        values[delay + 90, 1, active[2]] = 0
        values[delay + 105 : delay + 132, 1, active[1]] = 0.100001
        for i in set(range(len(PATCHES))) - set(active):
            values[:, :, i] = 30.0
        assert tip_intervals(values, delay) == [[30, 51], [55, 90], [91, 165]]
        with pytest.raises(ValueError, match="pressure"):
            tip_intervals(values[:-1], delay)
        values[:, :, active] = 0.1
        assert tip_intervals(values, delay) == []
        values[delay + 51, 1, active[0]] = np.nan
        with pytest.raises(ValueError, match="pressure"):
            tip_intervals(values, delay)
    with pytest.raises(ValueError, match="delayed"):
        tip_intervals(values, -1)


def test_review_counts_broken_holds_without_guessing_missing_times(review):
    from review_g1_shot import tip_continuity

    def event(runs):
        return dict(
            tips=dict(
                six_ms=2 * sum(b - a for a, b in runs),
                longest_ms=2 * max((b - a for a, b in runs), default=0),
            )
        )

    steady = [[32, 107]]
    interrupted = [[32, 38], [43, 118]]
    short = [[37, 111]]

    def row(old, new):
        return dict(
            lift=dict(previous=event(old), current=event(new)),
            tip_intervals=dict(previous=old, current=new),
        )

    entries = [
        row([], short),
        row(steady, interrupted),
        row(interrupted, steady),
        row(short, []),
        row(steady, steady),
    ]
    out = tip_continuity(entries, len(entries), intervals=True)
    assert out["new"]["absent"] == 1
    assert out["new"]["interrupted"] == 1
    assert out["new"]["continuous150"] == 2
    assert out["recovered"] == out["regressed"] == 1
    assert out["new"]["maxGap"] == 10
    assert out["new"]["after20"] == 0
    long_first = row(steady, [[32, 42], [45, 160]])
    assert tip_continuity([long_first], 1, intervals=True)["new"]["after20"] == 1
    assert out["new"]["active"][38 - 30] == 3
    assert out["new"]["active"][43 - 30] == 4
    archive = tip_continuity([dict(lift=e["lift"]) for e in entries], 5)
    assert archive["new"] == dict(absent=1, interrupted=1, continuous150=2)
    with pytest.raises(ValueError, match="Incomplete"):
        tip_continuity(entries, 9)
    for fault in (
        [[24, 99]],
        [[34, 166]],
        [[34, 44], [44, 45]],
        [[60, 60], [60, 62]],
        [[40.0, 115.0]],
    ):
        with pytest.raises(ValueError, match="interval"):
            tip_continuity([row(steady, fault)], 1, intervals=True)
    entries[1]["tip_intervals"]["current"] = [[32, 114]]
    with pytest.raises(ValueError, match="disagree"):
        tip_continuity(entries, 5, intervals=True)
    entries[1]["lift"]["current"]["tips"]["longest_ms"] = 151
    with pytest.raises(ValueError, match="duration"):
        tip_continuity(entries, 5)


def test_rigid_hand_exclusion_and_fitted_pose(review):
    from audit_g1_grip_limits import (
        BALL,
        CENTRES,
        RADII,
        excluded,
        limits,
        placement,
    )

    # Measured pose in the common wrist frame, reflected for the left side.
    centre = np.array([90.24, 134.1, 3.56])
    gap = np.linalg.norm(CENTRES - centre, axis=1) - RADII - BALL
    assert np.all((-1 < gap[:3]) & (gap[:3] < 0))
    assert gap[4] < 6.4 and gap[3] < 1.6
    results = limits()
    assert len(results["checks"]) == 5
    assert excluded("thumb", 1.7, 2.9)
    # Neither a known feasible pose nor an exhausted search proves exclusion.
    assert not excluded("thumb", 1, 6.4, levels=6)
    assert not excluded("little", 1, 1.6, levels=6)
    assert not excluded("thumb", 1.7, 2.9, levels=1)
    with pytest.raises(ValueError):
        excluded("middle", 1, 0)
    with pytest.raises(ValueError):
        excluded("thumb", -1, 0)
    gaps = np.tile(gap, (2, 2, 1))
    force = np.maximum(0, -gaps * 5)
    force[1, 0, 2] = 0.1
    pose = placement(gaps, force, 0.1)
    assert pose["plate"][0][0] == pytest.approx(3.065, abs=0.01)
    assert pose["bounds"][0] == [[0.3, 4.9], [0.3, 4.9]]
    assert pose["bounds"][1] == [[-1, -1], [0.3, 4.9]]
    assert pose["depth"][1][0] == -1
    gaps[0, 0, 3] += 0.1
    with pytest.raises(ValueError, match="rigid hand"):
        placement(gaps, force, 0.1)


def test_push_grid_tracks_weakest_shots_across_onnx_and_rejects_misalignment(
    review, tmp_path
):
    import g1_push_grid as grid
    from review_g1_shot import push_grid_chart

    def store(path, value):
        target = tmp_path / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(value))
        return sha256(target.read_bytes()).hexdigest()

    ids = {
        "court_sha256": "court",
        "pressure_sha256": "pressure",
        "pulses_sha256": "waves",
    }
    store("train/run.json", ids)
    duration = grid.DURATION
    n = grid.END - grid.FIRST
    shot = dict(
        push_pair_ms=duration,
        min_weaker_finger_n=0.1,
        right_peak_digit_n=14.0,
        valid=True,
        swish=True,
    )
    weak = dict(shot, push_pair_ms=duration - grid.MS, min_weaker_finger_n=0)
    summary = dict(
        full=128, worst_ms=duration, min_n=0.1, peak_n=14.0, valid_swishes=128
    )
    shots = [dict(shot) for _ in range(128)]
    before = [*shots[:127], weak]
    rows = [
        dict(
            step=0,
            shots=before,
            summary=dict(summary, full=127, worst_ms=duration - grid.MS, min_n=0),
        )
    ]
    rows.extend(dict(step=k, shots=shots, summary=summary) for k in (1, 2, 3))
    history = store(
        "pressure_progress/run.json", dict(ids, trials=list(range(128)), history=rows)
    )
    rows.append(dict(step=None, shots=shots, summary=summary))
    folder = tmp_path / "tight"
    folder.mkdir()
    with (folder / "pairs.jsonl").open("w") as stream:
        for i in range(128):
            item = dict(
                trial=i,
                digits=dict(current=shot),
                current=dict(motion_valid=True, swish=True),
            )
            print(json.dumps(item), file=stream)
    stats = dict(
        trials=128,
        current=dict(
            push=dict(full_push_shots=128),
            digits=dict(
                push_pair_ms=dict(min=duration),
                min_weaker_finger_n=dict(min=0.1),
                right_peak_digit_n=dict(max=14.0),
            ),
            valid_swishes=128,
        ),
    )
    probes = np.full((len(rows), grid.COUNT, n, 2), 0.1)
    probes[0, 0, 4, 1] = 0
    gaps = np.full_like(probes, -0.16)
    gaps[0, 0, 4, 1] = 0.4
    mark = grid.focus(probes[0])
    assert mark == grid.FIRST + 4
    selected = [127, *range(15)]
    assert grid.weakest(before) == selected
    cursor, chapters = 0, []
    for j, mode, ticks, tick, hold in grid.schedule(rows, mark):
        stop = cursor + len(ticks) + hold
        chapters.append(
            dict(
                step=rows[j]["step"],
                mode=mode,
                start_frame=cursor,
                stop_frame=stop,
                tick=tick,
                hold=hold,
                focus_frame=cursor + ticks.index(tick),
                group=rows[j]["summary"],
            )
        )
        cursor = stop
    source = tmp_path / "push_grid/traces.npz"
    source.parent.mkdir()
    np.savez(source, force_n=probes, visible_mm=gaps)
    run = dict(
        kind="g1-push-grid",
        dt=0.002,
        report="tight",
        focus=mark,
        selected=selected,
        chapters=chapters,
        frames=cursor,
        history_sha256=history,
        traces_sha256=sha256(source.read_bytes()).hexdigest(),
        steps=[0, 1, 2, 3, None],
    )
    chart = push_grid_chart(tmp_path, run, stats)
    assert chart["focus"] == 4
    assert chart["probes"][0][0][4] == [0.1, 0.0, -0.16, 0.4]
    assert chart["durations"][-1] == [duration] * grid.COUNT
    assert chart["phases"][-1]["step"] is None
    for patch in (
        dict(frames=cursor - 1),
        dict(selected=selected[::-1]),
        dict(focus=mark - 1),
    ):
        with pytest.raises(ValueError):
            push_grid_chart(tmp_path, dict(run, **patch), stats)
    chapters[1]["focus_frame"] += 1
    with pytest.raises(ValueError, match="timing"):
        push_grid_chart(tmp_path, run, stats)
    gaps[1, 1, 0, 0] = 0.14
    with pytest.raises(ValueError, match="separated"):
        grid.check_grid(rows, selected, probes, gaps)
    gaps[1, 1, 0, 0] = 0.0
    probes[1, 1, 0, 0] = 0.0999
    with pytest.raises(ValueError, match="loads disagree"):
        grid.check_grid(rows, selected, probes, gaps)


def test_aim_changes_include_both_tails_and_measure_the_same_frame(review, tmp_path):
    from copy import deepcopy

    from g1_aim_changes import FIRST, STOP, changes, chapter, flight, pressure
    from review_g1_shot import aim_chart, chapters

    from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT

    states = np.zeros((3, 2, 6))
    states[..., 2] = RIM_HEIGHT
    states[..., 3] = 2.0
    states[..., 5] = (1.0 + DT) * GRAVITY / 2
    mm = np.array([[20, 14], [10, 25], [16, 2.0]])
    states[..., 0] = -2 + mm / 1000
    trials = [dict(delay=i, spot=dict(distance=2), radius=0.12) for i in range(3)]
    history = []
    for j, epoch in enumerate((1, None)):
        shots = [
            dict(
                release_s=(268 + i) * DT,
                radial_cm=v / 10,
                free_radial_cm=v / 10,
                swish=True,
                valid=True,
            )
            for i, v in enumerate(mm[:, j])
        ]
        history.append(
            dict(
                epoch=epoch,
                shots=shots,
                summary=dict(
                    crossings=3,
                    mean_mm=float(mm[:, j].mean()),
                    max_mm=float(mm[:, j].max()),
                ),
            )
        )
    for name in ("train", "progress", "aim_pairs"):
        (tmp_path / name).mkdir()

    def store(name, data):
        raw = json.dumps(data).encode()
        (tmp_path / name).write_bytes(raw)
        return sha256(raw).hexdigest()

    manifest = dict(policy_sha256="actor", court_sha256="court")
    report = dict(
        manifest,
        history=history,
        trials=trials,
        training_sha256=store("train/run.json", {}),
    )
    stats = changes(report)
    assert [x["index"] for x in stats["cases"]] == [0, 1, 2]
    assert len(stats["cases"][1]["reasons"]) == 2
    assert stats["worse"] == 1 and stats["improved"] == 2
    calc = flight(states, report)
    np.testing.assert_allclose(np.array(calc["terms"])[:, 0], [-6, 15, -14], atol=1e-9)
    np.testing.assert_allclose(np.array(calc["terms"])[:, 1:], 0, atol=1e-10)
    other = states.copy()
    other[1, 0, 3] += 0.02
    with pytest.raises(ValueError, match="free-flight"):
        flight(other, report)
    malformed = deepcopy(report)
    malformed["history"][0]["shots"][0]["radial_cm"] = None
    with pytest.raises(ValueError, match="crossing"):
        changes(malformed)

    traces = np.full((3, 2, STOP - FIRST, 3), 0.1)
    traces[2, 1, 240 - FIRST, 0] = 0.09
    assert pressure(traces)["duration_ms"][-1] == [58, 56]
    crossings = np.tile([768, 769], (3, 1))
    source = tmp_path / "aim_pairs/loads.npz"
    np.savez(source, loads=traces, crossing=crossings, release=states)
    sections = []
    cursor = 0
    for case in stats["cases"]:
        row = chapter(report, case, [768, 769], cursor)
        hand = row["segments"][1]
        assert hand["tick"] == 256
        assert hand["focus_frame"] == hand["start_frame"] + 256 - FIRST
        cursor = row["end_frame"]
        sections.append(row)
    run = dict(
        kind="g1-aim-changes",
        dt=DT,
        fps=50,
        frames=cursor,
        chapters=sections,
        policy_sha256="actor",
        history_sha256=store("progress/run.json", report),
        measurements_sha256=sha256(source.read_bytes()).hexdigest(),
    )
    chart = aim_chart(tmp_path, run, manifest)
    assert chart["release"] == [[268] * 3] * 2
    assert chart["probes"][2][1][240 - FIRST][0] == 0.09
    assert len(chapters(run, "aim_pairs")) == 6
    sections[0]["segments"][1]["focus_frame"] += 1
    with pytest.raises(ValueError, match="command clock"):
        aim_chart(tmp_path, run, manifest)


def test_pressure_margin_separates_weak_push_and_transient_rim(review, monkeypatch):
    import g1_pressure_margin as margin
    import review_g1_shot as gallery

    from embodiedforge.basketball.finger_loads import PUSH

    def frame(i):
        shot = dict(valid=True, swish=True, free_radial_cm=0.5, min_weaker_finger_n=0)
        return dict(
            step=i,
            summary={"step": i},
            shots=[
                dict(shot, swish=i != 1, free_radial_cm=30.0 if i == 1 else 1.0),
                dict(shot, swish=i != 1),
                dict(shot, swish=i not in (3, 4)),
                dict(shot, swish=i != 0),
            ],
        )

    history = [frame(i) for i in range(5)]
    assert margin.select(history, 0) == 1
    order = margin.milestones(history, 1)
    assert order == [0, 1, 2, 3, 4, None]
    progress = dict(
        history=history, selected=0, trials=[dict(delay=i) for i in range(4)]
    )
    monkeypatch.setattr(
        gallery, "pressure_records", lambda *args: (progress, frame(None))
    )
    chapters = []
    cursor = 0
    n = margin.LAST - margin.FIRST + 1
    for i in order:
        clock = dict(margin.schedule(i))
        distance = [-1.5 if i == 1 else 4.6 for _ in range(n)]
        end = cursor + sum(clock.values())
        chapters.append(
            dict(
                step=i,
                summary=frame(i)["summary"],
                loads_n=np.ones((n, 2)).tolist(),
                visible_mm=np.full((n, 2), -0.01).tolist(),
                rim_mm=distance,
                start_frame=cursor,
                focus_frame=cursor - margin.FIRST,
                end_frame=end,
                hold=clock[0],
                hand_tick=PUSH[0],
                rim=dict(
                    swish=i != 1,
                    min_sampled_mm=distance[0],
                    clearance_lower_mm=distance[0] - 0.1,
                ),
            )
        )
        cursor = end
    run = dict(
        kind="g1-pressure-margin",
        trials=progress["trials"][:2],
        hand=0,
        rim=1,
        chapters=chapters,
        frames=cursor,
    )
    gallery.verify_pressure_margin(None, run, None)
    for field, bad in (
        ("step", 3),
        ("focus_frame", 0),
        ("hand_tick", PUSH[1]),
        ("rim_mm", [0.0] * n),
        ("visible_mm", np.ones((n, 2)).tolist()),
    ):
        item = chapters[1]
        chapters[1] = dict(item, **{field: bad})
        with pytest.raises(ValueError):
            gallery.verify_pressure_margin(None, run, None)
        chapters[1] = item


def test_rigid_hand_exclusion_includes_middle_capsule_barrel_and_both_ends(review):
    from audit_g1_grip_limits import (
        BALL,
        CENTRES,
        MIDDLE_AXIS,
        RADII,
        excluded,
        limits,
        placement,
    )

    # The conservative outer shell includes the entire centreline.
    wider = limits(middle_capsule=True)
    assert wider["middle_axis_length_mm"] == pytest.approx(np.hypot(0.08, 0.65))
    assert wider["checks"] == limits()["checks"]
    assert not excluded("little", 1.0, 1.6, middle_capsule=True, levels=6)
    hand = np.array([90.24, 134.1, 3.56])
    unit = MIDDLE_AXIS / np.linalg.norm(MIDDLE_AXIS)
    radial = hand - CENTRES[1]
    radial -= unit * (radial @ unit)
    radial *= (BALL + RADII[1] - 0.44) / np.linalg.norm(radial)
    for t in (-33.0, 0.4, 18.0):
        ball = CENTRES[1] + radial + t * MIDDLE_AXIS
        xyz = CENTRES.copy()
        xyz[1] += np.clip(t, 0.0, 1.0) * MIDDLE_AXIS
        gap = np.linalg.norm(xyz - ball, axis=1) - RADII - BALL
        series = np.tile(gap, (2, 2, 1))
        force = np.maximum(0.0, -series * 5)
        result = placement(series, force, 0.1, middle_capsule=True)
        baseline = np.linalg.norm(CENTRES - ball, axis=1) - RADII - BALL
        sphere = placement(np.tile(baseline, (2, 2, 1)), force * 0, 0.1)
        np.testing.assert_allclose(result["plate"], sphere["plate"], atol=1e-7)
        series[0, 0, 1] += 0.04
        with pytest.raises(ValueError, match="rigid hand"):
            placement(series, force, 0.1, middle_capsule=True)


def test_finger_roll_follows_native_middle_tip_and_rejects_stale_data(
    review, monkeypatch, tmp_path
):
    import render_g1_finger_roll as roll
    from review_g1_shot import verify_finger_roll

    def save(name, payload):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)
        return sha256(payload).hexdigest()

    shape = len(roll.SPOTS), 270, 2, len(roll.DISTAL)
    whole = {
        name: np.zeros(shape)
        for name in (
            "force_n",
            "mesh_gap_mm",
            "sphere_gap_mm",
            "capsule_gap_mm",
            "axis_fraction",
        )
    }
    hand, middle = roll.HAND, roll.MID
    whole["force_n"][5, [114, 231], hand, middle] = 2
    whole["force_n"][3, 264, hand, middle] = 0.15
    whole["sphere_gap_mm"][3, 264, hand, middle] = 0.06
    whole["mesh_gap_mm"][3, 264, hand, middle] = -0.23
    whole["capsule_gap_mm"][3, 264, hand, middle] = -0.12
    # No force. Even a larger open gap must not select this tick.
    whole["sphere_gap_mm"][3, 265, hand, middle] = 2
    points = save("points/points.csv", b"points")
    path = tmp_path / "distal/distal.npz"
    path.parent.mkdir()
    np.savez(path, **whole)
    data = sha256(path.read_bytes()).hexdigest()
    manifest = dict(
        policy_sha256=save("deploy/policy.onnx", b"model"),
        court_sha256=save("deploy/court.xml", b"court"),
    )
    record = SimpleNamespace(
        middle_capsule=True,
        run=dict(manifest, recordings={"policy": {"sha256": "native"}}),
    )
    monkeypatch.setattr(roll, "load_recording", lambda _: record)
    report = dict(
        manifest,
        kind="g1-distal-surfaces",
        middle_capsule=True,
        data_sha256=data,
        points_sha256=points,
        recording_sha256="native",
        hands=list(roll.SIDES),
        digits=list(roll.DISTAL),
        shots=[s.name for s in roll.SPOTS],
        dt_s=roll.DT,
    )
    digest = save("distal/run.json", json.dumps(report).encode())
    _, _, arrays = roll.read(tmp_path)
    events = list(roll.events(arrays))
    assert [e[3] for e in events] == [114, 231, 264]
    cursor, chapters = 0, []
    for title, i, start, tick, end, *_ in events:
        row = dict(index=i, tick=tick)
        for key in ("force_n", "mesh_gap_mm"):
            row[key] = arrays[key][i, tick].tolist()
        for key in ("sphere_gap_mm", "capsule_gap_mm", "axis_fraction"):
            row[key] = float(arrays[key][i, tick, middle])
        chapters.append(
            dict(
                title=title,
                index=i,
                first=start,
                last=end,
                start_frame=cursor,
                focus_frame=cursor + tick - start,
                focus=row,
                end_frame=cursor + end - start + roll.HOLD,
            )
        )
        cursor = chapters[-1]["end_frame"]
    run = dict(
        manifest,
        kind="g1-finger-roll",
        hold=roll.HOLD,
        data_sha256=data,
        distal_sha256=digest,
        frames=cursor,
        chapters=chapters,
    )
    verify_finger_roll(tmp_path, run, manifest)
    chapters[0]["focus_frame"] += 1
    with pytest.raises(ValueError, match="audited time"):
        verify_finger_roll(tmp_path, run, manifest)
    chapters[0]["focus_frame"] -= 1
    chapters[-1]["focus"]["capsule_gap_mm"] = 0
    with pytest.raises(ValueError, match="primitive"):
        verify_finger_roll(tmp_path, run, manifest)
    path.write_bytes(b"different run")
    with pytest.raises(ValueError, match="matched middle capsule"):
        verify_finger_roll(tmp_path, run, manifest)


def test_contact_depth_keeps_both_extrema_and_rejects_unmatched_noise(review):
    from review_g1_depth import select, verify_draw

    def candidate(peak, throw):
        return SimpleNamespace(
            parts={
                key: {"minimum": {"index": i}}
                for key, i in [("settle", 0), ("lift", 0), ("throw", throw)]
            },
            little=peak,
        )

    stages = select([candidate([1, 3, 2], 2), candidate([4, 3, 2], 1)])
    assert stages["settle", 0] == stages["lift", 0] == [0, 1]
    assert stages["throw", 2] == stages["guide", 1] == [0]
    assert stages["throw", 1] == stages["guide", 0] == [1]
    trial = dict(noise_seed=18, radius=0.12, delay=10)
    assert verify_draw([{"trial": trial}, {"trial": trial.copy()}]) == trial
    for change in ({"noise_seed": 19}, {"delay": 9}, {"radius": 0.119}):
        with pytest.raises(ValueError, match="resets"):
            verify_draw([{"trial": trial}, {"trial": {**trial, **change}}])


def test_depth_plane_contains_the_ball_and_full_capsule_axis(review):
    from review_g1_depth import cut

    from embodiedforge.basketball.hand_geometry import middle_endpoints

    first, end = middle_endpoints("right")
    ball = first + np.array([0.022, 0.119, 0.013])
    triangles = np.array([[first + [0.001, 0, 0], first - [0.001, 0, 0], end]])
    lines, axis, distance = cut(triangles, ball, "right", "middle", True)
    old, point, same = cut(triangles, ball, "right", "middle", False)
    np.testing.assert_array_equal(lines, old)
    np.testing.assert_array_equal(point, [0, 0])
    assert distance == same
    assert np.linalg.norm(axis) == pytest.approx(1000 * np.linalg.norm(end - first))
    assert np.linalg.norm([0, distance] - axis) == pytest.approx(
        1000 * np.linalg.norm(ball - end)
    )


def test_link_contact_slices_only_to_verified_phases(review, tmp_path):
    from review_g1_shot import depth_viewer

    assert not depth_viewer(tmp_path, {})
    study = dict(pairs_sha256="draws", trials=32, seed=19)
    manifest = dict(policy_sha256="onnx", court_sha256="court")
    (tmp_path / "extreme").mkdir()
    (tmp_path / "extreme/summary.json").write_text(json.dumps(study))
    path = tmp_path / "extreme-phases.json"
    path.write_bytes(b"phases")
    snapshot = dict(
        **study, **manifest, phases_sha256=sha256(path.read_bytes()).hexdigest()
    )
    folder = tmp_path / "depth"
    folder.mkdir()
    (folder / "index.html").write_bytes(b"site")
    info = dict(
        kind="g1-contact-depth",
        group="extreme",
        cases=5,
        policies=[{}, snapshot],
        html_sha256=sha256(b"site").hexdigest(),
    )
    (folder / "run.json").write_text(json.dumps(info))
    assert depth_viewer(tmp_path, manifest)
    with pytest.raises(ValueError, match="differs"):
        depth_viewer(tmp_path, {**manifest, "policy_sha256": "other"})
    path.write_bytes(b"stale")
    with pytest.raises(ValueError, match="Unexpected recording"):
        depth_viewer(tmp_path, manifest)


def test_browser_cut_uses_full_resolution_fingers_and_nearest_cap():
    """Section coordinates agree with an independent sphere and segment probe."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Local browser geometry test needs Node.js")
    bench = Path(__file__).resolve().parents[1] / "benchmarks"
    scene, cut = [
        (bench / script).read_text(encoding="utf-8")
        for script in ("g1_3d_scene.js", "g1_3d_section.js")
    ]
    program = """
    const scene={vertices:6,triangles:2,pads:[[9],[22]]};
    const buffer=new ArrayBuffer(16*6+9*4);
    const data=new Float32Array(buffer,0,24),codes=new Uint8Array(buffer);
    for (const [j,body] of [9,22].entries()) {
      for (const [i,[x,z]] of [[-.01,-.01],[.01,-.01],[0,.01]].entries()) {
        const n=j*3+i;
        data.set([x,.0025+j*.0001,z],4*n);
        codes[16*n+15]=body+32;
      }
    }
    // A coarse triangle after the two full faces must never be included.
    new Uint32Array(buffer,16*6).set([0,1,2,3,4,5,0,1,2]);
    const hands=sectionMeshes(scene,buffer);
    const cases=[];
    for (const x of [0,.0003,.0011]) for (const dx of [0,.00065])
      for (const h of [-.00034,.00085]) for (const tri of hands) {
        const c=radialCut(tri,[0,0,0],[dx,0,0],.0024,[x,.1224+h,0],.120,[1,0,0]);
        cases.push([c.lines.length,c.gap,c.meshGap,c.ends]);
      }
    console.log(JSON.stringify(cases));
    """
    result = subprocess.run(
        [node, "-"],
        input=scene + "\n" + cut + "\n" + program,
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    cases = iter(json.loads(result.stdout))
    for x in (0.0, 0.3, 1.1):
        for dx in (0.0, 0.65):
            for h in (-0.34, 0.85):
                for roof in (2.5, 2.6):
                    count, gap, mesh, ends = next(cases)
                    radial = np.hypot(x - min(x, dx), 122.4 + h)
                    assert count == 1
                    assert gap == pytest.approx(radial - 122.4, abs=1e-10)
                    assert mesh == pytest.approx(
                        radial * (1 - roof / (122.4 + h)) - 120, abs=1e-6
                    )
                    assert np.linalg.norm(np.subtract(*ends)) == pytest.approx(
                        dx, abs=1e-10
                    )
    assert list(cases) == []


def test_support_review_traces_movie_back_to_matching_teacher(
    review, tmp_path, monkeypatch
):
    import review_g1_shot as hub

    def save(filename, data):
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return sha256(path.read_bytes()).hexdigest()

    teacher = tmp_path / "teacher"
    update = "teacher/rise_load/updates"
    target = tmp_path / "teacher_rise_load"
    before = save("teacher/rise_clock/updates/run.json", {"cases": [1]})
    save("teacher/rise_clock/training/run.json", {})
    save("teacher/rise_load/training/run.json", {})
    save("teacher/deploy/manifest.json", {"policy_sha256": "policy"})
    digest = save(f"{update}/lift.npz", {"support": "weight"})
    save(
        f"{update}/run.json",
        dict(
            teacher_policy_sha256="policy", lift_sha256=digest, rise_run_sha256=before
        ),
    )
    save("teacher_rise_load/train/run.json", dict(lift_sha256=digest))

    def film(root, mode, manifest, training):
        assert root == teacher
        return {"mode": mode}

    monkeypatch.setattr(hub, "film", film)
    assert hub.lift_training(target, {}) == [
        dict(mode="rise_load/training", source="teacher"),
        dict(mode="rise_clock/training", source="teacher"),
    ]
    save("teacher_rise_load/rise_load/training/run.json", {})
    assert hub.lift_training(target, {}) == [
        dict(mode="rise_clock/training", source="teacher")
    ]
    save("teacher/rise_clock/updates/run.json", {"cases": [0]})
    with pytest.raises(ValueError, match="Unexpected recording"):
        hub.lift_training(target, {})
    save("teacher_rise_load/train/run.json", dict(lift_sha256="other"))
    with pytest.raises(ValueError, match="different lift"):
        hub.lift_training(target, {})


def test_support_review_traces_late_correction_to_parent(review, tmp_path, monkeypatch):
    import review_g1_shot as hub

    teacher = tmp_path / "teacher"
    student = tmp_path / "teacher_rise_ready"
    study = teacher / "rise_ready"

    def write(path, **data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return sha256(path.read_bytes()).hexdigest()

    write(teacher / "deploy/manifest.json", policy_sha256="actor")
    clock = write(teacher / "rise_clock/updates/run.json", step=3)
    write(study / "training/run.json")
    write(study / "tail_training/run.json")
    old = write(study / "updates/lift.npz", epoch=0)
    new = write(study / "tail/lift.npz", epoch=1)
    shared = dict(teacher_policy_sha256="actor", rise_run_sha256=clock)
    parent = write(study / "updates/run.json", lift_sha256=old, **shared)
    extra = dict(lift_sha256=new, tail=dict(parent_run_sha256=parent))
    write(study / "tail/run.json", **extra, **shared)

    def film(root, mode, manifest, training):
        assert root == teacher
        assert mode in hub.CLIPS
        return dict(mode=mode)

    monkeypatch.setattr(hub, "film", film)
    write(student / "train/run.json", lift_sha256=old)
    early = dict(mode="rise_ready/training", source="teacher")
    assert hub.lift_training(student, {}) == [early]
    write(student / "train/run.json", lift_sha256=new)
    assert hub.lift_training(student, {}) == [
        early,
        dict(mode="rise_ready/tail_training", source="teacher"),
    ]
    write(study / "tail/run.json", **extra, teacher_policy_sha256="other")
    with pytest.raises(ValueError, match="Different teacher"):
        hub.lift_training(student, {})
    write(study / "tail/run.json", **extra, **shared)
    write(study / "updates/run.json", lift_sha256=old, stage=2, **shared)
    with pytest.raises(ValueError, match="Unexpected recording"):
        hub.lift_training(student, {})


@pytest.mark.parametrize("extra", [False, True])
def test_rise_tail_viewer_links_only_matching_native_ticks(review, tmp_path, extra):
    pytest.importorskip("PIL")
    pytest.importorskip("scipy")
    from review_g1_rise_tail import describe
    from review_g1_shot import link_transfer_viewer

    from embodiedforge.basketball.finger_loads import LIFT, RISE, THRESHOLD_N
    from embodiedforge.basketball.scene import DT

    clips = {}
    groups = []
    layout = [(0, "sharing", 1), (1, "remaining", 4)]
    if extra:
        layout.insert(1, (1, "right_share", 2))
    for side, key, factor in layout:
        n = (RISE.stop - LIFT.stop) * factor
        start = (LIFT.stop + 9) * factor
        clips[key] = SimpleNamespace(
            poses=np.zeros((6, n, 43)),
            label=key,
            side=side,
            start=start,
            delay=9,
            focus=3,
            factor=factor,
            digit=1 - side,
            radius=0.1215,
        )
        groups.append(
            dict(
                side=side,
                focus=1,
                rows=[
                    dict(step=i, ms=(start + i) * 1000 * DT / factor) for i in (0, 3, 4)
                ],
            )
        )
    movie = dict(teacher_policy_sha256="a", update_sha256="b", progress_sha256="c")
    link_transfer_viewer(tmp_path, movie, clips, groups)
    assert all("sample" not in g for g in groups)
    folder = tmp_path / "tail_inspect"
    folder.mkdir()
    html = b"two cases"
    (folder / "index.html").write_bytes(html)
    data = dict(
        kind="g1-rise-tail-viewer",
        dt=DT,
        threshold_n=THRESHOLD_N,
        viewer_sha256=sha256(html).hexdigest(),
        cases=describe(clips),
        **movie,
    )
    (folder / "run.json").write_text(json.dumps(data))
    assert data["cases"]["remaining"]["digit"] == 1
    assert data["cases"]["sharing"]["digit"] == 0
    link_transfer_viewer(tmp_path, movie, clips, groups)
    assert [g["sample"] for g in groups] == [key for _, key, _ in layout]
    assert groups[-1]["rows"][1]["ms"] == pytest.approx(349.5)
    if extra:
        assert groups[1]["rows"][1]["ms"] == pytest.approx(351.0)
    with pytest.raises(ValueError, match="3D transfer"):
        link_transfer_viewer(
            tmp_path, dict(movie, progress_sha256="old"), clips, groups
        )
    groups[1]["rows"][1]["step"] = 4
    with pytest.raises(ValueError, match="different times"):
        link_transfer_viewer(tmp_path, movie, clips, groups)
    clips["remaining"].delay += 1
    with pytest.raises(ValueError, match="native transfer clock"):
        describe(clips)


def test_catch_viewer_checks_clock_sensor_trace_and_shot_link(review, tmp_path):
    for name in ("PIL", "scipy", "torch", "trimesh"):
        pytest.importorskip(name)
    from g1_prepared_support import WINDOW
    from review_g1_catch_onset import describe
    from review_g1_shot import link_pickup_viewer

    from embodiedforge.basketball.finger_loads import THRESHOLD_N
    from embodiedforge.basketball.scene import DT

    n = 4 * (WINDOW.start + 2)
    hand = np.zeros((n, 2))
    hand[65:, 1] = 2.0
    hand[69:, 0] = 0.8
    tips = np.zeros((1, n, 2, 3))
    tips[0, :, :, 1] = hand
    case = SimpleNamespace(
        label="late",
        poses=np.zeros((1, n, 43)),
        factor=4,
        side=1,
        digit=1,
        hand=hand,
        tips=tips,
        pair=69,
        touch=65,
        radius=0.1186,
    )
    clips = {42: case}
    movie = dict(audit_sha256="a", support_run_sha256="b", court_sha256="c")
    groups = [dict(sample=42, frames=list(range(n)), ms=0.5, side=1, touch=65, pair=69)]
    link_pickup_viewer(tmp_path, movie, clips, groups)
    assert "viewer" not in groups[0]
    folder = tmp_path / "catch_inspect"
    folder.mkdir()
    html = b"adjacent poses"
    (folder / "index.html").write_bytes(html)
    data = dict(
        kind="g1-catch-onset-viewer",
        dt=DT,
        threshold_n=THRESHOLD_N,
        viewer_sha256=sha256(html).hexdigest(),
        cases=describe(clips),
        **movie,
    )
    (folder / "run.json").write_text(json.dumps(data))
    assert data["cases"]["shot-42"]["digit"] == 0
    assert data["cases"]["shot-42"]["delay"] == 2
    link_pickup_viewer(tmp_path, movie, clips, groups)
    assert groups[0]["viewer"] == "shot-42"
    with pytest.raises(ValueError, match="3D catch"):
        link_pickup_viewer(tmp_path, dict(movie, audit_sha256="old"), clips, groups)
    for k, v in (("sample", 4), ("ms", 2), ("touch", 64), ("pair", 71)):
        with pytest.raises(ValueError, match="different times"):
            link_pickup_viewer(tmp_path, movie, clips, [{**groups[0], k: v}])
    case.touch -= 1
    with pytest.raises(ValueError, match="first contact"):
        describe(clips)


def test_paired_hands_use_the_incoming_pose_and_both_region_traces(review):
    from review_g1_shot import hand_clock

    from embodiedforge.basketball.hand_geometry import REGIONS

    middle, index, ring, little = (
        REGIONS.index(d) for d in ("middle", "index", "ring", "little")
    )
    force = np.zeros((281, 2, len(REGIONS)))
    force[12:240, 0, middle] = 2.0
    force[15:263, 1, middle] = 3.0
    force[21:181, :, [index, ring]] = 0.9
    force[187, 1, middle] = 11.0
    force[231:265, 1, index] = 9.0
    force[240:243, 0, little] = 5.0
    force[243, 0, little] = 0.1
    force[244, 0, little] = 0.10000001
    data = hand_clock(force, 380)
    assert data["start"] == 380
    assert data["dt_ms"] == 2
    assert data["events"] == [
        [15, "双手接球"],
        [21, "六指托球"],
        [187, "右手单指峰值"],
        [231, "双指推球"],
        [240, "仅左小指扶球"],
        [245, "左手卸力"],
        [265, "右手卸力"],
    ]
    assert data["loads"][240][1] == [9.0, 3.0, 0.0, 0.0, 0.0, 0.0]
    assert data["loads"][240][0][3] == 5
    assert data["total"][240] == [5, 12]
    assert not data["active"][243][0][3] and data["active"][244][0][3]
    with pytest.raises(ValueError, match="traces"):
        hand_clock(force[:250], 123)
    force[-1, 1, index] = 2.0
    with pytest.raises(ValueError, match="handoff"):
        hand_clock(force, 380)


def test_paired_hands_show_both_sides_of_one_frame_at_equal_scale(review):
    pytest.importorskip("PIL")
    from render_g1_training import FOCUS, H, W, paired_frame, sequence

    steps = list(sequence(True, paired_hands=True))
    (paired,) = [c for c in steps if c.name == "hands"]
    assert paired.ticks == range(281)
    assert [c for c in steps if c.name != "hands"] == list(sequence(True))
    with pytest.raises(ValueError, match="clean"):
        list(sequence(False, paired_hands=True))

    class View:
        def __init__(self):
            self.calls = []

        def frame(self, data, tick, ids, *, camera):
            self.calls.append((data, tick, ids, camera))
            return np.full((H, W, 3), 230 if len(self.calls) == 1 else 20, dtype="u1")

    view = View()
    recording = SimpleNamespace(states=np.zeros((16, 281, 84)))
    recording.states[FOCUS, :, 36] = np.arange(281)
    img = paired_frame(view, recording, 243, 267)
    assert img.size == (W, H)
    assert img.getpixel((80, 80))[0] == 230 and img.getpixel((W - 80, 80))[0] == 20
    a, b = view.calls
    for obj, tick, ids, lens in view.calls:
        assert obj is recording and tick == 243 and ids == [FOCUS]
        assert lens[-1][0] == 243
    assert a[-1][0] != b[-1][0] and a[-1][2] == b[-1][2]
    np.testing.assert_array_equal(a[-1][-1], b[-1][-1])
    assert not recording.states[:, :, 38].any()


def test_tip_motion_separates_unloaded_overlap_from_pressure(review):
    from g1_distal_motion import readings, summary

    shape = (1, 3, 2, 4)
    f = np.zeros(shape)
    f[0, 1, 1] = (5, 4, 0, 0)
    g = np.ones(shape)
    g[0, 1, 1] = -0.03
    g[0, 1, 0, 0] = -0.06
    rate = np.zeros(shape)
    rate[0, 1, 1] = (2, 0, -12, 18)
    data = dict(
        mesh_gap_mm=g,
        region_n=f,
        force_n=f,
        speed_mm_s=rate,
        sampled=(g < 0) & (rate != 0),
    )
    data["sampled"][0, 1, 1, 1] = True
    steps = np.zeros((5, 2, 6))
    steps[1, 1, :2] = (4, 5)
    result = readings(data, dict(loads=steps))
    assert len(result["speed_mm_s"]) == 3
    assert result["speed_mm_s"][1][1] == [0, 2, -12, 18]
    assert summary(data) == dict(
        unloaded_overlap=3,
        outside_contact=1,
        separating=1,
        approaching=1,
        stationary=0,
        contact_rows=4,
    )
    steps[1, 1, :2] = (5, 4)
    with pytest.raises(AssertionError):
        readings(data, dict(loads=steps))


def test_handoff_probe_keeps_region_sum_and_closest_unloaded_patch(review):
    import csv
    import io

    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    from review_g1_handoff import PARTS, PATCH_NAMES, aggregate, export_csv

    tip, end, mid = (
        PATCH_NAMES.index(name) for name in ("index", "index_end", "index_mid")
    )
    loads = np.zeros((2, 2, len(PATCH_NAMES)))
    gaps = np.full_like(loads, 3)
    mesh = np.full_like(loads, np.nan)
    loads[0, 1, tip] = 0.75
    loads[0, 1, end] = 2.5
    gaps[:, 1, [tip, end, mid]] = [-0.1, -0.4, -0.6]
    mesh[0, 1, [tip, end]] = [0.01, -0.45]
    grouped = aggregate(loads, gaps, mesh)
    index = PARTS.index("index")
    assert grouped["loaded_rays"] == 2
    assert grouped["positive_rays"] == 1
    assert grouped["positive_colliders"] == 0
    assert grouped["loads"][0][1][index] == 3.25
    assert grouped["patch_n"][0][1][index] == 2.5
    assert grouped["selected"][0][1][index] == end
    assert grouped["selected"][1][1][index] == mid
    assert grouped["mesh_mm"][1][1][index] is None
    stream = io.StringIO()
    grouped.update(dt_ms=2, fps=50, start_frame=380, hand_mm=[[-1, -2]] * 2)
    export_csv(stream, grouped)
    rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
    assert len(rows) == 24
    a, b = [r for r in rows if r["side"] == "right" and r["region"] == "index"]
    assert a["probe"] == "index_end"
    assert float(a["mesh_mm"]) == -0.45
    assert b["mesh_mm"] == "" and b["probe"] == "index_mid"
    assert float(b["time_ms"]) == 2 and float(b["movie_s"]) == 7.62

    mesh[0, 1, tip] = np.nan
    with pytest.raises(ValueError, match="Ambiguous"):
        aggregate(loads, gaps, mesh)
    loads[0, 1, tip] = -1
    with pytest.raises(ValueError, match="finite contact"):
        aggregate(loads, gaps, mesh)


def test_paired_hands_link_rejects_changed_video_clock_and_csv(review, tmp_path):
    from review_g1_shot import link_hand_contact

    from embodiedforge.basketball.scene import G1_SHA256

    manifest = dict(policy_sha256="actor", court_sha256="court")
    movie = dict(video_sha256="film", evaluation_sha256="run", fps=50, frames=500)
    fields = dict(dt_ms=2, events=[], loads=["row"], total=[0], active=[])
    view = dict(start=380, threshold=0.1, **fields)
    link_hand_contact(tmp_path, view, movie, manifest)
    assert "contact" not in view
    info = dict(**manifest, **movie, g1_sha256=G1_SHA256)
    parts = ["index", "middle", "ring", "little", "thumb", "palm"]
    payload = dict(start_frame=380, threshold_n=0.1, parts=parts, **info, **fields)
    probe = tmp_path / "contact"
    probe.mkdir()
    csv_data = probe / "contact.csv"
    page = probe / "index.html"
    csv_data.write_bytes(b"tick,time_ms\n")
    page.write_text("\nconst d=" + json.dumps(payload) + "\n")
    info.update(kind="g1-hand-contact", frames=1)
    info["html_sha256"] = sha256(page.read_bytes()).hexdigest()
    info["csv_sha256"] = sha256(csv_data.read_bytes()).hexdigest()
    (probe / "run.json").write_text(json.dumps(info))

    link_hand_contact(tmp_path, view, movie, manifest)
    assert view["contact"] == parts
    with pytest.raises(ValueError, match="time or forces"):
        link_hand_contact(tmp_path, dict(view, start=381), movie, manifest)
    with pytest.raises(ValueError, match="paired recording"):
        link_hand_contact(tmp_path, view, dict(movie, video_sha256="old"), manifest)
    csv_data.write_bytes(b"bad probe")
    with pytest.raises(ValueError, match="contact.csv"):
        link_hand_contact(tmp_path, view, movie, manifest)


def test_offline_bundle_matches_all_hand_loads_and_detects_shift(
    review, tmp_path, monkeypatch
):
    import csv

    import package_g1_entry as offline

    monkeypatch.setattr(offline, "SPOTS", (SimpleNamespace(name="R-Elbow"),))
    monkeypatch.setattr(offline, "STEPS", 2)
    report = tmp_path / "report.json"
    data = dict(
        policy_sha256="test",
        shots=[dict(spot="R-Elbow")],
        delay_ticks=0,
        court="arena",
        tick_ms=2,
        hand_csv="hands.csv",
    )
    report.write_text(json.dumps(data))
    record = SimpleNamespace(
        run=dict(policy_sha256="test"),
        hand_region_loads_n=np.arange(24).reshape(1, 2, 2, 6),
    )
    hands = tmp_path / "hands.csv"
    with hands.open("w", newline="") as stream:
        w = csv.writer(stream)
        labels = [
            f"{side}_{part}_n" for side in offline.SIDES for part in offline.REGIONS
        ]
        w.writerow(["spot", "tick", "time_ms", "command_tick", *labels])
        w.writerow(["R-Elbow", 0, 0, 0, *range(12)])
        w.writerow(["R-Elbow", 1, 2, 1, *range(12, 24)])
    assert offline.traces(report, record) == {
        "reports/shots.json": report,
        "reports/hands.csv": hands,
    }
    body = hands.read_text()
    hands.write_text(body.replace(",22,23", ",22,22"))
    with pytest.raises(AssertionError):
        offline.traces(report, record)
    hands.write_text(body.replace(",1,2,1,", ",1,4,1,"))
    with pytest.raises(ValueError, match="misaligned"):
        offline.traces(report, record)
    report.write_text(json.dumps(dict(data, hand_csv="../unrelated.csv")))
    with pytest.raises(ValueError, match="same arena policy"):
        offline.traces(report, record)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_early_slip_shows_the_same_finger_and_intermediate_peak(review, factor):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    from g1_pickup_slip import PATH, select
    from render_g1_pickup_slip import schedule

    rows = np.zeros((4, 3), dtype=[(PATH, float)])
    rows[1][PATH] = [8, 10, 6]
    rows[-1][PATH] = [7, 8, 6.5]
    assert select(rows) == {"initial": 1, "change": 2}
    rows[-1][PATH] = [9.5, 8, 6.5]
    assert select(rows) == {"initial": 1, "final": 0}
    samples = 75 * factor
    clips = {
        key: SimpleNamespace(factor=factor, speed=np.zeros((4, samples)), peak=17)
        for key in select(rows)
    }
    timeline = list(schedule(clips, 3))
    assert [j for k, j, _, _ in timeline if k == "train"] == [1, 2, 3]
    for name in clips:
        times = [(t, n) for k, _, t, n in timeline if k == name]
        assert times[0][0] == 0 and times[-1][0] == samples - 1
        assert all(a[0] < b[0] for a, b in zip(times, times[1:], strict=False))
        assert dict(times)[17] > 1
    with pytest.raises(ValueError, match="sliding"):
        select(rows[:2])
    rows[1][PATH][0] = np.nan
    with pytest.raises(ValueError, match="sliding"):
        select(rows)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_sliding_review_preserves_holds_and_masks_unloaded_samples(
    review, monkeypatch, factor
):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    pytest.importorskip("PIL")
    import render_g1_pickup_slip as film

    samples = 75 * factor
    clock = np.arange(samples)
    load = np.broadcast_to(np.arange(4)[:, None] * 0.1, (4, samples))
    speed = np.broadcast_to(2 + clock, load.shape)
    path = np.cumsum(speed, axis=1) * 0.002 / factor
    mesh = np.full(load.shape, -0.17)
    mesh[1, 17] = np.nan
    monkeypatch.setattr(film, "visible_gaps", lambda clip, g1: mesh)
    clips = {
        key: SimpleNamespace(
            label="测试",
            side=side,
            digit=1,
            factor=factor,
            speed=speed,
            force=load,
            path=path,
            peak=17,
            start=80 * factor,
            gap_mm=np.full(load.shape, -0.1),
        )
        for key, side in (("initial", 0), ("change", 1))
    }
    groups = film.sliding_review(clips)
    first, training, end = groups
    assert [g["finger"] for g in groups] == ["左手中指", "左手中指", "右手中指"]
    assert [r["update"] for r in training["rows"]] == [0, 1, 2]
    assert training["rows"][0]["frame"] == first["end"]
    assert end["rows"][0]["frame"] == training["end"]
    assert end["end"] == sum(hold for _, _, _, hold in film.schedule(clips, 3))
    for group in groups:
        row = group["rows"][group["focus"]]
        assert row["ms"] == 160 + 34 / factor
        assert row["readings"][0][1:4] == [None, -0.1, None]
        assert row["readings"][1][:4] == [0.3, -0.17, -0.1, 19]
        assert row["readings"][1][-1] == pytest.approx(path[-1, 17])
    assert (
        first["rows"][first["focus"] + 1]["frame"]
        - first["rows"][first["focus"]]["frame"]
        == 61
    )
    json.dumps(groups, allow_nan=False)
