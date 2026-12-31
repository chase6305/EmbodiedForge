"""Checks for continuous fingertip support and reproducible G1 reset batches."""

from pathlib import Path

import numpy as np
import pytest

from embodiedforge.basketball.finger_loads import (
    LIFT,
    THRESHOLD_N,
    hold_signals,
    sustained,
)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_hold_requires_both_fingertips_on_every_substep(factor):
    # Even an isolated substep between the two older checks must be visible.
    loads = np.full((3, 260 * factor, 2, 3), 0.5)
    loads[0, 230 * factor - 1, 1, 0] = THRESHOLD_N
    loads[1, 230 * factor, 1, 1] = 0.0
    loads[2, 229 * factor : 231 * factor, 1, 2] = 0.0
    scores = hold_signals(loads, substeps=factor)
    np.testing.assert_array_equal(scores["pair_n"], [THRESHOLD_N, 0.0, 0.5])
    np.testing.assert_array_equal(scores["push_n"], [0.5, 0.5, 0.5])
    np.testing.assert_array_equal(scores["pair_tick"], [230 - 1 / factor, 230, 140])
    np.testing.assert_array_equal(
        scores["pair_missing_ms"], [2 / factor, 2 / factor, 0.0]
    )
    np.testing.assert_array_equal(
        scores["pair_longest_ms"], [180 - 2 / factor, 180.0, 240.0]
    )
    np.testing.assert_array_equal(scores["index_n"], [THRESHOLD_N, 0.5, 0.5])
    np.testing.assert_array_equal(scores["middle_n"], [0.5, 0.0, 0.5])
    np.testing.assert_array_equal(scores["six_longest_ms"], [270.0] * 3)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_hold_six_tips_need_one_shared_interval(factor):
    load = np.ones((2, 304 * factor, 2, 3))
    load[:, 30 * factor : 90 * factor, 1, 0] = 0.0
    load[1, 164 * factor : 165 * factor, 0, 2] = 0.0
    got = hold_signals(load, substeps=factor)
    np.testing.assert_array_equal(got["six_n"], [1.0, 0.0])
    np.testing.assert_array_equal(got["six_longest_ms"], [150.0, 148.0])
    assert got["six_start_tick"][0] == 90.0
    ref = sustained(load[:, ::factor][:, LIFT].min((2, 3)))
    np.testing.assert_array_equal(got["six_n"], ref["best_150ms_floor_n"])
    assert hold_signals(load[0], substeps=factor)["pair_n"] == 1.0


def test_hold_refuses_missing_or_invalid_contact_data():
    loads = np.ones((260, 2, 3))
    for factor in [True, 0, 3, 1.0, np.bool_(False)]:
        with pytest.raises(ValueError):
            hold_signals(loads, substeps=factor)
    for case in (
        loads[:-1],
        loads[:, :, 0],
        loads[:, 0:1],
        -loads,
        loads * np.nan,
        loads * np.inf,
    ):
        with pytest.raises(ValueError):
            hold_signals(case)


@pytest.fixture
def profiles(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_hold_profiles

    return g1_hold_profiles


def test_hold_preserves_profile_splits(profiles):
    numbers = {
        "high": (1280, 256, 512),
        "corners": (512, 256, 512),
        "upper": (384, 192, 384),
        "lower": (384, 192, 448),
        "regular": (6656, 512, 1536),
        "stress": (2048, 256, 768),
    }
    for key, counts in numbers.items():
        known = set()
        for split, n in zip(profiles.SPLITS, counts, strict=True):
            ids = [i for r in profiles.groups(key, split) for i in r]
            assert n == len(ids) == len(set(ids))
            assert known.isdisjoint(ids)
            known.update(ids)
            if split != "train":
                with pytest.raises(ValueError):
                    profiles.draw(key, ids[0])
        for bad in (-1, False, max(known) + 1):
            with pytest.raises(ValueError):
                profiles.draw(key, bad)
    with pytest.raises(ValueError):
        profiles.groups("high", "test")
    with pytest.raises(ValueError):
        profiles.groups("pseudo", "train")


def test_hold_regenerates_complete_reset_before_selecting_slots(profiles):
    import copy

    from embodiedforge.basketball.grip_history import encoder_noise

    for kind in (*profiles.EXTRA, *profiles.SHARDS):
        i = profiles.groups(kind, "train")[0].start + 2
        batch = profiles.draw(kind, i)
        again = profiles.draw(kind, i)
        assert batch.positions.shape == (28, 3) and batch.targets.shape == (28, 2)
        for name in ("positions", "delay", "targets", "shift", "dynamics"):
            np.testing.assert_array_equal(getattr(batch, name), getattr(again, name))
        assert batch.sigma == again.sigma
        a = encoder_noise((28,), copy.deepcopy(batch.seed))
        b = encoder_noise((28,), copy.deepcopy(again.seed))
        np.testing.assert_array_equal(a, b)
        assert np.all((0 <= batch.delay) & (batch.delay <= 10))
        if kind in profiles.EXTRA:
            assert np.all(abs(batch.positions) <= [0.003, 0.002, 0.002])
        else:
            # The original corner samplers deliberately exceed nominal offsets.
            from g1_arm_handoff import training_reset

            source = training_reset(kind, i)
            for field in ("positions", "delay", "targets", "shift", "dynamics"):
                np.testing.assert_array_equal(
                    getattr(batch, field), getattr(source, field)
                )


def test_extremes_are_independent_full_noise_batches(profiles):
    import g1_pickup_extremes as extremes

    seen = set()
    for kind in extremes.KINDS:
        for split in ("train", "development"):
            ids = extremes.RANGES[split]
            for index in (ids.start, ids.stop - 1):
                a = extremes.draw(kind, index, split=split)
                b = extremes.draw(kind, index, split=split)
                for name in ("targets", "positions", "delay", "dynamics", "shift"):
                    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
                assert a.positions.shape == (28, 3)
                assert np.all(abs(a.positions) <= [0.003, 0.002, 0.002])
                assert a.targets.shape == (28, 2)
                assert np.all((0 <= a.delay) & (a.delay <= 10))
                assert a.seed == b.seed and a.sigma == b.sigma
                assert a.seed not in seen
                seen.add(a.seed)
            with pytest.raises(ValueError):
                extremes.draw(kind, ids.stop, split=split)
        for bad in (-1, False, 512, 640, 896):
            with pytest.raises(ValueError):
                extremes.draw(kind, bad)
    with pytest.raises(ValueError):
        extremes.draw("bad", 0)
    with pytest.raises(ValueError):
        extremes.draw("loaded", 0, split="training")


def test_hold_history_requires_the_recorded_splines_and_counts(
    profiles, tmp_path, monkeypatch
):
    import json

    import g1_hold_history as history

    from embodiedforge.runtime.hashing import file_sha256

    width = 14 * history.design().shape[1]
    p = np.zeros((2, width))
    p[1, 2] = 0.001
    waves = history.expand(p)
    assert waves.shape == (2, 80, 14)
    assert not np.any(waves[0]) and not np.any(waves[:, 0])
    np.testing.assert_allclose(waves[1, :, 2], 0.001 * history.design()[:, 0])
    bad = p.copy()
    bad[1, 0] = np.nan
    for invalid in (p[1:], p[:, :-1], p[::-1], bad, p.ravel()):
        with pytest.raises(ValueError, match="starting at zero"):
            history.expand(invalid)

    bundle = tmp_path / "deploy"
    bundle.mkdir()
    onnx = bundle / "policy.onnx"
    onnx.write_bytes(b"test teacher")
    saved = tmp_path / "weights.npz"
    np.savez(saved, parameters=p)
    records = [
        dict(step=0, max_gap=1.25, mean_roll=60.0),
        dict(step=1, max_gap=-0.12, mean_roll=61.0),
    ]
    group = ["regular", 0, [1]]
    info = dict(
        teacher_sha256=file_sha256(onnx),
        weights_sha256=file_sha256(saved),
        cases=[group],
        training=records,
    )
    path = tmp_path / "history.json"

    def update():
        path.write_text(json.dumps(info))

    def trajectory(source, teacher, values, key):
        np.testing.assert_array_equal(values, waves)
        assert key == group
        shape = (2, 80, 2, 3)
        force = np.ones(shape)
        gap = np.full(shape, -0.12)
        force[0, 5, 1, 0] = 0.0
        gap[0, 5, 1, 0] = 1.25
        # This tick is deliberately outside the first optimisation span.
        gap[1, 61, 1, 0] = 1.25
        force[1, 61, 1, 0] = 0.0
        yield history.Clip(
            ("regular", 0, 1), 4, 0.12, np.empty((2, 80, 43)), force, gap
        )

    monkeypatch.setattr(history, "Deployment", lambda _: None)
    monkeypatch.setattr(history, "trajectory", trajectory)
    update()
    _, rows = history.history(tmp_path, tmp_path)
    assert [r["weak"] for r in rows] == [1, 0]
    assert [r["selected_pair_ms"] for r in rows] == [120.0, 122.0]
    records[0]["mean_roll"] = 59.0
    update()
    with pytest.raises(AssertionError):
        history.history(tmp_path, tmp_path)
    records[0]["mean_roll"] = 60.0
    info["cases"].append(group)
    update()
    with pytest.raises(ValueError, match="duplicate training"):
        history.history(tmp_path, tmp_path)
    info["cases"].pop()
    records[1]["step"] = 2
    update()
    with pytest.raises(ValueError, match="timeline"):
        history.history(tmp_path, tmp_path)
    records[1]["step"] = 1
    update()
    (tmp_path / "later.npz").write_bytes(b"mismatched")
    (tmp_path / "stages.json").write_text(json.dumps(dict(later_sha256="00")))
    with pytest.raises(ValueError, match="Later arm splines"):
        history.history(tmp_path, tmp_path)
    saved.write_bytes(b"broken archive")
    with pytest.raises(ValueError, match="starting policy changed"):
        history.history(tmp_path, tmp_path)


def test_centered_grid_repeats_without_reading_arena_spots(profiles):
    from fit_g1_hold_center import positions

    t = positions(10, 123)
    assert t.shape == (1024, 2)
    np.testing.assert_array_equal(t, positions(10, 123))
    assert abs(t[:, 1]).max() <= 0.087
    assert t[:, 0].min() >= 1.975 and t[:, 0].max() < 3.225
    assert len(np.unique(t, axis=0)) == len(t)
    for power in (True, 9, 16):
        with pytest.raises(ValueError):
            positions(power, 23)


def test_ring_comparison_repeats_the_measured_frame_in_both_views(profiles):
    import render_g1_hold_corner as film

    frames = list(film.schedule())
    rows = [r for r in frames if r[1] + LIFT.start == film.FOCUS]
    assert [v[0] for v in rows] == [False, True]
    assert all(r[2] >= film.FPS for r in rows)
    assert all(
        0 <= j < LIFT.stop - LIFT.start and repeat > 0 for _, j, repeat in frames
    )
    assert film.PROFILE in profiles.groups("corners", "development")[0]


@pytest.mark.parametrize("fit", ["tips", "middle", "rubber"])
def test_sensor_gaps_and_sliding_match_native_contact_frames(tmp_path, profiles, fit):
    """Validate capsules at the actual contact point, including the end caps."""
    import os
    import xml.etree.ElementTree as ET
    from importlib.util import find_spec

    import g1_support_sensors as sensors
    import mujoco as mj
    from mujoco import rollout

    from embodiedforge.basketball import tip_motion
    from embodiedforge.basketball.adaptive_fit import _initial
    from embodiedforge.basketball.hand_geometry import PATCHES, HandFit
    from embodiedforge.basketball.scene import SOLES, scene_xml

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires the local G1 XML")
    root = scene_xml(
        form="adaptive",
        cradle=True,
        middle_capsule=fit == "middle",
        distal_capsules=HandFit.RUBBER if fit == "rubber" else False,
    )
    source = tmp_path / "court.xml"
    source.write_bytes(ET.tostring(root))
    trial = profiles.draw("high", 7)
    model = sensors.instrumented_profile(
        source,
        trial.dynamics,
        trial.shift[0],
        trial.shift[1:],
        motion=True,
        arms=True,
        soles=True,
    )
    initial, base = _initial(model, trial.positions[:1])
    steps = 166
    u = base[np.maximum(0, np.arange(steps) - trial.delay[0])]
    data = mj.MjData(model)
    path, readings = rollout.rollout(model, data, initial, u)
    x = np.concatenate((initial, path[0, :-1]))
    patches = sensors.patch_forces(readings[0])[..., : len(PATCHES)]
    normal, tangent, _, _ = tip_motion.velocities(
        model, x[:, 1:], u, patches @ sensors.GROUPS, steps=steps, patches=patches
    )
    active = normal > 1.0e-6
    assert np.all(active.any(axis=0))
    velocity, gap = sensors.tip_motion(model, readings[0])
    np.testing.assert_allclose(velocity[active], tangent[active], atol=1e-10, rtol=0)
    # Check every tip, including those for which there is no contact frame.
    ball, *tips = [model.geom(name).id for name in sensors.MOTION_GEOMS]
    for t, state in enumerate(x):
        data.qpos[:] = state[1 : 1 + model.nq]
        data.qvel[:] = state[1 + model.nq :]
        mj.mj_fwdPosition(model, data)
        expected = [mj.mj_geomDistance(model, data, ball, g, 1.0, None) for g in tips]
        np.testing.assert_allclose(gap[t].ravel(), expected, rtol=0, atol=1e-10)
    arms = sensors.arm_gaps_mm(readings[0, :, : -6 * len(SOLES)])
    assert arms.shape[0] == steps and np.isfinite(arms).all()
    if fit != "tips":
        with pytest.raises(ValueError, match="axes"):
            sensors.tip_motion(model, readings[0, :, : sensors.MOTION_END])


def test_hold_arena_selection_keeps_weak_rows_and_ranked_extremes(profiles):
    import audit_g1_hold_arena as arena
    import evaluate_g1_hold as evaluate

    keys = sorted(set(evaluate.MINIMA + evaluate.MAXIMA + evaluate.MEANS))
    scores = np.ones((2, 28), dtype=[(k, "f8") for k in keys])
    scores["guard_n"] = 0.0
    scores["speed"] = scores["demand"] = 0.7
    scores[1, 8]["six_n"] = 0.07
    scores[1, 20]["six_n"] = 0.1
    scores[1, 20]["pair_n"] = 0.03
    scores[0, 7]["demand"] = 1.0
    scores[0, 8]["pair_speed_mm_s"] = 30.0
    sel = arena.choose(scores, 1, 0)
    assert set(sel) == {0, 7, 8, 36, 48}
    assert "failure/weak_six" in sel[48] and "failure/weak_pair" in sel[48]
    assert "six_n" not in sel[48] and "pair_n" in sel[48]
    assert "failure/saturation" in sel[7]
    assert evaluate.summary(scores)["any_failure"] == 3
    assert arena.choose(scores, 2, 12, 42) == arena.choose(scores, 2, 12, 42)
    for a, b in [(True, 0), (1, -2), (0, 4)]:
        with pytest.raises(ValueError):
            arena.choose(scores, a, b)


def test_hold_followup_keeps_whole_profiles_out_of_calibration(profiles):
    import evaluate_g1_hold as evaluate
    import g1_hold_followup as more

    known = {name: set() for name in more.KINDS}
    for split, total in zip(profiles.SPLITS, (6144, 1536, 4608), strict=True):
        cases = evaluate.select(split, more.KINDS)
        assert sum(map(len, cases.values())) == total
        for kind, ids in cases.items():
            assert len(set(ids)) == len(ids)
            assert known[kind].isdisjoint(ids)
            known[kind].update(ids)
            x = evaluate.draw(kind, ids[-1], split)
            assert x.targets.shape == (28, 2)
            assert x.positions.shape == (28, 3)
            if split != "train":
                with pytest.raises(ValueError):
                    evaluate.draw(kind, ids[0], "train")
    with pytest.raises(ValueError):
        evaluate.select("development", ["pressure", "pressure"])


def test_hold_movie_expands_repeated_frames_and_freezes(profiles):
    import review_g1_hold as player

    report = dict(
        frames=9,
        plan=[
            dict(first=0, count=6, start_tick=168, stop_tick=174, stride=2, repeat=2),
            dict(first=6, count=3, tick=97),
        ],
    )
    assert player.timeline(report) == [
        (0, 168),
        (0, 168),
        (0, 170),
        (0, 170),
        (0, 172),
        (0, 172),
        (1, 97),
        (1, 97),
        (1, 97),
    ]
    with pytest.raises(ValueError, match="Missing video"):
        player.timeline(dict(report, frames=10))
    report["plan"][1]["first"] = 7
    with pytest.raises(ValueError, match="gap"):
        player.timeline(report)
    report["plan"][0]["repeat"] = 1
    with pytest.raises(ValueError, match="Invalid simulation"):
        player.timeline(report)


def test_hold_movie_uses_tip_rows_and_rejects_a_shifted_queue(profiles, tmp_path):
    import review_g1_hold as player

    path = tmp_path / "hands.csv"
    head = "spot,tick,time_ms,command_tick,left_index_n,left_index_tip_n,left_middle_tip_n,left_ring_tip_n,right_index_tip_n,right_middle_tip_n,right_ring_tip_n\n"
    data = "A,0,0,0,99,1,2,3,4,5,6\nA,1,2,1,99,7,8,9,10,11,12\n"
    path.write_text(head + data)
    x = player.forces(path, ["A"], 2)
    np.testing.assert_array_equal(x, np.arange(1, 13).reshape(1, 2, 2, 3))
    for bad in [
        data.replace("2,1,99", "2,0,99"),
        data[: data.index("\n") + 1],
        data + data,
        data.replace("11,12", "11,nan"),
    ]:
        path.write_text(head + bad)
        with pytest.raises(ValueError):
            player.forces(path, ["A"], 2)
    local = player.page({"a": "</script>"})
    portable = player.page({"a": 1}, standalone=True)
    assert 'href="../learning/report.json"' in local and r"\u003c/script>" in local
    assert (
        'href="learning/report.json"' in portable
        and "__TRAINING_ROOT__" not in portable
    )


def test_hold_surface_counts_one_weak_tip_and_ignores_unloaded_samples(profiles):
    import audit_g1_hold_surface as surface

    table = np.zeros(
        (1, surface.STOP, 2, 5),
        dtype=[
            ("normal_n", "f8"),
            ("visible", "?"),
            ("mesh_mm", "f8"),
            ("collider_mm", "f8"),
            ("speed_mm_s", "f8"),
        ],
    )
    table["mesh_mm"] = 8.0
    first = table[0, 140, 1, 1]
    first["normal_n"], first["mesh_mm"], first["speed_mm_s"] = 0.1, 0.001, 150.0
    second = table[0, 141, 1, 0]
    second["normal_n"], second["mesh_mm"], second["speed_mm_s"] = 0.3, -0.2, 50.0
    second["visible"] = True
    with pytest.raises(ValueError, match="Missing loaded"):
        surface.describe(table)
    first["visible"] = True
    result = surface.describe(table)
    assert result["samples"] == 2 and result["positive"] == 1
    assert result["max_mesh_mm"] == 0.001
    assert result["mean_pair_travel_mm"] == pytest.approx(0.1)
    assert result["mean_weighted_mm_s"] == pytest.approx(75.0)


def test_fitted_hold_lift_splines_match_training_movie(profiles):
    import g1_arm_handoff as arm
    import g1_hold_history as history
    import g1_hold_loss as fit

    basis = fit.design()
    assert basis.shape[1:] == (29, 294)
    weights = np.random.default_rng(601).normal(size=basis.shape[-1])
    wave = basis @ weights
    replay = history.expand(np.stack([0 * weights, weights]))
    np.testing.assert_allclose(
        wave[fit.FIRST : arm.STEPS, arm.ARM], replay[1], atol=1e-14
    )
    assert not wave[: fit.FIRST].any()
    assert not wave[:, :15].any()
    assert not wave[arm.STEPS :].any()
    keys = [(kind, i, slot) for kind, i, slots in fit.CASES for slot in slots]
    assert len(keys) == len(set(keys)) == 38
    assert all(
        kind == "center" or any(i in r for r in profiles.groups(kind, "train"))
        for kind, i, _ in keys
    )


def test_grasp_box_bounds_include_capsule_interiors_and_endpoints(profiles):
    import audit_g1_grasp_clearance as grasp

    shapes = grasp.Capsules()
    center, half = shapes.domain()
    rng = np.random.default_rng(2037)
    centers = np.vstack(
        [
            center + rng.uniform(-1, 1, (40, 3)) * half,
            shapes.base,
            shapes.end,
            (shapes.base + shapes.end) * 0.5,
        ]
    )
    half = np.array([8.3, 1.2, 5.7])
    low, high = shapes.intervals(centers, half)
    for delta in np.vstack([grasp.SIGNS, rng.uniform(-1, 1, (16, 3))]):
        points = centers + delta * half
        for j, (a, b, radius) in enumerate(
            zip(shapes.base, shapes.end, shapes.radii, strict=True)
        ):
            # Independent point-to-segment distance using the cross product.
            if np.array_equal(a, b):
                d = np.linalg.norm(points - a, axis=1)
            else:
                direction = (b - a) / np.linalg.norm(b - a)
                d = np.linalg.norm(np.cross(points - a, direction), axis=1)
                left = (points - a) @ direction < 0
                right = (points - b) @ direction > 0
                d[left] = np.linalg.norm(points[left] - a, axis=1)
                d[right] = np.linalg.norm(points[right] - b, axis=1)
            assert np.all(low[:, j] <= d - radius)
            assert np.all(high[:, j] >= d - radius)
    assert shapes.possible(np.array([[90.29, 134.28, 4.19]]), np.zeros(3)).item()
    assert not shapes.possible(np.array([[90.0, 120.0, 4.0]]), np.zeros(3)).item()


def test_grasp_bound_checks_both_visible_hands_and_fails_closed(profiles):
    import audit_g1_grasp_clearance as grasp

    class Region:
        def __init__(self, minimum):
            self.minimum = minimum

        def gap(self, x):
            return np.full(len(x), self.minimum, dtype=float)

    result = grasp.bound((Region(8), Region(5)))
    assert grasp.CLEARANCE < result["proximal_lower_bound_mm"] <= 5
    with pytest.raises(ArithmeticError, match="unresolved|Inconclusive"):
        grasp.bound((Region(9), Region(0)))


def test_gallery_checks_hold_teacher_weights_and_rendered_session(
    profiles, tmp_path, monkeypatch
):
    import json

    import review_g1_distal as gallery
    import review_g1_hold as player

    from embodiedforge.runtime.hashing import file_sha256

    runs = [{"path": "start"}]
    root = tmp_path / "hold"
    archive = root / "history"
    archive.mkdir(parents=True)
    teacher = tmp_path / "start/base/deploy/policy.onnx"
    teacher.parent.mkdir(parents=True)
    teacher.write_bytes(b"initial")
    weights = archive / "weights.npz"
    weights.write_bytes(b"apg")
    report = dict(
        teacher_sha256=file_sha256(teacher), weights_sha256=file_sha256(weights)
    )
    (archive / "history.json").write_text(json.dumps(report))
    payload = {"title": "<training>"}
    monkeypatch.setattr(player, "session", lambda p: payload if p == root else None)
    html = root / "entry/review.html"
    html.parent.mkdir()
    assert gallery.hold_link(tmp_path, runs, None) is None
    with pytest.raises(ValueError, match="local"):
        gallery.hold_link(tmp_path, runs, "../hold")
    for invalid in ([], runs * 2):
        with pytest.raises(ValueError, match="teacher"):
            gallery.hold_link(tmp_path, invalid, "hold")
    html.write_text(player.page(payload, standalone=True))
    with pytest.raises(ValueError, match="Rebuild"):
        gallery.hold_link(tmp_path, runs, "hold")
    html.write_text(player.page(payload))
    link = gallery.hold_link(tmp_path, runs, "hold")
    assert link == "hold/entry/review.html"
    assert link in gallery.page(runs, hold=link)
    with pytest.raises(ValueError, match="offline"):
        gallery.page(runs, standalone=True, hold=link)
    weights.write_bytes(b"other")
    with pytest.raises(ValueError, match="weights"):
        gallery.hold_link(tmp_path, runs, "hold")


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_guide_liftoff_resolves_substeps_through_all_returns(factor):
    from embodiedforge.basketball.finger_loads import guide_signals

    loads = np.zeros((3, 84 * factor))
    loads[0, : 21 * factor] = 1.0
    loads[1, 2 * factor : 21 * factor] = 1.0
    loads[1, 21 * factor + 1 : 21 * factor + 3] = [3.0, 9.0]
    loads[1, 42 * factor] = 1.0e-6
    loads[1, 43 * factor] = 5.0
    little = loads.copy()
    ring = np.zeros_like(loads)
    little[1, 43 * factor] = 0.0
    ring[1, 43 * factor] = 5.0
    stats = guide_signals(loads, ring, little, substeps=factor, include_peak=True)
    np.testing.assert_array_equal(stats["guide_recontacts"], [0, 2, 0])
    np.testing.assert_array_equal(stats["guide_return_peak_n"], [0.0, 9.0, 0.0])
    np.testing.assert_array_equal(stats["early_guide_min_n"], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        stats["last_guide_tick"], [21.0 - 1.0 / factor, 43.0, -1.0]
    )
    np.testing.assert_array_equal(
        stats["guide_little_only_ms"], [42.0, 38.0 + 4.0 / factor, 0.0]
    )
    np.testing.assert_allclose(
        stats["guide_little_impulse_mns"],
        [42.0, 38.0 + 2.0 * (12.0 + 1.0e-6) / factor, 0.0],
    )
    if factor == 1:
        assert "guide_return_peak_n" not in guide_signals(loads, ring, little)
    with pytest.raises(ValueError):
        guide_signals(loads[:, :17], ring[:, :17], little[:, :17], substeps=factor)
    for invalid in (True, 0, 3, 1.0, np.bool_(False)):
        with pytest.raises(ValueError):
            guide_signals(loads, ring, little, substeps=invalid)


def test_hold_rechecks_guide_returns_in_the_arena_and_reads_old_scores(profiles):
    import audit_g1_hold_arena as arena
    import evaluate_g1_hold as evaluate

    keys = sorted(set(evaluate.MINIMA + evaluate.MAXIMA + evaluate.MEANS))
    scores = np.ones(
        (2, 28),
        dtype=[(k, "f8") for k in keys + ["guide_recontacts", "guide_return_peak_n"]],
    )
    scores["speed"] = scores["demand"] = 0.8
    scores["guide_recontacts"] = scores["guide_return_peak_n"] = scores["guard_n"] = 0.0
    scores[1, 24]["guide_recontacts"] = 2
    scores[1, 24]["guide_return_peak_n"] = 116.0
    old = evaluate.summary(scores[keys])
    assert old["any_failure"] == 0 and "guide_recontact" not in old["failures"]
    current = evaluate.summary(scores)
    assert current["any_failure"] == 1 and current["failures"]["guide_recontact"] == 1
    assert current["maxima"]["guide_return_peak_n"] == 116.0
    sel = arena.choose(scores, 1, 0)
    assert "failure/guide_recontact" in sel[52] and "guide_return_peak_n" in sel[52]
