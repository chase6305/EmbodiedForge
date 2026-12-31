"""Checks for the contact camera and native-step training review."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def viewer(monkeypatch):
    for package in ("casadi", "mujoco", "torch", "scipy", "trimesh", "PIL"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import review_g1_distal

    return review_g1_distal


def test_balance_film_labels_the_actual_parent_without_retiming(viewer):
    import render_g1_distal_policy as movie

    def plan(first):
        updates = [
            dict(stage=key, step=i)
            for i, key in enumerate(
                ("source", first, "aim", "refined", "robust", "entry", "export")
            )
        ]
        frames = list(movie.schedule(updates, 10, [681, 699]))
        label = movie.describe(updates[0], rebalance=movie.rebalanced(updates))
        assert label == next(f.mark for f in frames if f.mode == "updates")
        return label, [(f.mode, f.tick, f.count, f.index) for f in frames]

    handoff, before = plan("arm_close")
    balanced, after = plan("arm_balance")
    assert (handoff, balanced) == ("双臂联训前", "双指调力前")
    assert before == after


def test_paired_review_selects_extremes_and_the_largest_clearance_loss(viewer):
    import render_g1_distal_comparison as movie

    def row(index, a, b):
        return dict(
            index=index,
            previous=dict(metrics=dict(clearance_lower_mm=a)),
            current=dict(metrics=dict(clearance_lower_mm=b)),
        )

    reports = dict(
        validation=dict(trials=[row(3, 4, 1.5), row(4, 9, 5), row(6, 0.1, 1.0)]),
        stress_validation=dict(
            trials=[row(7, -3, 3), row(9, -2, 1.2), row(10, -2, 1.2)]
        ),
    )
    cases = list(movie.cases(reports))
    assert [(stress, r["index"]) for _, stress, r in cases] == [
        (True, 7),
        (True, 9),
        (False, 4),
    ]
    reports["stress_validation"]["trials"][0] = row(7, -3, 1)
    assert len(list(movie.cases(reports))) == 2


def test_replay_handoff_collects_both_teachers_and_the_same_slot(viewer, monkeypatch):
    import render_g1_distal_comparison as movie

    calls = []
    seen = []
    batches = [
        np.zeros(movie.audit.SHOTS, dtype=movie.audit.samples.SAMPLE) for _ in range(2)
    ]
    for j, b in enumerate(batches):
        b["launch"]["state"][:, 0] = 100 * j + np.arange(len(b))

    def collect(source, teacher, index):
        calls.append((teacher, index))
        return batches[teacher]

    def arena(actor, shard, index, row, *, stress):
        seen.append((actor, row["state"][0]))
        return actor, dict(index=index)

    monkeypatch.setattr(movie.audit.challenge, "collect", collect)
    monkeypatch.setattr(
        movie.audit, "condition", lambda *a, **kw: ("shot", {"radius": 0.12})
    )
    monkeypatch.setattr(movie.audit, "arena", arena)
    args = (
        [(0, "before"), (1, "after")],
        None,
        dict(shard=10, index=32, previous={"index": 32}, current={"index": 32}),
        True,
    )
    result = movie.take(*args, separate=True)
    assert result == ("shot", 0.12, ["before", "after"])
    assert calls == [(0, 2561), (1, 2561)]
    assert seen == [("before", 4), ("after", 104)]
    batches[1]["launch"]["lag"][7] = 4
    with pytest.raises(ValueError, match="lag"):
        movie.take(*args, separate=True)
    calls.clear()
    seen.clear()
    movie.take(*args)
    assert calls == [(0, 2561)]
    assert seen == [("before", 4), ("after", 4)]


def test_paired_comparison_has_one_clock_for_two_different_rim_contacts(viewer):
    import render_g1_distal_comparison as movie

    plan = list(movie.schedule(2, 10, [728, 677]))
    assert all(r.index == 2 and r.count > 0 for r in plan)
    assert [r.mode for r in plan if r.mark] == ["close", "hands", "rim"]
    hands = [r for r in plan if r.mode == "hands"]
    rim = [r for r in plan if r.mode == "rim"]
    assert [r.tick for r in hands] == list(range(175, 303))
    assert [r.tick for r in hands if r.count > 1] == [238]
    assert [r.tick for r in rim] == list(range(631, 775))
    assert [r.tick for r in rim if r.count > 1] == [677, 728]
    for nearest in ([302, 300], [675, movie.STEPS - 45]):
        with pytest.raises(ValueError, match="rim"):
            list(movie.schedule(0, 10, nearest))
    with pytest.raises(ValueError, match="experiment"):
        movie.replay(Path("test/run"), "../previous")


def test_paired_comparison_rejects_changed_recording_or_timeline(viewer, monkeypatch):
    import render_g1_distal_comparison as movie

    meta = {"previous": "before", "frames": 100, "policy_sha256": "aa"}
    monkeypatch.setattr(movie, "replay", lambda *_: (meta, [], [], {}))
    for bad in (dict(meta, frames=99), dict(meta, policy_sha256="bb")):
        with pytest.raises(ValueError, match="differ"):
            viewer.comparison(Path("test/run"), bad)


def test_training_loads_use_delayed_native_ticks_and_separate_all_regions(viewer):
    before = np.arange(35 * 2 * len(viewer.REGIONS)).reshape(35, 2, -1).astype(float)
    after = before + 2
    spans = [
        [0, 0, "updates", -1],
        [1, 1, "hands", 21],
        [9, 1, "hands", 22],
        [10, 1, "hands", 23],
        [11, 1, "rim", 27],
    ]
    curve = viewer.paired_hands(spans, before, after)
    assert curve["first"] == 21 and curve["frames"] == [1, 9, 10]
    loads = np.asarray(curve["loads"])
    assert loads.shape == (2, 3, 2, 6)
    for i, r in enumerate((*viewer.TIPS, "thumb", "palm")):
        np.testing.assert_array_equal(
            loads[1, :, :, i], after[21:24, :, viewer.REGIONS.index(r)]
        )
    np.testing.assert_array_equal(loads[0].sum(-1), before[21:24].sum(-1))
    with pytest.raises(ValueError, match="timeline"):
        viewer.paired_hands(spans[:2] + spans[3:], before, after)
    with pytest.raises(ValueError, match="timeline"):
        viewer.paired_hands(spans, before, after[:23])
    before[22, 1, 2] = np.nan
    with pytest.raises(ValueError, match="force"):
        viewer.paired_hands(spans, before, after)


def test_training_tip_distance_is_checked_on_the_correct_finger_and_hand(viewer):
    region = np.zeros((2, 3, 2, 4))
    values = np.zeros((*region.shape, 3))
    values[..., 1:] = 1.2
    region[:, 1, 1, 0] = 7.5
    # A load on a proximal patch can coexist with an unloaded tip.
    values[1, 1, 1, 0] = [6.89, -0.356, -0.331]
    checked = viewer.checked_tips(values, region)
    np.testing.assert_array_equal(checked, values)
    for change in (
        [7.51, -0.2, -0.3],
        [4.0, 0.001, -0.4],
        [4.0, -0.4, 0.002],
        [0.0, np.nan, 0.0],
    ):
        bad = values.copy()
        bad[1, 1, 1, 0] = change
        with pytest.raises(ValueError, match="fingertip"):
            viewer.checked_tips(bad, region)
    with pytest.raises(ValueError, match="fingertip"):
        viewer.checked_tips(values, region[:, :, ::-1])


def test_transfer_uses_a_single_contact_replay_for_tips_and_totals(viewer, tmp_path):
    import json
    from types import SimpleNamespace

    from audit_g1_contact_mesh import contact_loads, measurements

    from embodiedforge.basketball.hand_geometry import contact_name
    from embodiedforge.runtime.hashing import file_sha256

    points = tmp_path / "points"
    points.mkdir()
    table = points / "points.csv"
    name = viewer.SPOTS[0].name
    table.write_text(
        "form,shot,side,time_ms,part,force_n,hand_gap_mm\n"
        f"adaptive,{name},left,0,middle,12.3221298,-0.7\n"
        f"adaptive,{name},left,2,middle,2.6,-0.3\n"
        f"adaptive,{name},left,2,middle_end,1.5,-0.3\n"
    )
    audit = dict(points_sha256=file_sha256(table), adaptive=dict(source="same-throw"))
    (points / "summary.json").write_text(json.dumps(audit))
    recorded = np.zeros((1, 2, 2, len(viewer.REGIONS)))
    j = viewer.REGIONS.index("middle")
    recorded[0, :, 0, j] = [12.322129567952235, 4.1]
    clip = SimpleNamespace(
        hand_region_loads_n=recorded,
        run=dict(form="adaptive", recordings=dict(policy=dict(sha256="same-throw"))),
    )
    gaps, tips, loads = contact_loads(tmp_path, clip, 0)
    np.testing.assert_array_equal(gaps[:, 0], [-0.7, -0.3])
    assert tips == measurements(tmp_path, clip, 0)[1]
    patch = contact_name("left", "middle")
    assert loads[0, 0, j] == tips[0][patch] == 12.3221298
    assert loads[1, 0, j] == 4.1 and tips[1][patch] == 2.6
    assert recorded[0, 0, 0, j] == 12.322129567952235
    recorded[0, 0, 0, j] -= 0.02
    with pytest.raises(AssertionError):
        contact_loads(tmp_path, clip, 0)


def test_offline_player_is_bound_to_one_controller(viewer):
    with pytest.raises(ValueError, match="one policy"):
        viewer.page([{}, {}], standalone=True)
    html = viewer.page([{"name": "<local>"}], standalone=True)
    assert '"standalone":true' in html
    assert "<local>" not in html
    assert "__DISTAL_DATA__" not in html


def test_off_axis_sphere_uses_its_true_cut(viewer):
    from render_g1_contact_section import Section, outline

    normal = np.array([0.6, 0.8, 0.0])
    tangent = np.array([0.8, -0.6, 0.0])
    pose = np.column_stack((tangent, normal, np.cross(tangent, normal)))
    point = np.array([0.9, 1.0, 1.1])
    frame = Section(-0.002, -0.001, 2.1, np.empty((0, 2, 2)), point, axes=pose)
    center = point + pose @ np.array([0.003, 0.001, 0.0008])
    circle = frame.sphere_cut(center, 1.0)
    np.testing.assert_allclose(circle, [3, 1, 0.6], atol=1e-12)
    with pytest.raises(ValueError, match="does not cross"):
        frame.sphere_cut(center, 0.75)
    with pytest.raises(ValueError, match="actual section"):
        outline(frame, 2, 0, sphere_color="#ff0000")
    with np.errstate(invalid="raise"):
        assert outline(frame, 2, 0, sphere_color="#ff0000", sphere=circle).size == (
            728,
            251,
        )
    with pytest.raises(ValueError, match="scale"):
        outline(frame, 0, 0)


def test_section_time_includes_both_holds_and_repeated_poses(viewer):
    chapters = [
        dict(
            first=0,
            last=4,
            focus=2,
            start_frame=0,
            focus_frame=57,
            last_frame=136,
            title="a",
        ),
        dict(
            first=2,
            last=6,
            focus=4,
            start_frame=160,
            focus_frame=162,
            last_frame=241,
            title="b",
        ),
    ]
    info = dict(frames=265, chapters=chapters)
    data = viewer.capture_timeline("section", info, None)
    ticks = np.array(data["ticks"])
    assert len(ticks) == 265 and data["marks"] == [["a", 57], ["b", 162]]
    assert (ticks[:56] == 0).all()
    assert (ticks[57:135] == 2).all()
    assert (ticks[136:160] == 4).all()
    assert ticks[160] == 2
    assert all(i == viewer.FOCUS for i in data["spots"])
    chapters[1]["focus_frame"] += 1
    with pytest.raises(ValueError, match="Misaligned"):
        viewer.capture_timeline("section", info, None)


def test_video_switches_between_spots_and_excludes_all_shots(viewer):
    run = dict(
        frames=7,
        chapters=[
            dict(name="opening", first=0, stop=8, step=3, hold=0, start_frame=0),
            dict(name="formation", first=4, stop=12, step=5, hold=1, start_frame=3),
            dict(name="hands", first=10, stop=11, step=1, hold=0, start_frame=6),
        ],
    )
    u = viewer.capture_timeline("clean", run, None)
    assert u["ticks"] == [0, 3, 6, 4, 9, 9, 10]
    assert u["spots"] == [viewer.LONG] * 3 + [-1] * 3 + [viewer.FOCUS]
    run["frames"] += 1
    with pytest.raises(ValueError, match="Misaligned"):
        viewer.capture_timeline("clean", run, None)


def test_inside_and_finger_roll_hold_clocks_differ(viewer):
    cfg = dict(
        frames=6, stop=4, hold=2, chapters=[dict(tick=2, focus_frame=2, title="x")]
    )
    assert viewer.capture_timeline("inside", cfg, None)["ticks"] == [0, 1, 2, 2, 2, 3]
    cfg["chapters"] = [
        dict(
            first=0,
            last=4,
            index=7,
            focus=dict(tick=2),
            start_frame=0,
            focus_frame=2,
            title="c",
        )
    ]
    u = viewer.capture_timeline("finger_roll", cfg, None)
    assert u["ticks"] == [0, 1, 2, 2, 3, 4]
    assert u["spots"] == [7] * 6


def test_full_hand_trial_population_and_sampler_identity(viewer, tmp_path):
    from types import SimpleNamespace

    import g1_distal_trials as trials
    import g1_rubber_trials as fitted

    from embodiedforge.basketball.scene import (
        DISTAL_CAPSULES_SHA256,
        RUBBER_CAPSULES_SHA256,
    )

    meta = dict(
        policy_sha256="test",
        checkpoint_sha256="anchor",
        court_sha256=DISTAL_CAPSULES_SHA256,
    )
    actor = SimpleNamespace(manifest=meta)
    (tmp_path / "manifest.json").write_text("{}")
    assert fitted.provenance(tmp_path, actor) == trials.provenance(tmp_path, actor)
    meta["court_sha256"] = RUBBER_CAPSULES_SHA256
    a = fitted.provenance(tmp_path, actor)
    assert (
        a["kind"] == "g1-rubber-trials" and a["court_sha256"] == RUBBER_CAPSULES_SHA256
    )
    assert a["collector_sha256"] != a["sampler_sha256"]
    for shard in (8, 9, 10, 11):
        with pytest.raises(ValueError, match="reserved"):
            fitted.load(tmp_path, actor, tmp_path, shard, stress=True)
    from fit_g1_distal_policy import selection

    for shard in (3, 4, 15, 16):
        with pytest.raises(ValueError):
            selection(tmp_path, tmp_path, actor, shard)
    meta["court_sha256"] = "other"
    with pytest.raises(ValueError, match="calibrated"):
        fitted.provenance(tmp_path, actor)
