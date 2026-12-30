"""A visibly overlapping finger may already have released its load."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def sample():
    from audit_g1_fine_detach import FORMAT

    forces = np.zeros((1, 60, 2, 5))
    # The controller presses the left ring finger twice. Only the unforced
    # samples following the last run count as post-release overlap.
    forces[0, [16, 17, 19], 0, 2] = 2
    forces[0, 20, 1, 0] = 1
    gaps = np.ones((*forces.shape, 2))
    gaps[forces > 0] = [-0.9, -0.8]
    gaps[0, [15, 18, 20, 21, 22], 0, 2] = [
        [-0.06, 0.001],
        [-0.03, -0.02],
        [-0.8, -0.76],
        [-0.2, -0.19],
        [-0.01, 0.004],
    ]
    gaps[0, 23, 0, 4] = [-0.04, 0.12]
    contacts = np.zeros(forces.shape, dtype=FORMAT)
    hit = gaps[..., 1] < 0
    contacts["state"][~hit] = -1
    contacts["state"][hit] = 4
    contacts["mm"][hit] = gaps[..., 1][hit]
    contacts["normal_n"] = forces
    contacts["speed_m_s"][0, [18, 20, 21], 0, 2] = [-0.04, 0.055, 0.11]
    return gaps, forces, contacts


def test_separation_ignores_preload_and_earlier_force_gaps():
    from audit_g1_fine_distance import statistics

    gaps, forces, _ = sample()
    report = statistics(gaps, forces)
    assert report["loaded"] == 4
    assert report["loaded_visible_gaps"] == report["loaded_collider_gaps"] == 0
    assert report["unloaded_overlap"] == 6
    assert report["never_loaded"] == 1
    assert report["unloaded_before"] == 1
    assert report["unloaded_after"] == 3
    assert report["unloaded_collider_overlap"] == 3
    assert report["latest_overlap_ms"] == 1.5
    assert report["after_deepest"]["digit"] == "ring"
    assert report["after_deepest"]["ms"] == 10
    assert report["after_deepest"]["normal_n"] == 0
    gaps[0, 20, 0, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        statistics(gaps, forces)


def test_solver_motion_is_read_only_on_active_constraints():
    from audit_g1_fine_detach import explain

    gaps, forces, contacts = sample()
    result = explain(gaps, contacts, forces)
    assert result["contacts"] == 7
    assert result["unloaded_mesh_only"] == 3
    assert result["approaching"] == 1
    assert result["separating"] == 2
    assert result["unloaded_after"] == result["separating_after"] == 2
    assert result["deepest_speed_m_s"] == 0.055
    contacts["state"][0, 20, 0, 2] = -1
    with pytest.raises(AssertionError):
        explain(gaps, contacts, forces)
    with pytest.raises(ValueError):
        explain(gaps[:, 1:], contacts, forces)


def test_frame_map_starts_at_the_first_unloaded_tick_and_retains_every_step():
    pytest.importorskip("PIL")
    from audit_g1_fine_distance import INDEX, statistics
    from render_g1_fine_detach import schedule

    gaps, forces, _ = sample()
    hand = np.zeros_like(forces)
    hand[..., INDEX] = forces
    events = statistics(gaps, forces)
    chapters, total = schedule(events, {"distal": hand}, gaps)
    assert len(chapters) == 2
    first, second = chapters
    assert first["unloaded"] == 20
    assert first["separated"] == 23
    assert second["unloaded"] == second["separated"] == 21
    assert second["first"] == first["stop"]
    assert total == second["stop"]
    for chapter in chapters:
        frames = [tick for tick, n in chapter["frames"] for _ in range(n)]
        assert len(frames) == chapter["stop"] - chapter["first"]
        assert frames[chapter["focus"] - chapter["first"]] == chapter["unloaded"]
        np.testing.assert_array_equal(np.unique(np.diff(frames)), [0, 1])
    events["after_deepest"]["ms"] = 9.5
    with pytest.raises(ValueError, match="Unmatched"):
        schedule(events, {"distal": hand}, gaps)


def test_fingertip_force_is_oriented_on_the_ball():
    from types import SimpleNamespace

    from audit_g1_fine_shear import resolve

    c = SimpleNamespace(dim=3, frame=np.eye(3), friction=[0.5, 0.5])
    force = np.array([10, 0, -3, 0, 0, 0])
    speed = np.array([0.1, 0.7])
    value = resolve(c, force, speed, True, 0.5)
    np.testing.assert_allclose(value, [[10, 0, 0], [0, 0, -3], [0, 0.1, 0.7]])
    np.testing.assert_allclose(resolve(c, force, speed, False, 0.5), -np.array(value))
    c.friction[1] = 0.8
    with pytest.raises(ValueError, match="isotropic"):
        resolve(c, force, speed, False, 0.5)


def test_shear_force_matches_velocity_and_ignores_unloaded_tips():
    import base64

    from audit_g1_fine_distance import INDEX
    from audit_g1_fine_shear import validate
    from review_g1_fine_shot import pack_shear

    distal = np.zeros((1, 2, 2, 5))
    distal[0, 0, 1, INDEX[0]] = 5
    force = np.zeros((1, 2, 2, 3))
    force[0, 0, 1, 2] = 2
    motion = np.zeros((1, 2, 2, 3))
    motion[0, 0, 0, 1] = 0.3
    hand = dict(
        distal=distal,
        hands=distal.sum(-1),
        force=force,
        inferred=force.sum(2),
        tangent=motion,
    )
    data = np.zeros((*distal.shape, 4))
    data[0, 0, 1, 0] = [4, -2, 2.5, 0.3]
    data[0, 1, 1, 0, 3] = 0.2
    ratio = validate(data, hand, 0.5)
    assert ratio.sum() == 1
    packed = base64.b64decode(pack_shear(data, distal[..., INDEX], 0.5))
    np.testing.assert_allclose(np.frombuffer(packed, dtype="<f4"), [4, -2, 2.5, 0.3, 1])
    data[0, 0, 1, 0, 2] = 2.51
    with pytest.raises(ValueError, match="friction cone"):
        validate(data, hand, 0.5)
    data[0, 0, 1, 0] = [4, 2, 2.5, 0.3]
    with pytest.raises(AssertionError):
        validate(data, hand, 0.5)
    data[0, 0, 1, 0] = [4, -2, 2.5, 0.6]
    with pytest.raises(AssertionError):
        validate(data, hand, 0.5)


def test_radius_recompilation_changes_only_the_ten_tip_sizes():
    import mujoco as mj
    from audit_g1_fine_radius import DIGITS, shifted

    assert len(set(DIGITS)) == 10
    shapes = "".join(
        f'<geom name="{name}" type="capsule" size="0.002 0.004" pos="0 {i} 0"/>'
        for i, name in enumerate(DIGITS)
    )
    xml = f'<mujoco><worldbody>{shapes}<geom name="ball" type="sphere" size=".12"/></worldbody></mujoco>'
    ref = mj.MjModel.from_xml_string(xml)
    change = shifted(xml, ref, 50)
    for name in DIGITS:
        assert ref.geom(name).size[0] == 0.002
        np.testing.assert_allclose(
            change.geom(name).size, [0.00205, 0.004, 0], rtol=0, atol=1e-15
        )
    np.testing.assert_array_equal(ref.geom("ball").size, change.geom("ball").size)
    with pytest.raises(ValueError, match="offset"):
        shifted(xml, ref, True)


def test_visual_ray_and_physical_radius_use_separate_distances():
    from audit_g1_fine_radius import surface_probe

    pts = np.array([[0.5, 1, 1, 0.11, 0.012, 0.037], [1.0, 0, 2, 0.08, -0.1, -0.085]])
    s = surface_probe(pts, {}, 50)
    assert s["visible_gaps"] == 1
    assert s["worst_gap_load"]["digit"] == "index"
    assert s["worst_gap_load"]["side"] == "right"
    assert s["worst_gap_load"]["n"] == 0.11
    assert s["worst_gap_load"]["collider_mm"] == pytest.approx(-0.013)
    assert pts[0, -1] == 0.037
    with pytest.raises(ArithmeticError, match="collider"):
        surface_probe(pts, {}, 20)


def test_radius_pairs_match_by_clock_and_count_shots_separately(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    import audit_g1_fine_radius as probe
    from review_g1_fine_shot import paired_radius

    monkeypatch.setattr(probe, "OFFSETS", (0,))

    def summarize(rows):
        assert len(rows) == 64
        return dict(
            mean_sliding_mm=np.mean(
                [row["slip"]["through_release_mm"] for row in rows]
            ),
            visible_mm=[-0.02, 0.02],
            peak_digit_n=4.2,
            swishes=63,
            confirmed=sum(row["probe"]["above_threshold"] for row in rows),
        )

    monkeypatch.setattr(probe, "summarize", summarize)
    studies = {}
    for tag in ("before", "after"):
        for ticks, factor in ((0, 4), (3, 4), (0, 2), (3, 2)):
            group = [
                dict(
                    slip=dict(through_release_mm=10 + (tag == "before" and i % 3 != 0)),
                    probe=dict(above_threshold=5 if i == 2 else 0),
                )
                for i in range(16)
            ]
            studies[tag, ticks, factor] = dict(
                spots=list(range(16)), records={"0": dict(shots=group)}
            )
    (a,) = paired_radius(studies)
    assert a["pairs"] == 64 and a["reduced"] == 40
    assert a["after"]["strong"] == 4 and a["after"]["gaps"] == 20
    assert a["before"]["mm"] == 10.625 and a["after"]["mm"] == 10
    last = studies.pop(("before", 3, 2))
    assert paired_radius(studies) == []
    studies["before", 3, 2] = last
    last["spots"].reverse()
    with pytest.raises(ValueError, match="Unpaired"):
        paired_radius(studies)
    last["spots"].reverse()
    last["records"]["0"]["shots"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        paired_radius(studies)


@pytest.mark.parametrize("step_ms", [0.5, 1.0])
def test_load_window_preserves_time_across_unloaded_steps(step_ms):
    from audit_g1_fine_load import NAMES, TIPS, compare, loads, measures

    digit = TIPS.index("index")
    length = round(40 / step_ms)
    times = np.arange(length) * step_ms
    points = np.array(
        [[ms, 1, digit, 24, -0.2, -0.3] for ms in times if ms < 5 or ms >= 35]
    )
    full = loads(points, step_ms, length)
    observed = measures(full, step_ms)
    finger = observed["right_index"]
    assert finger["peak_n"] == 24 and finger["active_ms"] == 10
    assert finger["normal_integral_ns"] == pytest.approx(0.24)
    assert finger["max_10ms_n"] == 12
    assert finger["max_30ms_n"] == 4
    assert all(
        observed[name]["active_ms"] == 0 for name in NAMES if name != "right_index"
    )
    pair = dict(before=observed, after=measures(0.5 * full, step_ms))
    stats = compare([pair])
    assert stats["right_index"]["active_ms"]["decreased"] == 0
    assert stats["right_index"]["peak_n"]["decreased"] == 1
    with pytest.raises(ValueError, match="Repeated"):
        loads(np.vstack([points[:1], points]), step_ms, length)
    invalid = points.copy()
    invalid[-1, 0] += 0.5 * step_ms
    with pytest.raises(ValueError, match="clock"):
        loads(invalid, step_ms, length)
    invalid[-1, 0] = length * step_ms
    with pytest.raises(ValueError, match="clock"):
        loads(invalid, step_ms, length)


def test_stage_table_rejects_a_different_parent_or_contact_comparison(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    import audit_g1_fine_load as force
    import review_g1_fine_shot as review

    root = tmp_path / "shot"
    (root / "stages").mkdir(parents=True)
    origin, final = root / "origin", root / "arena"
    assert review.training_effect(root, None, final) == []
    paths = [origin, root / "stages/traction", root / "stages/delay", final]
    models = ["clearance", "traction", "delay", "finish"]
    values = [6, 5, 7, 4]
    files = {}

    def compare(a, b):
        return dict(
            summary={
                "right_index": {
                    "max_30ms_n": {"mean": [paths.index(a), paths.index(b)]}
                }
            }
        )

    for i, (folder, name) in enumerate(zip(paths, models, strict=True)):
        shot = dict(
            slip=dict(through_release_mm=values[i]),
            swish=True,
            radial_cm=0.5,
            peak_digit_n=34,
        )
        records = {key: dict(shots=[dict(shot=shot)] * 16) for key in force.CLOCKS}
        files[folder / "run.json"] = dict(records=records, frozen=name, source=name)
        files[tmp_path / name / "frozen.json"] = dict(deploy=name, parent=models[i - 1])
    for i, key in enumerate(["D17_D19", "D19_D20", "D20_D21"]):
        files[root / "stages" / key / "run.json"] = compare(paths[i], paths[i + 1])
    monkeypatch.setattr(review, "controller", lambda p: p.name)
    monkeypatch.setattr(review, "read", files.__getitem__)
    monkeypatch.setattr(force, "evaluate", compare)
    rows = review.training_effect(root, origin, final)
    assert [r["reduced"] for r in rows[1:]] == [64, 0, 64]
    assert [r["index_30ms_n"] for r in rows] == [0, 1, 2, 3]
    files[root / "stages/D20_D21/run.json"] = {}
    with pytest.raises(ValueError, match="intermediate load"):
        review.training_effect(root, origin, final)
    files[tmp_path / "delay/frozen.json"]["parent"] = "clearance"
    with pytest.raises(ValueError, match="lineage"):
        review.training_effect(root, origin, final)
