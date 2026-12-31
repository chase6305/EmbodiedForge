"""The post-release court must never supply a launch force or observation."""

import os
import xml.etree.ElementTree as ET
from importlib.util import find_spec

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.10")


def test_cord_length_preserves_release_xml():
    from embodiedforge.basketball.court import KNOTS, _cord_length

    # Unfused accumulation gives 0.09351618536530215 on this strand.
    assert str(_cord_length(KNOTS[0] - KNOTS[12])) == "0.09351618536530217"


def _drop_court(court):
    from embodiedforge.basketball.court import configure
    from embodiedforge.basketball.scene import BALL_MASS, BALL_RADIUS, DT, _court

    root = ET.Element("mujoco")
    ET.SubElement(root, "option", timestep=str(DT), cone="elliptic")
    world = ET.SubElement(root, "worldbody")
    _court(world)
    inertia = 2 * BALL_MASS * BALL_RADIUS**2 / 3
    world.find("body/inertial").attrib.update(
        mass=str(BALL_MASS), diaginertia=" ".join([str(inertia)] * 3)
    )
    configure(root, court)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def test_ball_floor_rebound_across_impact_phases():
    from embodiedforge.basketball.scene import BALL_RADIUS, DT, GRAVITY

    with pytest.raises(ValueError, match="court"):
        _drop_court("bad-profile")
    original = _drop_court("original")
    bounce = _drop_court("bounce")
    np.testing.assert_array_equal(bounce.geom_solref, original.geom_solref)
    np.testing.assert_array_equal(bounce.geom_friction, original.geom_friction)
    assert original.npair == 0 and bounce.npair == 1
    assert set(bounce.pair_geom1) | set(bounce.pair_geom2) == {
        bounce.geom("floor").id,
        bounce.geom("ball").id,
    }
    for substep in np.linspace(0, DT, 12, endpoint=False):
        d = mj.MjData(bounce)
        d.qpos[:3] = [2, 0, 1.8 + BALL_RADIUS - 0.5 * GRAVITY * substep**2]
        d.qvel[2] = -GRAVITY * substep
        mj.mj_step(bounce, d, nstep=340)
        assert d.qvel[2] > 0
        mj.mj_step(bounce, d, nstep=round(d.qvel[2] / GRAVITY / DT))
        assert 1.26 < d.qpos[2] + BALL_RADIUS < 1.34


@pytest.mark.parametrize("substeps", [1, 2, 4])
def test_net_trace_integrates_impulses_on_the_physics_clock(substeps):
    from embodiedforge.basketball.court import NetTrace
    from embodiedforge.basketball.scene import DT

    model = _drop_court("arena")
    model.opt.timestep = DT / substeps
    trace = NetTrace(model, 16 * substeps, False)
    poses = np.zeros((16 * substeps + 1, 84))
    trace.touch(4 * substeps, 1e-6, -0.002)
    for k in range(5 * substeps, 13 * substeps):
        trace.touch(k, 2.5, -0.0003)
        trace.touch(k, 0.75, -0.0004)
    poses[13 * substeps, 78:81] = [0.12, -0.14, -3.0]
    result = trace.finish(None, poses)
    assert result["first_contact_s"] == pytest.approx(5 * DT)
    assert result["last_contact_s"] == pytest.approx(13 * DT - DT / substeps)
    assert result["normal_impulse_ns"] == pytest.approx(8 * DT * 3.25)
    assert result["max_overlap_mm"] == pytest.approx(0.4)
    assert result["outgoing_velocity_m_s"] == [0.12, -0.14, -3.0]


def test_strands_are_pinned_and_react_only_to_the_ball():
    from embodiedforge.basketball.court import CORDS, KNOTS, NET_MASS, PINS

    m = _drop_court("arena")
    assert (m.nflexvert, m.nflexedge) == (84, 168)
    assert m.ntendon == len(CORDS) and m.nu == 0
    assert m.flex_conaffinity[0] == m.geom("ball").contype[0] == 1
    assert m.body_mass[2:].sum() == pytest.approx(NET_MASS)
    np.testing.assert_array_equal(m.flex_vertbodyid[:PINS], 0)
    free = mj.MjData(m)
    free.qpos[:3] = [1, 0, 3.6]
    d = mj.MjData(m)
    d.qpos[:3] = [0.065, 0, 3.6]
    for state in (free, d):
        mj.mj_step(m, state, nstep=220)
        np.testing.assert_allclose(state.flexvert_xpos[:PINS], KNOTS[:PINS], atol=1e-9)
        assert not state.warning.number.any()
    # Identical free fall until contact. The offset ball pushes the cords
    # apart and loses downward momentum in doing so.
    assert d.qvel[2] > free.qvel[2] + 0.1
    assert np.linalg.norm(d.flexvert_xpos - free.flexvert_xpos) > 0.05


@pytest.mark.skipif(
    not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None,
    reason="requires the G1 asset",
)
def test_net_recording_and_compact_replay():
    from embodiedforge.basketball.court import KNOTS, NQ, NV, knots
    from embodiedforge.basketball.hands import follow_metrics, wrist_turn
    from embodiedforge.basketball.motion import SPOTS, STEPS, place, reference
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import DT, build_scene

    m = build_scene(court="arena")
    bare = build_scene(court="bounce")
    spot = SPOTS[7]
    shot = replay(m, spot, record_net=True)
    counterfactual = replay(bare, spot, applied_controls=shot.commands)
    assert shot.metrics["swish"] and shot.metrics["motion_valid"]
    assert shot.states.shape == counterfactual.states.shape == (STEPS + 1, 84)
    assert counterfactual.net is None and "net" not in counterfactual.metrics
    net = shot.metrics["net"]
    assert net["normal_impulse_ns"] > 0 and net["cleared_below_net"]
    tick = round(net["first_contact_s"] / DT)
    assert shot.metrics["release_s"] < net["first_contact_s"] < net["last_contact_s"]
    np.testing.assert_allclose(
        shot.states[: tick + 1, 36:39],
        counterfactual.states[: tick + 1, 36:39],
        atol=2e-6,
    )
    assert (
        np.linalg.norm(shot.states[-1, 36:39] - counterfactual.states[-1, 36:39]) > 0.1
    )

    # Reconstruct the appended translational coordinates in an independent
    # rollout, including the last sample where mj_step leaves stale transforms.
    d = mj.MjData(m)
    d.qpos[:] = place(reference(m)[0], spot)
    release = shot.metrics["release_s"]
    samples = follow_metrics(m, shot.states, release)
    assert set(samples) == {"80", "120", "250", "550"}
    turn = wrist_turn(m, shot.states, release)
    with pytest.raises(ValueError, match="250 ms"):
        wrist_turn(m, shot.states[:200], release)
    measured = []
    with pytest.raises(ValueError, match="arm return"):
        follow_metrics(m, shot.states[:200], release)
    np.testing.assert_allclose(shot.net[0], KNOTS, rtol=0, atol=2e-7)
    for i, targets in enumerate(shot.commands):
        d.ctrl[:] = targets
        mj.mj_step(m, d)
        # The transforms after mj_step refer to the initial pose of step i.
        ms = str(round((i * DT - release) * 1000))
        if 0 <= int(ms) <= 250:
            tip = d.geom("right_hand_collision").xpos
            wrist = d.body("right_wrist_yaw_link").xpos
            measured.append(
                np.degrees(
                    np.arctan2((tip - wrist)[2], np.linalg.norm((tip - wrist)[:2]))
                )
            )
        if ms in samples:
            for side, pose in samples[ms].items():
                tip = d.geom(f"{side}_hand_collision").xpos
                wrist = d.body(f"{side}_wrist_yaw_link").xpos
                angle = np.degrees(
                    np.arcsin((tip - wrist)[2] / np.linalg.norm(tip - wrist))
                )
                assert pose["wrist_height_m"] == pytest.approx(wrist[2])
                assert pose["pad_height_m"] == pytest.approx(tip[2])
                assert pose["pad_elevation_deg"] == pytest.approx(angle)
        if i in (tick, tick + 23, STEPS - 1):
            np.testing.assert_allclose(
                shot.net[i + 1], knots(d.qpos), rtol=0, atol=2e-7
            )
            np.testing.assert_array_equal(
                shot.states[i + 1], np.r_[d.qpos[:NQ], d.qvel[:NV]]
            )
    below = np.flatnonzero(np.array(measured) < 0)
    assert turn["below_wrist_ms"] == (2 * below[0] if len(below) else None)
    rate = -np.diff(measured) / DT
    assert turn["peak_downward_deg_s"] == pytest.approx(max(0, rate.max()))
    assert turn["peak_end_ms"] == (2 * (rate.argmax() + 1) if rate.max() > 0 else None)


@pytest.mark.parametrize("factor", [2, 4])
def test_net_wrenches_account_for_linear_and_angular_motion(factor, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_fine_momentum import SOURCES, BallLoads

    from embodiedforge.basketball.court import NQ, NV
    from embodiedforge.basketball.scene import DT

    model = _drop_court("arena")
    model.opt.timestep = DT / factor
    d = mj.MjData(model)
    d.qpos[:3] = [0.065, 0.0, 3.6]
    d.qvel[3:6] = [0.22, -1.45, 0.03]
    n = 220 * factor
    rows = BallLoads(model, n, {}, {}, set())
    # The ball-only fixture has a free joint at offset zero. Pack its state,
    # leaving out all net coordinates just as in a full robot recording.
    x = np.zeros((n + 1, NQ + NV))
    regions = np.zeros((n, 2, 1))
    for i in range(n + 1):
        x[i, :7] = d.qpos[:7]
        x[i, NQ : NQ + 6] = d.qvel[:6]
        if i == n:
            break
        mj.mj_step(model, d)
        for k, c in enumerate(d.contact):
            if c.efc_address >= 0 and rows.ball in c.geom:
                rows.add(d, i, k)
    summary = rows.check(x, factor, regions, 1)
    assert summary["max_force_error_n"] < 2.0e-5
    assert summary["max_moment_error_nm"] < 3.0e-6
    net = SOURCES.index("net")
    assert rows.load[:, net].max() > 0
    assert rows.forces()[:, net, 2].max() > 0
    # A missing net force must not be confused with unassisted flight.
    rows.wrenches[:, net] = 0
    with pytest.raises(ArithmeticError, match="wrench"):
        rows.check(x, factor, regions, 1)
