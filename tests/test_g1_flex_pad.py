"""Mechanics and calibration contracts for the experimental G1 palm slide."""

import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def flex(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.11")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fit_g1_flex

    return fit_g1_flex


@pytest.mark.parametrize("left", [False, True])
def test_passive_slide_equilibrium(flex, left):
    import mujoco as mj

    hand = flex.PassiveFingers(SimpleNamespace(left=left), None, insert=flex.INSERT)
    root = ET.fromstring(f"""<mujoco><option timestep=".0005" gravity="0 0 0"/>
        <worldbody><body><geom type="capsule" size=".004" fromto="0 0 0 .06 0 0"
        name="{hand.side}_palm_contact"/></body></worldbody></mujoco>""")
    hand.attach_pad(root)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert model.nq == model.nv == 1 and model.nu == 0
    assert model.joint("compression").type[0] == mj.mjtJoint.mjJNT_SLIDE
    assert model.body("plunger").mass[0] == pytest.approx(flex.INSERT.mass * 0.001)
    d = mj.MjData(model)
    pad = model.geom(f"{hand.side}_palm_pad").id
    mj.mj_forward(model, d)
    origin = d.geom_xpos[pad].copy()
    # One newton toward the palm, without a motor or a ball.
    d.qfrc_applied[0] = 1
    mj.mj_step(model, d, nstep=200)
    displacement = 1 / flex.INSERT.stiffness
    np.testing.assert_allclose(
        d.geom_xpos[pad] - origin,
        [0, displacement if left else -displacement, 0],
        atol=1e-9,
    )
    d.qfrc_applied[0] = 0
    mj.mj_step(model, d, nstep=200)
    np.testing.assert_allclose(d.geom_xpos[pad], origin, atol=1e-9)


def test_capture_uses_incoming_pose(flex):
    hand = flex.PassiveFingers(SimpleNamespace(left=False), None, insert=flex.INSERT)
    hand.q = np.array([1, 3])
    hand.slider = 2
    hand.angle = np.zeros((2, 2))
    hand.torque = np.zeros((2, 2))
    hand.travel = np.zeros(3)
    d = SimpleNamespace(
        qpos=np.array([0, 0.1, 0.0008, 0.2]), actuator_force=np.array([0, 1, 2])
    )
    hand.capture(d, 0)
    d.qpos[2] = 0.0012
    hand.capture(d, 1)
    np.testing.assert_array_equal(hand.travel, [0, 0.0008, 0.0012])
    np.testing.assert_array_equal(hand.angle[0], [0.1, 0.2])
    np.testing.assert_array_equal(hand.torque[1], [1, 2])


@pytest.mark.parametrize(
    "field,value",
    [
        ("tau", 1),
        ("stiffness", float("nan")),
        ("extension", 2),
        ("armature", -1),
        ("impedance", 1),
        ("damping", 0),
        ("mass", 0),
    ],
)
def test_reject_invalid_pad(flex, field, value):
    with pytest.raises(ValueError):
        replace(flex.INSERT, **{field: value})


def test_calibration_binds_insert_and_base(flex, tmp_path, monkeypatch):
    base = tmp_path / "cup.npz"
    base.write_bytes(b"base")
    output = tmp_path / "flex.npz"
    flex.save(output, base, values=[1, 2])
    np.testing.assert_array_equal(flex.read(output, base)["values"], [1, 2])
    with pytest.raises(FileExistsError):
        flex.save(output, base)
    base.write_bytes(b"other")
    with pytest.raises(ValueError):
        flex.read(output, base)
    base.write_bytes(b"base")
    monkeypatch.setattr(flex, "INSERT", replace(flex.INSERT, mass=flex.INSERT.mass + 1))
    with pytest.raises(ValueError):
        flex.read(output, base)


def test_fine_screen_contains_the_frozen_calibration(flex):
    variants = list(flex.variants())
    assert len(set(variants)) == len(variants) == 69
    assert variants[47] == flex.INSERT
    assert len(list(flex.trials("screen"))) == 72


def test_packet_replay_keeps_passive_contact_and_uses_the_flag(flex, monkeypatch):
    import audit_g1_cup_packets as packets

    case = next(flex.trials("fresh"))
    history = np.full((200, 3), 2.0)
    repair = dict(mean=np.ones(600), coefficients=np.zeros((20, 30, 600)))

    def evaluate(exp, policy, trial, *, packet):
        assert trial is case
        observed = packet(history)
        assert np.isfinite(observed).all()
        assert ((observed == 1).all(axis=1)).sum() == 10
        return {"compression_mm": 1.0}, None, None

    monkeypatch.setattr(flex, "evaluate", evaluate)
    row = packets.replay(None, None, repair, case, 0, "repair", passive=True)
    assert row["result"]["compression_mm"] == 1.0
    assert 1 <= row["sensor"]["window"] < 20
    assert row["sensor"]["mae_n"] == [1, 1, 1]
