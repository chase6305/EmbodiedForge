"""Native two-finger lift, soft constraints and metric section checks."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pair(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("casadi")
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_pair_loss

    return g1_pair_loss


def test_hinge_detects_new_contact_limit_inside_the_step(pair):
    from g1_hinge_solver import Local

    system = Local(1)
    system.add(np.array([-3.0]), 1.0, np.ones((1, 1)))
    other = Local(1)
    other.hinge(np.array([-1.0]), 0.5, np.ones((1, 1)), 2.0)
    system.add_world(other)
    np.testing.assert_array_equal(system.derivative(), [-6.0])
    # The unconstrained damped step 1.5 would exceed the soft cap at 1.
    z, reduction = system.solve(1.0)
    np.testing.assert_allclose(z, [7.0 / 6.0], rtol=1.0e-8)
    assert reduction == pytest.approx(9.0 - (z[0] - 3.0) ** 2 - 4.0 * (z[0] - 1.0) ** 2)
    with pytest.raises(ValueError):
        system.solve(-1.0)


def test_hinge_active_slope_matches_directional_difference(pair):
    from g1_hinge_solver import Local

    def evaluate(z):
        v = Local(2)
        v.add(np.array([z[1] - 2.0]), 2.0, np.array([[0.0, 1.0]]))
        v.limit(z, 1.0, 0.75, np.eye(2), 0.3)
        return v

    x = np.array([-1.5, 0.99])
    g = evaluate(x).derivative()
    h = 1.0e-6
    expected = [
        (evaluate(x + e * h).loss - evaluate(x - e * h).loss) / (2 * h)
        for e in np.eye(2)
    ]
    np.testing.assert_allclose(g, expected, atol=1.0e-8)
    p, _ = evaluate(x).solve(0.5)
    assert evaluate(x + p).loss < evaluate(x).loss


def test_pair_tangent_uses_only_arm_motors_and_causal_readout(pair):
    from g1_pair_samples import gain

    from embodiedforge.basketball.grip_history import EARLY_START, LIFT

    b = pair.design()
    assert b.shape == (80, 29, 210)
    assert not b[:, :15].any()
    where = np.flatnonzero(b.any(axis=(1, 2))) + EARLY_START
    assert LIFT.readout < where[0] == 153 and where[-1] == 205
    rng = np.random.default_rng(33)
    center = rng.normal(size=45)
    sense = np.vstack([[-2.0, 0.8, -2.0, 1.0, 8.0], rng.normal(size=(45, 5))])
    q = np.r_[center, rng.normal(size=150)]
    assert gain(q, center, sense) == pytest.approx((8.0 - 6.86) / 1.47)
    np.testing.assert_equal(gain(q, center, sense), gain(q[:45], center, sense))


def test_pair_section_uses_finite_capsule_with_oblique_end_planes(pair):
    pytest.importorskip("PIL")
    pytest.importorskip("trimesh")
    from g1_pair_section import Section

    for a, b in [
        ([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([-0.4, -0.6, 0.2], [0.7, 0.8, -0.5]),
        ([0.0, -1.0, 0.2], [0.0, 1.0, 0.2]),
        ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]),
    ]:
        spine = np.array([a, b])
        cut = Section(
            0.0,
            0.0,
            120.0,
            0.8,
            *([np.zeros(3)] * 3),
            np.empty((0, 2, 2)),
            spine,
            np.zeros(2),
        )
        x = np.linspace(-2.0, 2.0, 111)
        high, low = cut.outline(x)
        assert np.isfinite(high).any()
        assert np.isnan(low[[0, -1]]).all()
        assert np.all(high[np.isfinite(high)] >= low[np.isfinite(low)])
        for y in (low, high):
            use = np.isfinite(y)
            p = np.c_[x[use], y[use], np.zeros(use.sum())]
            delta = p - spine[0]
            u = spine[1] - spine[0]
            t = np.clip(delta @ u / (u @ u), 0.0, 1.0)
            np.testing.assert_allclose(
                np.linalg.norm(delta - t[:, None] * u, axis=1),
                0.8,
                atol=1.0e-10,
                rtol=0.0,
            )
