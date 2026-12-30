"""Check the range gates and the launch constraints before fitting the feet."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def reserve(monkeypatch):
    for name in ("torch", "casadi", "mujoco", "scipy"):
        pytest.importorskip(name)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fit_g1_drive_reserve

    return fit_g1_drive_reserve


def test_two_endpoints_do_not_change_finger_or_foot_controls(reserve):
    from embodiedforge.basketball.adaptive import _D_LIMIT
    from embodiedforge.basketball.cupped import PulsePolicy

    torch = reserve.torch
    rng = np.random.default_rng(1683)
    actor = SimpleNamespace(
        pulses=torch.from_numpy(rng.normal(size=(84, 10))),
        scale=torch.linspace(0.1, 0.3, 17, dtype=torch.float64),
        direction=torch.zeros((9, 170), dtype=torch.float64),
        base=torch.zeros((84, 29), dtype=torch.float64),
        near_reach=None,
        entry_wave=None,
    )
    d = torch.linspace(-_D_LIMIT, _D_LIMIT, 56, dtype=torch.float64)[:, None]
    y = torch.linspace(0.2, -0.2, 56, dtype=torch.float64)[:, None]
    predicted = np.zeros((len(d), 84, 29))
    for _, sign in reserve.SIDES:
        weights = rng.normal(size=60) * 0.0005
        reserve.fold_endpoint(actor, weights, sign=sign)
        scale = ((_D_LIMIT + sign * d.numpy()) / (2 * _D_LIMIT)) ** reserve.DEGREE
        predicted += scale[..., None] * (reserve.basis(actor) @ weights)
    commands = PulsePolicy.commands(actor, PulsePolicy.weights(actor, d, y)).numpy()
    np.testing.assert_allclose(commands, predicted, atol=2.0e-15, rtol=0)
    assert not commands[:, :, :22].any()
    assert not commands[:, :, 26].any()
    with pytest.raises(ValueError):
        reserve.fold_endpoint(actor, weights, sign=0)


def test_drive_reserve_needs_both_contact_and_effort_checks(reserve):
    initial = dict(max_demand=1.03, mean_error_mm=5.0)
    good = dict(
        max_demand=0.978,
        max_speed=0.94,
        min_pair_n=1.2,
        min_sole_n=12.0,
        max_guard_n=0.0,
        new_touches=0,
        recontacts=0,
        mean_error_mm=4.0,
    )
    bounds = dict(min_margin_rad=0.015)
    assert reserve.eligible(initial, good, bounds)
    for key, value in dict(
        max_demand=1.0,
        max_speed=1.0,
        min_pair_n=0.10,
        min_sole_n=0.0,
        max_guard_n=0.001,
        new_touches=1,
        recontacts=1,
        mean_error_mm=5.1,
    ).items():
        assert not reserve.eligible(initial, {**good, key: value}, bounds)
    assert not reserve.eligible(initial, good, dict(min_margin_rad=0))
    assert not reserve.eligible(dict(initial, max_demand=0.97), good, bounds)


def test_collect_uses_original_delays_and_no_held_out_profiles(reserve, monkeypatch):
    feet = reserve.feet
    seen = []
    case = feet.domains()[0]

    def mock_lift(source, actor, profile, **kwargs):
        assert profile == case and not kwargs
        seen.append(profile)
        offsets, lag, targets = feet.cases(profile[0])
        angles = np.repeat(lag[:, None], 195, axis=1)
        states = np.repeat(lag[:, None], 85, axis=1)
        return None, None, offsets, lag, targets, angles, states

    monkeypatch.setattr(feet, "domains", lambda: [case])
    monkeypatch.setattr(feet, "lift", mock_lift)
    monkeypatch.setattr(
        reserve, "replay", lambda source, teacher, rows, workers, *, actor: rows
    )
    a = reserve.collect(None, None, 1)
    assert seen == [case]
    assert set(a["lag"]) == {0, 10}
    np.testing.assert_array_equal(a["lag"], a["state"][:, 0])
    np.testing.assert_array_equal(a["lag"], a["angles"][:, 0])
    np.testing.assert_array_equal(a["target"], feet.cases(case[0])[-1])
    np.testing.assert_array_equal(a["shift"][:, 0], case[1])
