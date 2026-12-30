"""Verify gated arm pulse folding, the zero-update teacher and the split."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def wrist(monkeypatch):
    for module in ("torch", "mujoco", "casadi", "scipy"):
        pytest.importorskip(module)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_near_wrist

    return g1_near_wrist


def test_reserve_folds_into_the_existing_pulse_bank(wrist):
    from embodiedforge.basketball.adaptive import _D_LIMIT, RANGE
    from embodiedforge.basketball.cupped import PulsePolicy

    torch = wrist.torch
    rng = np.random.default_rng(487)
    actor = SimpleNamespace(
        pulses=torch.from_numpy(rng.normal(size=(84, 10))),
        scale=torch.linspace(0.1, 0.3, 17, dtype=torch.float64),
        direction=torch.zeros((9, 170), dtype=torch.float64),
        base=torch.from_numpy(rng.normal(size=(84, 29))),
        near_reach=[0.045],
        entry_wave=None,
    )
    d = torch.linspace(-_D_LIMIT - 0.045 / RANGE, _D_LIMIT, 47, dtype=torch.float64)[
        :, None
    ]
    y = torch.from_numpy(rng.uniform(-0.03, 0.03, size=(47, 1)))
    w = rng.normal(size=60) * 0.0002
    wrist.fold(actor, w)
    u = PulsePolicy.commands(actor, PulsePolicy.weights(actor, d, y))
    gate = ((_D_LIMIT - d.numpy()) / (2 * _D_LIMIT)) ** 5
    actual = u.numpy() - actor.base.numpy()
    expected = (wrist.basis(actor) @ w) * gate[..., None]
    np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0)
    assert not actual[:, :, :22].any()
    assert not actual[:, :, 26].any()
    assert not actor.direction[6:].any()
    for bad in (w * 1e5, w[:-1], np.full_like(w, np.nan)):
        with pytest.raises(ValueError):
            wrist.fold(actor, bad)
    actor.entry_wave = 0.0
    with pytest.raises(ValueError):
        wrist.fold(actor, w)


def test_saved_wrist_history_is_bound_to_training_and_contact_checks(wrist):
    rows = [dict(training=i < 3) for i in range(4)]
    w = np.zeros((2, 6))
    w[1, 0] = 0.001
    checks = [
        dict(
            update=i,
            world=0,
            native=2.0,
            analytic=2.0,
            relative_error=0.0,
            step=3e-7,
            trials=[
                dict(native=value, step=h, same_contacts=True)
                for value, h in ((1.99999, 1e-6), (2.0, 3e-7), (2.00001, 1e-7))
            ],
        )
        for i in range(2)
    ]
    log = dict(
        fit_limit_m=wrist.FIT_LIMIT_M,
        degree=wrist.DEGREE,
        ridge=wrist.RIDGE,
        joints=list(wrist.JOINTS),
        training_rows=[2, 1],
        history=[
            dict(update=0, shots=2, objective=3.0, loss=3.0),
            dict(
                update=1,
                shots=2,
                objective=1.0 + wrist.RIDGE * (w[1] @ w[1]) / 2,
                loss=1.0,
            ),
        ],
        gradient_checks=checks,
    )
    wrist.verify_history(log, w, rows)
    for wrong in ([1, 3], [-1, 0], [2, 2], []):
        with pytest.raises(ValueError):
            wrist.verify_history(dict(log, training_rows=wrong), w, rows)
    for bad in (w[::-1], w * 2, w[:, :5]):
        with pytest.raises(ValueError):
            wrist.verify_history(log, bad, rows)
    different = deepcopy(log)
    different["gradient_checks"][0]["trials"][2]["same_contacts"] = False
    with pytest.raises(ValueError):
        wrist.verify_history(different, w, rows)
    other = deepcopy(log)
    other["gradient_checks"][1]["analytic"] = 2.01
    with pytest.raises(ValueError):
        wrist.verify_history(other, w, rows)
