"""Regression checks for unloading the left hand during the release."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def guide(monkeypatch):
    for package in ("casadi", "mujoco", "torch", "scipy"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_entry_guide

    return g1_entry_guide


def test_reentry_requires_a_gap_followed_by_approach(guide):
    from g1_contact_loss import NormalEquations

    # Ring and little finger are both unloaded at step 20. Two ticks later
    # the little finger has moved back into the ball.
    gaps = np.full((33, 5), 0.7)
    gaps[:20, 2] = -0.25
    gaps[20, 3] = -0.002
    gaps[21, 2] = -0.22
    gaps[22, 3] = -0.043
    deriv = np.zeros((*gaps.shape, 1))
    deriv[20, 3, 0] = 1.0

    def evaluate(array):
        loss = NormalEquations(1)
        guide.reentry(loss, array, deriv)
        return loss

    result = evaluate(gaps)
    h = 1.0e-7
    native = (
        evaluate(gaps + h * deriv[..., 0]).loss
        - evaluate(gaps - h * deriv[..., 0]).loss
    ) / (2 * h)
    assert native > 0
    assert 2 * result.gradient[0] == pytest.approx(native, rel=1.0e-8)
    for probe in ("continuous", "separate"):
        a = gaps.copy()
        if probe == "continuous":
            a[20, 2] = -0.28
        else:
            a[22, 3] = 0.58
        assert evaluate(a).loss == 0


def test_limit_combined_waveform_when_neighboring_pulses_overlap(guide):
    design = np.array([[[1.0, 0.0]], [[1.0, 1.0]], [[0.0, 1.0]], [[0.0, 0.0]]])
    gram = np.eye(2)
    params = np.array([0.4, 0.4])
    target = np.array([1.1, 0.8])
    delta = guide.constrained(design, gram, params - target, params, 1.0)
    np.testing.assert_allclose(params + delta, [0.65, 0.35], rtol=0, atol=1e-11)
    negative = guide.constrained(design, gram, -params + target, -params, 1.0)
    np.testing.assert_allclose(delta, -negative, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        guide.constrained(design, gram, params, target, 1.0)


def test_fold_is_exact_for_all_ranges_and_only_changes_left_arm(guide):
    from embodiedforge.basketball.cupped import PulsePolicy

    torch = guide.torch
    rng = np.random.default_rng(2137)
    actor = SimpleNamespace(
        pulses=torch.from_numpy(rng.normal(size=(84, 10))),
        scale=torch.linspace(0.1, 0.3, 17, dtype=torch.float64),
        direction=torch.zeros((9, 170), dtype=torch.float64),
        base=torch.zeros((84, 29), dtype=torch.float64),
        entry_wave=torch.zeros((84, 7)),
    )
    d = torch.linspace(-1.13, 1.03, 101, dtype=torch.float64)[:, None]
    params = rng.normal(size=70) * 0.00034
    guide.fold(actor, params)
    actual = PulsePolicy.commands(
        actor, PulsePolicy.weights(actor, d, d * 0.08)
    ).numpy()
    gate = 1 - guide.SLOPE + guide.SLOPE * d.numpy() / guide._D_LIMIT
    np.testing.assert_allclose(
        actual, gate[..., None] * (guide.basis(actor) @ params), atol=3e-15, rtol=0
    )
    assert not actual[:, :, :15].any()
    assert not actual[:, :, 22:].any()
    for invalid in (params[:-1], params * 100, np.full_like(params, np.nan)):
        with pytest.raises(ValueError):
            guide.fold(actor, invalid)


def test_selection_keeps_new_pressure_failures_and_earlier_returns(guide):
    from fit_g1_near_reach import FIELDS

    scores = np.zeros(80, dtype=FIELDS)
    scores["min_sole_n"] = 10
    scores["swept_mm"] = 0.6
    first = scores.copy()
    first["guide_recontacts"][55] = 1
    probe = scores.copy()
    probe["min_sole_n"][50] = 0
    probe["guide_recontacts"][51] = 1
    probe["swept_mm"][52] = -0.1
    ranking = guide.select_rows(np.ones(80), scores, first, [probe], 40)
    assert set(ranking[:3]) == {50, 51, 52}
    assert 55 in ranking
    assert len(set(ranking)) == len(ranking) == 40
    with pytest.raises(ValueError):
        guide.select_rows(np.ones(80), scores, first, [probe[:-1]], 40)
