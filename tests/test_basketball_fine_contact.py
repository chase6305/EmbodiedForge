"""Integration rates, physical support and calibration for the fixed G1 hand."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_fine_route_keeps_the_primary_clock_and_checks_inputs(tmp_path):
    from evaluate_g1_fine_contact import select
    from g1_lift_storage import bundle_identity

    doc = dict(
        kind="g1-fine-contact",
        simulation_only=True,
        control_period_us=2000,
        integration_us=[1000, 500],
    )
    for name, key in (("arm_return", "teacher"), ("finer", "deploy")):
        folder = tmp_path / name / "deploy"
        folder.mkdir(parents=True)
        for filename in ("manifest.json", "policy.onnx", "court.xml", "recovery.npz"):
            (folder / filename).write_text(key)
        doc[key] = bundle_identity(folder)
    (tmp_path / "finer/frozen.json").write_text(json.dumps(doc))
    assert select(tmp_path, 1) == tmp_path / "arm_return/deploy"
    assert select(tmp_path, 2) == select(tmp_path, 4) == tmp_path / "finer/deploy"
    for name, kind in [
        ("balance", "g1-fine-balance"),
        ("clearance", "g1-fine-grip"),
        ("margin", "g1-fine-margin"),
        ("traction", "g1-fine-traction"),
        ("delay", "g1-fine-delay"),
        ("finish", "g1-fine-finish"),
    ]:
        model = tmp_path / name / "deploy"
        model.mkdir(parents=True)
        for leaf in ("manifest.json", "policy.onnx", "court.xml", "recovery.npz"):
            (model / leaf).write_text(name)
        report = dict(doc, kind=kind, deploy=bundle_identity(model))
        (model.parent / "frozen.json").write_text(json.dumps(report))
        for f in (2, 4):
            assert select(tmp_path, f, variant=name) == model
        with pytest.raises(ValueError, match="native steps"):
            select(tmp_path, 1, variant=name)
        (model / "policy.onnx").write_text("changed")
        with pytest.raises(ValueError, match="Changed"):
            select(tmp_path, 2, variant=name)
    with pytest.raises(ValueError, match="Unknown"):
        select(tmp_path, 2, variant="../other")
    for value in (True, 0, 3, 4.0):
        with pytest.raises(ValueError):
            select(tmp_path, value)
    (tmp_path / "finer/deploy/recovery.npz").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        select(tmp_path, 4)
    assert select(tmp_path, 1) == tmp_path / "arm_return/deploy"


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_fine_rest_keeps_every_native_sample_and_contiguous_interval(factor):
    from evaluate_g1_fine_return import zero_loads

    f = np.ones((9, 2))
    f[0, 0] = 0
    f[5:7, 0] = 0
    f[-1, 1] = 1.0e-6
    assert zero_loads(f, factor) == [
        dict(side="left", start_ms=0.0, duration_ms=2 / factor),
        dict(side="left", start_ms=10 / factor, duration_ms=4 / factor),
        dict(side="right", start_ms=16 / factor, duration_ms=2 / factor),
    ]
    f[4, 0] = np.nan
    with pytest.raises(ValueError):
        zero_loads(f, factor)


def test_fine_release_solver_uses_the_combined_pulse_not_just_the_increment():
    pytest.importorskip("torch")
    from g1_fine_release import direction

    design = np.zeros((84, 29, 2))
    design[0, 22, 0] = design[1, 28, 1] = 1
    initial = np.zeros((58, 7))
    initial[0, 0] = 0.103
    initial[1, 6] = -0.096
    step = direction(np.eye(2), np.array([-1.0, 0.7]), initial, design, 1.0)
    np.testing.assert_allclose(step, [0.00196, -0.00896], atol=2e-15, rtol=0)
    initial[1, 6] = -0.12
    with pytest.raises(ValueError):
        direction(np.eye(2), np.ones(2), initial, design, 1.0)


def test_fine_history_rejects_bad_joints_tail_and_nan():
    pytest.importorskip("torch")
    from fit_g1_fine_contact import validate_wave
    from g1_substep_release import pulse_basis

    for bad in ([1, 5], [0, 0, 1], [0, 3, 2], [0, 81], [0, 1.1]):
        with pytest.raises(ValueError):
            pulse_basis(knots=bad)
    wave = np.zeros((84, 29))
    wave[57, 27] = 0.02
    validate_wave("release", wave)
    for i, j, v in [(58, 28, 0.01), (12, 26, 0.01), (2, 27, np.nan), (0, 14, 0.03)]:
        x = wave.copy()
        x[i, j] = v
        with pytest.raises(ValueError):
            validate_wave("release", x)
    lift = np.zeros((80, 29))
    validate_wave("lift", lift)
    lift[3, 24] = 0.001
    with pytest.raises(ValueError):
        validate_wave("lift", lift)


def test_fine_aim_center_and_whitening_exclude_development():
    torch = pytest.importorskip("torch")
    from g1_fine_aim import transform

    x = torch.randn(
        (24, 315), dtype=torch.float64, generator=torch.Generator().manual_seed(22)
    )
    train = torch.arange(len(x)) < 17
    a, b = transform(x, train)
    x[~train] += 150
    aa, bb = transform(x, train)
    assert torch.equal(a, aa) and torch.equal(b, bb)


def test_fine_outcomes_require_identical_trials_even_when_totals_match():
    from compare_g1_substeps import outcome_changes

    def entry(i, ok):
        row = dict(swish=ok, saturated_ms=0 if ok else 2, free_radial_cm=1.0)
        return dict(index=i, trial=dict(delay=i), factors={"2": row, "4": row})

    left = [entry(0, True), entry(1, False)]
    right = [entry(0, False), entry(1, True)]
    out = outcome_changes(left, right, (2, 4))
    assert out["2"]["lost_swishes"] == out["2"]["new_saturations"] == [0]
    assert out["4"]["gained_swishes"] == out["4"]["cleared_saturations"] == [1]
    right[0]["trial"]["delay"] = 1
    with pytest.raises(ValueError, match="Unpaired"):
        outcome_changes(left, right, (2, 4))
