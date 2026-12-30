"""Training and film contracts for the fixed G1 palm."""

import json
import os
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def palm(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("torch")
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_palm_inputs

    return g1_palm_inputs


def test_palm_spline_uses_only_the_causal_arm_window(palm):
    from embodiedforge.basketball import grip_history as grip

    b = palm.design()
    assert b.shape == (palm.SPAN + 25, 29, 336)
    mask = np.ones(b.shape[:2], bool)
    mask[palm.WRIST, palm.ARMS] = False
    assert not b[mask].any()
    assert grip.WRIST.readout == 52
    assert grip.WRIST.start == 60
    assert grip.LIFT.readout == 132
    assert grip.LIFT.start == 140
    active = b[palm.WRIST, palm.ARMS]
    assert not active[[0, -1]].any()
    # Each actuator owns its own coefficients at every knot.
    np.testing.assert_array_equal(
        np.unique(np.nonzero(active)[1] - np.nonzero(active)[2] % 14), [0]
    )
    assert np.all(active >= 0) and np.all(active.sum(axis=2) <= 1.0 + 1.0e-12)
    assert np.all(np.any(active, axis=(0, 1)))
    assert (palm.SAMPLE + palm.BEGIN).tolist() == list(range(70, 121, 5))


def test_palm_refuses_invalid_followthrough_and_worker_counts(palm, tmp_path):
    import fit_g1_palm

    cue = np.zeros((25, 14))
    u = palm.lift_cue(cue)
    u[0, 0] = 0.01
    assert cue[0, 0] == 0
    for v in (cue.T, cue[:24], cue + 0.052, cue + np.nan):
        with pytest.raises(ValueError, match="25 bounded"):
            palm.lift_cue(v)
    for k in (False, 0, -1, 1.5):
        with pytest.raises(ValueError, match="steps and workers"):
            fit_g1_palm.train(tmp_path, tmp_path / "run", workers=k)
        with pytest.raises(ValueError, match="steps and workers"):
            fit_g1_palm.train(tmp_path, tmp_path / "run", steps=k)
    assert not (tmp_path / "run").exists()


def test_palm_history_checks_source_order_weights_and_lift(palm, tmp_path):
    import g1_palm_history as h

    from embodiedforge.runtime.hashing import file_sha256

    base = tmp_path / "model"
    folder = tmp_path / "history"
    folder.mkdir()
    rows = [dict(step=i, stage=0) for i in range(2)]
    report = dict(
        kind="g1-palm-pickup",
        profiles=list(palm.PROFILES),
        history=rows,
        gains=[1.0] * len(palm.PROFILES),
        release_evaluated=False,
    )
    for f, name in (
        ("deploy/court.xml", "court"),
        ("deploy/policy.onnx", "policy"),
        ("train/checkpoint.json", "checkpoint"),
    ):
        path = base / f
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name, encoding="utf-8")
        report[name + "_sha256"] = file_sha256(path)

    def archive(*, lift=None, initial=0.0):
        weights = np.zeros((2, palm.design().shape[-1]))
        weights[0, 0] = initial
        weights[1, 18] = 0.026
        path = folder / "weights.npz"
        np.savez(
            path, parameters=weights, lift=np.zeros((25, 14)) if lift is None else lift
        )
        report["weights_sha256"] = file_sha256(path)
        (folder / "run.json").write_text(json.dumps(report), encoding="utf-8")

    archive()
    _, cue, waves = h.verified(base, folder)
    assert cue.shape == (25, 14) and np.count_nonzero(waves[0]) == 0
    assert np.any(waves[1]) and not waves[1, :, :15].any()
    for changed in (
        dict(history=rows[::-1]),
        dict(profiles=report["profiles"][::-1]),
        dict(release_evaluated=True),
        dict(gains=[-1.0] * len(palm.PROFILES)),
    ):
        (folder / "run.json").write_text(json.dumps(report | changed), encoding="utf-8")
        with pytest.raises(ValueError, match="history"):
            h.verified(base, folder)
    archive(initial=1.0)
    with pytest.raises(ValueError, match="history"):
        h.verified(base, folder)
    archive(lift=np.zeros((14, 25)))
    with pytest.raises(ValueError, match="bounded"):
        h.verified(base, folder)
    archive()
    (base / "deploy/policy.onnx").write_bytes(b"other")
    with pytest.raises(ValueError, match="Modified"):
        h.verified(base, folder)


def test_palm_movie_replays_all_weights_then_both_actual_gaps(palm):
    import render_g1_palm as movie

    steps = list(range(18))
    items = list(movie.schedule(steps))
    assert sum(f.repeat for f in items) == 1685
    for mode in ("compare", "palm", "thumb", "hands"):
        rows = [f for f in items if f.mode == mode]
        assert [f.tick for f in rows] == list(range(80))
        assert all(f.version == 17 for f in rows)
        assert [(movie.at(f.tick), f.repeat) for f in rows if f.repeat > 3] == [
            (160.0, 71)
        ]
    rows = [f for f in items if f.mode == "weights"]
    assert [f.version for f in rows] == steps
    assert all(f.tick == 20 for f in rows)


def test_palm_gap_derivative_and_movie_plane_use_the_same_rubber(palm):
    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires local G1 mesh assets")
    import g1_palm_geometry as geo
    import mujoco as mj
    from render_g1_palm import section

    from embodiedforge.basketball.hand_geometry import HandFit
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import build_scene

    model = build_scene(form="adaptive", distal_capsules=HandFit.RUBBER, cradle=True)
    regions = geo.surfaces()
    p, _ = reference(model)
    q = np.stack([p, p.copy()])
    q[1, 36:39] += [0.001, -0.0006, 0.00031]
    q[1, 27] += 0.001
    # Test independent translations of the root, the ball and both arms.
    pos = [0, 1, 2, 23, 26, 27, 28, 30, 33, 34, 35, 36, 37, 38]
    d = np.broadcast_to(np.eye(model.nq)[:, pos], (*q.shape, len(pos)))
    gap, deriv = geo.observe(regions, model, q, d)
    np.testing.assert_allclose(deriv[..., :3] + deriv[..., -3:], 0, rtol=0, atol=1e-11)
    np.testing.assert_allclose(
        np.linalg.norm(deriv[..., -3:], axis=-1), 1.0, rtol=0, atol=1e-11
    )
    for i in range(len(pos)):

        def distance(h, i=i):
            return geo.observe(regions, model, q + h * d[..., i], d[:, :, :0])[0]

        step = 1.0e-7
        numeric = (distance(step) - distance(-step)) / (2 * step)
        np.testing.assert_allclose(numeric, deriv[..., i], rtol=3.0e-5, atol=3.0e-6)

    data = mj.MjData(model)
    for t, x in enumerate(q):
        data.qpos[:] = x
        mj.mj_fwdPosition(model, data)
        for k, pair in enumerate(regions):
            for j, surface in enumerate(pair):
                cut = section(model, data, surface)
                assert cut.gap == pytest.approx(gap[t, j, k] * 1000, abs=1.0e-8)
                assert abs(cut.normal @ cut.tangent) < 1.0e-11
                assert len(cut.segments) > 1
    with pytest.raises(ValueError, match="surface order"):
        geo.observe([pair[::-1] for pair in regions], model, q, d)
    with pytest.raises(ValueError, match="matching"):
        geo.observe(regions, model, q, d[:1])


def test_exit_spline_and_sample_times_only_move_the_withdrawing_arm(palm):
    import fit_g1_guide_exit as fit
    from g1_guide_exit_loss import design

    from embodiedforge.basketball.grip_history import START
    from embodiedforge.basketball.palm_feedback import STOP, WITHDRAW

    b = design()
    assert b.shape == (STOP - START, 29, 105)
    selected = np.zeros(b.shape[:2], bool)
    selected[WITHDRAW - START : -1, 15:22] = True
    assert not b[~selected].any()
    t, j, c = np.nonzero(b)
    assert t.min() + START == 242 and t.max() + START == 284
    np.testing.assert_array_equal(j, 15 + c % 7)
    assert np.all(b >= 0) and b.sum(axis=2).max() <= 1.0 + 1.0e-12
    for v in [True, 1.5, 0, -1]:
        with pytest.raises(ValueError, match="positive"):
            fit.train(None, None, None, workers=v)
        with pytest.raises(ValueError, match="positive"):
            fit.train(None, None, None, steps=v)


def test_exit_roundtrip_rejects_incomplete_or_foreign_traces(palm, tmp_path):
    from types import SimpleNamespace

    from g1_guide_exit_history import weights
    from g1_guide_exit_loss import design

    from embodiedforge.runtime.hashing import file_sha256

    sample = SimpleNamespace(keys=[["repeat", 434, 1]], sha="s", teacher="t")
    w = np.zeros((2, 105))
    w[-1, 55] = 0.05
    p = tmp_path / "weights.npz"
    np.savez(p, weights=w, wave=design() @ w[-1])
    run = dict(
        kind="g1-guide-withdrawal-fit",
        entries=1,
        teacher="t",
        samples="s",
        sha256=file_sha256(p),
        history=[dict(step=0), dict(step=1)],
    )
    log = tmp_path / "run.json"
    log.write_text(json.dumps(run))
    waves, _ = weights(sample, tmp_path)
    assert not waves[0].any() and waves[-1].any()
    for changed in (
        dict(teacher="u"),
        dict(samples="q"),
        dict(entries=2),
        dict(history=run["history"][::-1]),
    ):
        log.write_text(json.dumps({**run, **changed}))
        with pytest.raises(ValueError):
            weights(sample, tmp_path)
    np.savez(p, weights=w + 0.1, wave=waves[-1])
    log.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="samples"):
        weights(sample, tmp_path)
    log.write_text(json.dumps({**run, "sha256": file_sha256(p)}))
    with pytest.raises(ValueError, match="sequence"):
        weights(sample, tmp_path)


def test_exit_timeline_follows_peak_step_as_return_moves(palm):
    from types import SimpleNamespace

    from render_g1_guide_exit import events, schedule

    f = np.zeros((3, 84))
    f[:, :22] = 2.0
    f[0, 41] = 153.0
    f[1, 42:44] = [9.0, 89.0]
    g = np.ones_like(f)
    g[:, 44] = 0.2
    c = SimpleNamespace(left=f, gap=g)
    assert events(f[0], g[0]) == (22, 41)
    assert events(f[1], g[1]) == (22, 43)
    assert events(f[2], g[2]) == (22, 44)
    frames = list(schedule(c))
    assert [(r.version, r.tick) for r in frames if r.mode == "fit"] == [
        (0, 41),
        (1, 43),
        (2, 44),
    ]
    assert all(r.repeat > 0 for r in frames)
    for mode in ("guide", "section"):
        assert [r.tick for r in frames if r.mode == mode and r.repeat > 100] == [41]
    f[0, 41] = 0.0
    with pytest.raises(ValueError, match="initial recontact"):
        list(schedule(c))


@pytest.mark.parametrize("split", ["train", "development"])
def test_palm_freeze_requires_full_profiles_and_guide_readout(palm, split):
    from freeze_g1_palm import (
        DT,
        THRESHOLD_N,
        check_report,
        evaluation,
        followup,
        wrist,
    )

    kinds = followup.KINDS
    if split == "development":
        kinds += (*evaluation.GROUPS, *wrist.FOCUSED)
    files = {"policy.onnx": "abc"}
    doc = dict(
        kind="g1-continuous-hold-evaluation",
        split=split,
        groups=evaluation.select(split, kinds),
        limit=None,
        dt=DT,
        substeps=1,
        threshold_n=THRESHOLD_N,
        policy=files["policy.onnx"],
        files=files,
        sha256=dict.fromkeys(kinds, "sha"),
        details=dict.fromkeys(kinds),
        keep_launch=True,
        total=dict(failures=dict(guide_recontact=0)),
    )
    check_report(doc, split, files)
    import g1_palm_stress as stress

    extended = (*kinds, *stress.KINDS)
    complete = doc | dict(
        groups=evaluation.select(split, extended),
        sha256=dict.fromkeys(extended, "sha"),
        details=dict.fromkeys(extended),
    )
    check_report(complete, split, files, ball_extremes=True)
    with pytest.raises(ValueError, match="profiles"):
        check_report(doc, split, files, ball_extremes=True)
    with pytest.raises(ValueError, match="profiles"):
        check_report(complete, split, files)
    with pytest.raises(ValueError, match="validation"):
        check_report(doc, "validation", files)
    cropped = doc["groups"] | {"repeat": doc["groups"]["repeat"][:-1]}
    for edit in [
        dict(groups=cropped),
        dict(substeps=4),
        dict(policy="other"),
        dict(total=dict(failures={})),
    ]:
        with pytest.raises(ValueError, match="profiles"):
            check_report(doc | edit, split, files)


def test_palm_stress_holds_all_encoder_slots_together(palm):
    import evaluate_g1_hold as bench
    import g1_palm_stress as stress
    from g1_pad_trials import CENTER, DRIVE, OFFSET

    for j, kind in enumerate(stress.KINDS):
        ids = set()
        for split in ("train", "development", "validation"):
            assert kind not in bench.select(split)
            selection = bench.select(split, [kind])[kind]
            assert ids.isdisjoint(selection)
            ids.update(selection)
            k = selection[-1]
            test = bench.draw(kind, k, split)
            np.testing.assert_array_equal(
                test.positions, bench.draw(kind, k, split).positions
            )
            assert test.positions.shape == (28, 3)
            assert (abs(test.positions) <= OFFSET).all()
            assert (abs(test.dynamics - CENTER) <= DRIVE).all()
            assert 1.3 <= (-1 if not j else 1) * test.shift[0] <= 1.54
            assert (abs(test.shift[1:]) <= 0.044).all()
            assert {0, 10} <= set(test.delay) <= set(range(11))
            with pytest.raises(ValueError, match="outside"):
                bench.draw(kind, k, "development" if split == "train" else "train")


def test_palm_training_frame_alignment_rejects_mislabeled_updates(palm):
    from g1_palm_review import chapter_grid

    rows = [{"step": i} for i in range(2)]
    plan = [
        dict(mode=mode, tick=t, version=(t - 61 if mode == "fit" else 1))
        for mode in ("guide", "fit", "section")
        for t in (61, 62)
    ]
    movie = dict(
        dt=0.002, delay=0, start=61, stop=63, focus_tick=62, history=rows, timeline=plan
    )
    chapter_grid(movie, guide=True)
    for changes in (
        dict(delay=1),
        dict(timeline=plan[1:]),
        dict(timeline=[p | dict(tick=63) if p["mode"] == "fit" else p for p in plan]),
        dict(timeline=[p | dict(version=1) for p in plan]),
        dict(timeline=plan[:-1]),
    ):
        with pytest.raises(ValueError):
            chapter_grid(movie | changes, guide=True)
