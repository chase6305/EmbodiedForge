"""Paired ball and pad perturbations must be reproducible without controller hints."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from embodiedforge.basketball import grip_history as grip

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tools(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))


def test_pressure_noise_reproduces_a_single_member_at_both_decisions(tools):
    from evaluate_g1_ball_transfer import encoder_error

    rng = np.random.default_rng(74822)
    sigma = 0.0002
    seed = 2347020
    q = rng.normal(size=(16, grip.READOUT + 1, 29))
    original = np.random.default_rng(seed)
    bias = original.normal(size=(1, grip.CHANNELS)) * 0.25
    draw = original.normal(size=(grip.SAMPLES * grip.WINDOWS, grip.CHANNELS))
    np.testing.assert_array_equal(encoder_error(sigma, seed), (draw + bias) * sigma)
    for n in [
        *(window.windows for window in grip.SUPPORT_WINDOWS),
        grip.EARLY_WINDOWS,
        grip.WINDOWS,
    ]:
        batch = grip.measure(q, first_step=0, sigma=sigma, seed=seed, windows=n)
        for slot in (0, 8, 12, 15):
            actual = q[slot].copy()
            actual[grip.FIRST :, grip.JOINTS] += encoder_error(sigma, seed, slot)
            np.testing.assert_array_equal(
                grip.measure(actual, first_step=0, windows=n), batch[slot]
            )
    assert encoder_error(0.0, seed, 3) is None
    for bad in [-1, True, 16, 3.1]:
        with pytest.raises(ValueError, match="batch index"):
            encoder_error(sigma, seed, bad)


def test_pad_cases_preserve_known_trials_and_cover_every_profile(tools):
    pytest.importorskip("casadi")
    from evaluate_g1_drive_transfer import cases
    from fit_g1_cradle import CORNERS
    from g1_pad_edges import COUNT, RECONTACTS, edge_case

    seed = 2346915
    kw = dict(response="pad-edge", radius_jitter_mm=1.5, rubber_jitter=0.04)
    assert COUNT == 12288
    a, b = list(cases(seed, 2, **kw))
    assert [a["spot"]["name"], b["spot"]["name"]] == [
        f"pad-{i:05d}" for i in RECONTACTS
    ]
    assert [a["noise_slot"], b["noise_slot"]] == [8, 12]
    assert a["noise_seed"] == b["noise_seed"] == seed + 79 + 26
    assert a["offset"] == [-0.003, -0.002, -0.002]
    assert b["offset"] == [0.003, -0.002, -0.002]
    assert a["radius"] == pytest.approx(0.1215)
    assert set(b["rubber"].values()) == {0.96}
    assert a["delay"] == b["delay"] == 10
    assert list(cases(seed, 5, **kw))[:2] == [a, b]
    assert len({row["spot"]["name"] for row in cases(seed, COUNT, **kw)}) == COUNT
    for i, profile in enumerate(CORNERS):
        r = edge_case(i * 96, seed, 1.0, 0.9, 120.0, 1.5, 0.04)
        d = r["dynamics"]
        assert d["torque_scale"] == 0.9
        assert r["radius"] == pytest.approx(0.1185)
        actual = (
            r["mass"],
            r["friction"],
            d["kp_scale"],
            d["kv_scale"],
            d["mass_scale"],
            d["armature_scale"],
            d["damping"],
        )
        np.testing.assert_allclose(actual, profile, rtol=0, atol=2e-16)
    for overrides in [dict(rubber_jitter=0), dict(radius_jitter_mm=0)]:
        with pytest.raises(ValueError, match="positive"):
            next(cases(seed, 1, **(kw | overrides)))
    with pytest.raises(ValueError):
        next(cases(seed, COUNT + 1, **kw))


def test_random_pad_cases_preserve_pressure_trials_with_all_four_delays(tools):
    from evaluate_g1_ball_transfer import encoder_error
    from evaluate_g1_drive_transfer import cases
    from g1_pad_edges import TIGHT

    seed = 2346915
    schedule = list(
        cases(seed, 5, response="pad-random", radius_jitter_mm=1.5, rubber_jitter=0.04)
    )
    assert [row["spot"]["name"] for row in schedule] == [f"pad-{k:05d}" for k in TIGHT]
    assert [row["delay"] for row in schedule] == [7, 7, 7, 10, 0]
    assert all(row["noise_batch"] == 32 for row in schedule)
    q = schedule[3]
    assert q["offset"] == [-0.003, -0.002, 0.002]
    assert q["noise_slot"] == 25
    np.testing.assert_array_equal(
        encoder_error(q["encoder_sigma"], q["noise_seed"], q["noise_slot"], 32),
        grip.encoder_noise((32,), seed + 102 + 26)[25] * q["encoder_sigma"],
    )
    signs = np.random.default_rng([seed, 2, 102]).choice([-1, 1], 4)
    np.testing.assert_allclose(list(q["rubber"].values()), 1.0 + signs * 0.04)
    with pytest.raises(ValueError, match="batch"):
        encoder_error(0.0, seed, 0, 10**8)


def test_pressure_regression_excludes_validation_and_zero_size_profiles(tools):
    pytest.importorskip("torch")
    from g1_pad_pressure import labels, regress

    n, shots = 16, 12
    rng = np.random.default_rng(147)
    rows = np.zeros((n, shots), dtype=[("angles", "f8", 195), ("shift", "f8", 5)])
    rows["angles"] = rng.normal(0.0, 0.002, (n, shots, 195))
    rows["shift"][..., 0] = np.resize([-1.5, 1.5, 0.0], n)[:, None]
    force = rng.uniform(0.0, 28.0, (shots * n, 40, 2))
    gap = rng.uniform(-0.5, 1.0, (shots * n, 40))
    flat = labels(force, gap)
    np.testing.assert_array_equal(flat[:, 0], gap[:, 11])
    np.testing.assert_allclose(flat[:, -1], force[:, 37:40].sum(2).mean(1))
    target = flat.reshape(n, shots, -1)
    center = rng.normal(size=195)
    a, report = regress(rows, target, center, 12)
    assert a.shape == (2, 196, 6)
    assert report["small"]["training"] == report["large"]["training"] == 48
    target[12:] += 1000.0
    target[2::3] += 777.0
    rows["angles"][12:] = 0.0
    b, after = regress(rows, target, center, 12)
    np.testing.assert_array_equal(a, b)
    assert after["large"]["validation_rmse"] != report["large"]["validation_rmse"]
    with pytest.raises(ValueError, match="validation"):
        regress(rows, target, center, len(rows))
    rows["shift"][..., 0] = 1.5
    with pytest.raises(ValueError, match="small"):
        regress(rows, target, center, 12)


def test_guide_contact_duration_is_one_physics_step_and_both_replays_share_a_clock(
    tools,
):
    pytest.importorskip("PIL")
    pytest.importorskip("scipy")
    from render_g1_guide import MS, cuts, intervals

    from embodiedforge.basketball.scene import RIM_HEIGHT

    force = np.zeros(950)
    force[9:254] = 5
    force[274] = 76.94
    assert intervals(force) == [[9, 254], [274, 275]]
    force[274] = 0
    assert intervals(force) == [[9, 254]]
    assert MS == 2
    states = np.zeros((1, 951, 84))
    states[0, 601:753, 38] = RIM_HEIGHT + 0.1
    plan = list(cuts(SimpleNamespace(states=states), 254, 274))
    assert [k for view, k, *_ in plan if view == "slice"] == [273, 274, 275]
    assert all(0 <= k < 951 and n > 0 for _, k, n, _ in plan)
    assert max(k for view, k, *_ in plan if view == "net") > 753
    with pytest.raises(ValueError, match="descending"):
        list(cuts(SimpleNamespace(states=states * 0), 254, 274))


def test_response_pipeline_keeps_observed_lifts_separate_from_nominal_trials(
    monkeypatch,
):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_relaxed import command
    from train_g1_response import pipeline

    root, previous = Path("next"), Path("previous/cradle")
    steps = list(pipeline(root, previous, 3, "mujoco", True, True, Path("notices")))
    stages = dict(steps)
    assert len(stages) == len(steps)
    assert all(command(args) for _, args in steps)
    assert stages["extend"][2] == previous / "train"
    assert stages["carry"][3] == root / "extended/deploy"
    assert stages["observed"][4] == root / "pairs"
    assert stages["nominal"][2:4] == [root / "push10", root / "pairs"]
    assert stages["inverse"][3:5] == [root / "readout", root / "observed"]
    assert "--material" in stages["fixed"] and "--material" not in stages["inverse"]
    assert "--clearance" in stages["inverse"]
    assert "--boundary-profiles" in stages["supplement"]
    assert stages["slide"][1:] == [root / "predictive", root / "predictive/slide"]
    assert stages["balance"][1:] == [root / "predictive", root / "predictive/balance"]
    assert stages["support-edges"][1:3] == [
        root / "predictive/deploy",
        root / "predictive/support_edges",
    ]
    assert "--forecast-epochs" in stages["projection"]
    assert "--supplement" in stages["inverse"]
    assert stages["fixed"][5] == root / "fixed/train"
    assert stages["projection"][2:4] == [root / "fixed/train", root / "supplement"]
    assert stages["pressure"][2:6] == [
        root / "nominal",
        root / "readout",
        root / "fixed/train",
        root / "projection",
    ]
    assert stages["inverse"][5] == root / "pressure"
    assert stages["tight"][1] == root / "fixed/deploy"
    assert "pad-random" in stages["random_pads"]
    assert list(stages).index("pressure-progress") < list(stages).index("pressure-film")
    assert list(stages).index("pressure-film") < list(stages).index("rim")
    assert stages["rim"][0] == "render_g1_rim.py"
    guided = dict(
        pipeline(
            root,
            previous,
            2,
            videos=True,
            guide_reference=Path("version/deploy"),
            withdrawal_reference=Path("next/deploy"),
        )
    )
    assert guided["guide_cases"][1] == guided["guide"][2] == Path("version/deploy")
    assert (
        guided["withdrawal_case"][1] == guided["withdrawal"][2] == Path("next/deploy")
    )
    assert "guide" not in stages and "guide_cases" not in stages
    assert "--opposite-bearing" in stages["opposite"]
    assert "--radius-jitter-mm" not in stages["nominal_pads"]
    assert "--compare-lifts" not in stages["holdout"]
    assert "--hand-mesh" in stages["holdout"]
    assert "pad-edge" in stages["edges"]
    assert previous / "deploy" in stages["push"]
    assert list(stages).index("progress") < list(stages).index("response")
    variant = list(pipeline(root, previous, 3, videos=True, three_stage=True))
    early = dict(variant)
    assert len(variant) == len(early) and all(command(a) for _, a in variant)
    assert early["support"][2:] == [root / "pairs", root / "seat", "--workers", 3]
    assert early["observed"][6] == root / "seated"
    assert early["support-film"][2:6] == early["support-trials"][2:6]
    assert list(early).index("calibrate") < list(early).index("observed")
    assert early["transfer"][2:7] == [
        root / "nominal",
        root / "observed",
        root / "transferred",
        "--original-trials",
        root / "pairs",
    ]
    assert (
        early["fixed"][2]
        == early["pressure"][2]
        == early["inverse"][2]
        == root / "transferred"
    )
    assert "--specialize" in early["inverse"] and "--specialize" not in early["fixed"]
    assert "feedback" not in early and "rim" not in early
    assert early["review"][-1] == "three_stage"
    assert early["pressure"][-6:] == [
        "--updates",
        9,
        "--guide-mm",
        4.85,
        "--workers",
        3,
    ]
    assert "--guide-mm" not in stages["pressure"]
    assert early["support-film"][0] == "render_g1_six_fingers.py"
    reference = Path("first/three_stage/deploy")
    refined = dict(
        pipeline(
            root,
            previous,
            3,
            videos=True,
            steady_grip=True,
            support_reference=reference,
        )
    )
    assert all(command(args) for args in refined.values())
    assert refined["refine-support"][-2:] == ["--refine-from", root / "seat"]
    assert (
        refined["calibrate"][3] == refined["refine-support"][3] == root / "steady_seat"
    )
    assert refined["observed"][6] == root / "steady_seated"
    assert refined["support-film"][2:6] == refined["support-trials"][2:6]
    assert refined["support_grid"][1] == reference
    assert refined["continuity"][2] == reference.parent
    assert refined["review"][-1] == "steady_grip"
    assert "continuity" not in dict(
        pipeline(root, previous, steady_grip=True, videos=True)
    )
    quick = dict(
        pipeline(
            root, previous, videos=True, quick_grip=True, support_reference=reference
        )
    )
    assert all(command(a) for a in quick.values())
    assert quick["support"][-1] == "--quick"
    assert "refine-support" not in quick
    assert quick["support"][3] == quick["calibrate"][3] == root / "quick_seat"
    assert quick["observed"][6] == root / "quick_seated"
    assert quick["continuity"][2] == reference.parent
    assert quick["firmness"][-1] == "--firmness"
    assert quick["review"][-1] == "quick_grip"
    with pytest.raises(ValueError, match="Select one"):
        list(pipeline(root, previous, steady_grip=True, quick_grip=True))
    smooth = dict(
        pipeline(
            root, previous, low_slip=True, videos=True, support_reference=reference
        )
    )
    assert all(command(a) for a in smooth.values())
    assert smooth["support"] == quick["support"]
    assert smooth["refine-support"][-3:] == [
        "--quick",
        "--refine-from",
        root / "quick_seat",
    ]
    assert smooth["calibrate"][3] == smooth["refine-support"][3] == root / "slide_seat"
    assert smooth["observed"][6] == root / "slide_seated"
    assert smooth["review"][-1] == "low_slip"
    recovered = dict(
        pipeline(root, previous, low_slip=True, foot_load=True, videos=True)
    )
    assert all(command(a) for a in recovered.values())
    assert recovered["review"][-1] == "settled_grip"
    assert root / "before_stance/train" in recovered["inverse"]
    assert recovered["foot-load"][2:4] == [
        root / "before_stance/train",
        root / "settled_grip/train",
    ]
    assert root / "settled_grip/train" in recovered["export"]
    assert recovered["recovery-grid"][2:4] == [
        root / "settled_grip/train",
        root / "settled_grip/foot_grid",
    ]
    assert recovered["recovery-film"][1:] == [
        root / "settled_grip",
        root / "before_stance/deploy",
        root / "settled_grip/recovery",
    ]
    no_video = dict(pipeline(root, previous, preload=True, foot_load=True))
    assert "recovery-grid" in no_video and "recovery-film" not in no_video
    assert no_video["recovery-grid"][2] == root / "preloaded_stance/train"
    for key in ("stance", "stance_extreme"):
        assert "--post-release" in recovered[key]
        assert recovered[key][1:3] == [
            root / "before_stance/deploy",
            root / "settled_grip/deploy",
        ]
    assert smooth["support-trials"][-1] == "--sliding"
    assert smooth["sliding-film"][1:6] == smooth["support-film"][1:6]
    assert smooth["firmness"][-2:] == ["--firmness", "--stress"]
    assert smooth["support_boundary"][1] == reference
    assert "boundary" in smooth["support_boundary"]
    assert smooth["restarts"][2] == reference.parent
    assert smooth["restarts"][-1] == "--restarts"
    assert smooth["push-grid"] == [
        "render_g1_push_grid.py",
        root / "fixed",
        root / "pressure",
        root / "low_slip",
        root / "low_slip/push_grid",
    ]
    assert "sliding-film" not in quick
    prepared = dict(
        pipeline(
            root, previous, early_catch=True, videos=True, support_reference=reference
        )
    )
    assert all(command(a) for a in prepared.values())
    assert prepared["support"] == quick["support"]
    assert prepared["refine-support"] == smooth["refine-support"]
    assert prepared["catch"][2:4] == [root / "slide_seat", root / "catch_seat"]
    assert (
        prepared["support-gradient"][2]
        == prepared["calibrate"][3]
        == root / "catch_seat"
    )
    assert prepared["observed"][6] == root / "catch_seated"
    assert prepared["review"][-1] == "early_catch"
    assert prepared["support-trials"][-1] == "--sliding"
    assert prepared["sliding-film"][1:6] == prepared["support-film"][1:6]
    assert "transition" not in prepared
    ramp = dict(pipeline(root, previous, workers=3, smooth_lift=True, videos=True))
    assert all(command(a) for a in ramp.values())
    assert ramp["transition"][2:] == [
        root / "catch_seated",
        root / "catch_smooth",
        "--workers",
        3,
    ]
    assert ramp["calibrate"][5] == ramp["transition"][2]
    assert ramp["observed"][6] == root / "catch_smooth"
    for stage in ("support-trials", "support-film", "sliding-film"):
        assert ramp[stage][4] == root / "catch_smooth"
    with pytest.raises(ValueError, match="Select one"):
        list(pipeline(root, previous, smooth_lift=True, steady_grip=True))
    with pytest.raises(ValueError, match="Select one"):
        list(pipeline(root, previous, early_catch=True, steady_grip=True))
    with pytest.raises(ValueError, match="Select one"):
        list(pipeline(root, previous, steady_grip=True, low_slip=True))
    guarded = dict(pipeline(root, previous, arm_guard=True, videos=True))
    assert guarded["catch"][-7:] == ["--updates", 10, 8, 9, 8, 10, 9]
    assert guarded["transition"][2:4] == ramp["transition"][2:4]
    assert guarded["review"][-1] == "arm_guard"
    glide = dict(pipeline(root, previous, glide_grip=True, videos=True))
    assert glide["catch"] == [*guarded["catch"], 9]
    assert glide["transition"] == guarded["transition"]
    assert glide["review"][-1] == "glide_grip"
    for args, tag in (
        ({}, "stable_grip"),
        ({"traction": True}, "stable_roll"),
        ({"preload": True}, "stable_preload"),
    ):
        damped = dict(
            pipeline(
                root, previous, damped_catch=True, foot_load=True, videos=True, **args
            )
        )
        assert damped["catch"] == [*guarded["catch"], 7, "--damped"]
        assert damped["review"][-1] == tag + "_stance"
        assert damped["push-grid"][-2] == root / (tag + "_stance")
        assert damped["aim-pairs"][-1] == root / (tag + "_stance") / "aim_pairs"
        continued = dict(
            pipeline(
                root,
                previous,
                sustained_catch=True,
                foot_load=True,
                videos=True,
                **args,
            )
        )
        assert continued["catch"] == [*guarded["catch"], 7, 6, 6, "--sustained"]
        target = tag.replace("stable_", "sustained_") + "_stance"
        assert continued["review"][-1] == target
        assert continued["push-grid"][-2] == root / target
        assert continued["aim-pairs"][-1] == root / target / "aim_pairs"
    with pytest.raises(ValueError, match="Select one"):
        list(pipeline(root, previous, glide_grip=True, sustained_catch=True))
    with pytest.raises(ValueError, match="Select one"):
        list(pipeline(root, previous, glide_grip=True, damped_catch=True))
    for key, tag in (("traction", "glide_roll"), ("preload", "glide_preload")):
        mixed = dict(
            pipeline(
                root,
                previous,
                glide_grip=True,
                foot_load=True,
                videos=True,
                **{key: True},
            )
        )
        assert mixed["review"][-1] == tag + "_stance"
        assert mixed["catch"] == glide["catch"]
        assert "inside" in mixed and "recovery-grid" in mixed
    with pytest.raises(ValueError, match="Select one"):
        list(pipeline(root, previous, glide_grip=True, steady_grip=True))
    with pytest.raises(ValueError, match="Select one"):
        list(pipeline(root, previous, arm_guard=True, steady_grip=True))
    tuned = dict(pipeline(root, previous, traction=True, workers=2))
    assert "traction-film" not in tuned
    assert list(tuned).index("transfer") < list(tuned).index("traction")
    assert root / "roll_grip/train" in tuned["inverse"]
    assert "review" not in tuned
    together = dict(
        pipeline(root, previous, arm_guard=True, traction=True, videos=True, workers=3)
    )
    assert all(command(a) for a in together.values())
    assert together["review"][-1] == "guarded_roll"
    cached = dict(
        pipeline(
            root,
            previous,
            arm_guard=True,
            traction=True,
            videos=True,
            workers=3,
            share_graphs=True,
        )
    )
    eligible = {
        "pickup",
        "carry",
        "support",
        "refine-support",
        "catch",
        "transition",
        "traction",
        "pressure",
        *(f"push{i}" for i in range(1, 11)),
    }
    assert {key for key, line in cached.items() if "--share-graphs" in line} == eligible
    for key, line in cached.items():
        assert [x for x in line if x != "--share-graphs"] == together[key]
    second = dict(
        pipeline(
            root,
            previous,
            arm_guard=True,
            preload=True,
            videos=True,
            workers=3,
            share_graphs=True,
        )
    )
    assert all(command(a) for a in second.values())
    assert second["traction"] == cached["traction"]
    assert second["traction-film"][6] == root / "guarded_preload/first_traction"
    assert second["preload-film"][6] == root / "guarded_preload/traction"
    assert second["preload"][-2:] == ["--share-graphs", "--preload"]
    assert second["preload"][2] == root / "retuned"
    assert second["preload-aim"][2] == root / "preload_fit"
    assert second["preload-aim"][4] == root / "preload_aim"
    assert second["review"][-1] == "guarded_preload"
    for name in ("fixed", "pressure", "pressure-gradient", "inverse"):
        assert second[name][2] == root / "preload_aim"
    for name in ("preload-gradient", "preload-validation", "preload-film"):
        assert second[name][1:5] == second["preload"][1:5]
    assert together["catch"][-7:] == guarded["catch"][-7:]
    release = together["traction"][1:5]
    assert release[1:] == [
        root / "transferred",
        root / "observed",
        root / "traction_fit",
    ]
    for name in ("traction-gradient", "traction-validation", "traction-film"):
        assert together[name][1:5] == release
    assert together["traction-validation"][5:8] == [
        release[-1] / "validation",
        "--calibrated",
        root / "retuned",
    ]
    assert together["traction-film"][5:] == [
        release[-1] / "validation",
        root / "guarded_roll/traction",
        "--calibrated",
        root / "retuned",
    ]
    assert together["retune"][2:6] == [
        release[-1],
        release[2],
        root / "retuned",
        "--retune-release",
    ]
    for name in ("fixed", "pressure", "pressure-gradient", "inverse"):
        assert together[name][2] == root / "retuned"
    mixed = dict(pipeline(root, previous, specialize=True))
    assert "support" not in mixed and "--specialize" in mixed["inverse"]
    assert mixed["inverse"][6] == root / "balanced/train"
    with pytest.raises(ValueError, match="workers"):
        list(pipeline(root, previous, 0))


def test_replay_one_pad_random_failure_with_original_encoder_draw(tools):
    pytest.importorskip("mujoco", minversion="3.10")
    from evaluate_g1_drive_transfer import cases
    from g1_pad_edges import edge_case

    seed = 1472980063
    args = dict(response="pad-random", radius_jitter_mm=1.5, rubber_jitter=0.04)
    (row,) = cases(seed, 1, **args, pad_indices=[15292])
    assert row == edge_case(15292, seed, 1.0, 1.0, 120.0, 1.5, 0.04, random_pads=True)
    assert row["delay"] == 10 and row["noise_slot"] == 28
    assert row["offset"] == [0.003, -0.002, -0.002]
    for keys in [[0, 0], [-1], [24576], [2.0]]:
        with pytest.raises(ValueError, match="indices"):
            list(cases(seed, len(keys), **args, pad_indices=keys))
    with pytest.raises(ValueError, match="indices"):
        list(cases(seed, 1, response="boundary", pad_indices=[8]))


def test_contact_summary_does_not_credit_a_return_or_saturated_push(tools):
    pytest.importorskip("mujoco", minversion="3.10")
    from evaluate_g1_drive_transfer import pressure_summary

    def example(breaks=0, saturation=0):
        clean = dict(contact_breaks=0, guard_contact_steps=0, backside_steps=0)
        return dict(
            unloaded_steps=0,
            motion_valid=True,
            swish=True,
            saturated_joints=saturation,
            hands=dict(left=dict(clean, contact_breaks=breaks), right=clean),
        )

    shots = [example(), example(1), example(saturation=1), example()]
    result = pressure_summary(
        shots, [dict(push_pair_ms=t) for t in [58.0, 58.0, 58.0, 56.0]]
    )
    assert result["continuous_contact_shots"] == 3
    assert result["full_push_shots"] == 3
    assert result["continuous_full_push_swishes_without_saturation"] == 1


def test_stratified_lifts_cross_the_resets_and_keep_target_directions_independent(
    tools,
):
    for module in ("torch", "casadi", "scipy", "mujoco"):
        pytest.importorskip(module)
    from g1_pad_trials import sample

    for i in (8192, 8411, 13333):
        a = sample(i, boundary=True)[0]
        b = sample(i, boundary=True)[0]
        np.testing.assert_array_equal(a, b)
        for d in [2.0, 2.6, 3.2]:
            chosen = a[:24][abs(a["target"][:24, 0] - d) < 0.02]
            assert np.unique(np.sign(chosen["offset"]), axis=0).shape == (8, 3)
            np.testing.assert_array_equal(
                np.sort(chosen["lag"]), [0, 0, 4, 4, 7, 7, 10, 10]
            )
        sides = np.sign(a["offset"][:24, 1] * a["target"][:24, 1])
        assert set(sides) == {-1.0, 1.0}


def test_forecast_uses_aligned_measurements_and_excludes_validation_profiles(tools):
    torch = pytest.importorskip("torch")
    from g1_pressure_forecast import measurements, train

    from embodiedforge.basketball.ball_response import forecast_model

    samples = np.zeros((3, 52, 5), dtype=np.float32)
    samples[:, 11, 2] = -0.24
    samples[:, 14, 3] = -0.57
    samples[:, 37:40, 0] = 4.0
    samples[:, 37:40, 1] = 6.0
    samples[:, 44, 4] = -0.5
    labels = measurements(samples)
    np.testing.assert_allclose(
        labels[0, [0, 1, 6, 7, 9]], [-0.24, -0.57, -2.0, 10.0, -0.5]
    )
    width = forecast_model()[0].in_features
    rng = torch.Generator().manual_seed(54)
    x = torch.randn((36, width), generator=rng)
    y = torch.randn((36, labels.shape[-1]), generator=rng)
    state = torch.get_rng_state()
    first, info = train(x, y, 24, 1)
    torch.testing.assert_close(state, torch.get_rng_state())
    assert info["training_examples"] == 24
    assert info["validation_examples"] == 12
    x[24:] *= 7
    y[24:] += 1
    second, _ = train(x, y, 24, 1)
    for name in first:
        torch.testing.assert_close(first[name], second[name], atol=0, rtol=0)


@pytest.mark.parametrize(
    "mode, jitter", [("pad-random", 0.0), ("pad-random", 1.5), ("pad-edge", 1.5)]
)
def test_opposite_bearing_changes_only_the_lateral_aim(tools, mode, jitter):
    from evaluate_g1_drive_transfer import cases

    kw = dict(response=mode, radius_jitter_mm=jitter, rubber_jitter=0.04)
    direct = list(cases(713, 27, **kw))
    opposite = list(cases(713, 27, opposite_bearing=True, **kw))
    for a, b in zip(direct, opposite, strict=True):
        assert b["spot"]["aim_error"] != 0
        assert b["spot"]["angle"] == b["spot"]["aim_error"]
        if not jitter:
            assert a["radius"] == pytest.approx(0.120)
        for key in ("aim_error", "angle"):
            b["spot"][key] *= -1
        assert a == b
    with pytest.raises(ValueError, match="bearings"):
        next(cases(19, 1, response="boundary", opposite_bearing=True))


def test_support_grid_uses_exact_reset_delay_and_encoder_slot(tools):
    pytest.importorskip("mujoco", minversion="3.10")
    from evaluate_g1_drive_transfer import cases
    from g1_support_cases import COUNT, SEED, settings, trial

    assert COUNT == 6144
    opts = dict(response="support-grid", radius_jitter_mm=1.5, rubber_jitter=0.04)
    batch = list(cases(SEED, 48, **opts))
    assert batch[0]["radius"] == 0.120 and set(batch[0]["rubber"].values()) == {1}
    assert batch[16]["radius"] == pytest.approx(0.1185)
    assert batch[47]["radius"] == pytest.approx(0.1215)
    assert batch[47]["noise_slot"] == 15 and batch[47]["noise_batch"] == 16
    assert batch[47]["noise_seed"] == batch[15]["noise_seed"] == SEED
    assert batch[47]["delay"] == 10 and batch[39]["delay"] == 0
    assert batch[47]["offset"] == batch[39]["offset"] == [0.003, 0.002, 0.002]
    for i in (1583, 1629, 4966, COUNT - 1):
        assert (
            settings(i)["slot"] == i % 16 and trial(i)["noise_seed"] == SEED + i // 48
        )
        assert trial(i)["spot"]["name"] == "R-Elbow"
        assert json.loads(json.dumps(trial(i))) == trial(i)
    for i in (-1, COUNT, 3.2):
        with pytest.raises(ValueError, match="index"):
            trial(i)
    with pytest.raises(ValueError, match="Support grid"):
        list(cases(SEED + 1, 1, **opts))
    with pytest.raises(ValueError, match="Support grid"):
        list(cases(SEED, 1, response="support-grid"))


def test_stress_grid_preserves_encoder_batch_and_intermediate_lags(tools):
    pytest.importorskip("mujoco", minversion="3.10")
    from evaluate_g1_drive_transfer import cases
    from g1_support_cases import SEED, STRESS_COUNT, STRESS_SEED, trial

    opts = dict(response="support-stress", radius_jitter_mm=1.5, rubber_jitter=0.04)
    rows = list(cases(STRESS_SEED, 96, **opts))
    assert STRESS_COUNT == 12288
    assert [item["delay"] for item in rows[::8]] == [0, 4, 7, 10] * 3
    for i, row in enumerate(rows):
        assert row == trial(i, stress=True)
        assert row["noise_slot"] == i % 32
        assert row["noise_batch"] == 32
        assert row["encoder_sigma"] == 0.00023
    failed = trial(9579, stress=True)
    assert failed["delay"] == 4 and failed["radius"] == pytest.approx(0.1215)
    assert failed["noise_slot"] == 11 and failed["noise_seed"] == STRESS_SEED + 99
    for seed, count in [(SEED, 1), (STRESS_SEED, STRESS_COUNT + 1)]:
        with pytest.raises(ValueError, match="Support grid"):
            next(cases(seed, count, **opts))


def test_six_tip_film_uses_real_dead_interval_and_distinct_foot_renderer(tools):
    for name in ("casadi", "trimesh", "PIL", "scipy"):
        pytest.importorskip(name)
    from g1_support_cases import versions
    from render_g1_continuity import aligned, select_tick
    from render_g1_six_fingers import Trial
    from render_g1_support import Detail, recording

    assert Detail is not Trial and callable(recording)
    assert versions(4)[-3:] == ("stage4", "previous", "updated")
    assert versions(7)[-3:] == ("stage7", "previous", "updated")
    with pytest.raises(ValueError, match="checkpoint"):
        versions(0)
    x = np.zeros((2, 220, 2, 3))
    x[:, 67:155] = 1
    x[0, 109:113, 1, 0] = [0.1, 0.04, 0.02, 0.08]
    # Extra contacts outside the 60-330 ms support measurement must be ignored.
    x[:, 165:] = 9
    assert select_tick(x, "regression") == (
        111,
        1,
        0,
        [(67, 109), (67, 155)],
        (109, 113),
    )
    assert select_tick(x[::-1], "loss") == (
        111,
        1,
        0,
        [(67, 155), (67, 109)],
        (109, 113),
    )
    # A loaded tip can fall below the higher margin without leaving the ball.
    x[0, 109:113, 1, 0] = [0.51, 0.5, 0.35, 0.51]
    assert select_tick(x, "minimum")[-1] == (0, 0)
    assert select_tick(x, "minimum", 0.5)[-1] == (110, 112)
    # Never clip the reported break to the other run's overlapping hold.
    x[1, 107:113, 0, 1] = 0.25
    assert select_tick(x, "minimum", 0.5)[-1] == (110, 112)
    # A delayed onset is different from losing contact mid-way.
    x[0, :113] = 0
    assert select_tick(x, "minimum")[-1] == (0, 0)

    from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS

    shots = []
    for loads in x:
        patch = np.zeros((230, 2, len(PATCHES)))
        group = np.zeros((230, 2, len(REGIONS)))
        for j, digit in enumerate(("index", "middle", "ring")):
            patch[10:, :, list(PATCHES).index(digit)] = loads[:, :, j]
            group[10:, :, REGIONS.index(digit)] = loads[:, :, j]
        shots.append(
            SimpleNamespace(
                hand_patch_loads_n=patch,
                hand_region_loads_n=group,
                metrics={},
                states=np.arange(230)[:, None],
                commands=np.arange(230)[:, None],
                net=np.arange(230)[:, None],
            )
        )
    clips, actual = aligned(shots, 10)
    np.testing.assert_array_equal(actual, x)
    assert clips[0].states[0, 0, 0] == 10
    shots[1].hand_patch_loads_n[121, 1, list(PATCHES).index("index")] = 0
    with pytest.raises(AssertionError):
        aligned(shots, 10)


def test_guide_direction_moves_only_the_late_left_arm_pulses(tools):
    pytest.importorskip("casadi")
    from g1_guide_start import direction, reference_commands

    rng = np.random.default_rng(42713)
    gradient = rng.normal(size=(3, 7))
    samples = [gradient, gradient, -gradient * 3000]
    arm = direction(samples, (14, 170), 4.8)
    base = arm[0].reshape(10, 17)
    assert (base[3:6, 3:10] * gradient).sum() == pytest.approx(0.0048)
    assert np.count_nonzero(arm) == 21
    commands = rng.normal(size=(3, 104, 29))
    original = commands.copy()
    pulses = rng.normal(size=(84, 10))
    adjusted = reference_commands(commands, pulses, arm)
    np.testing.assert_array_equal(commands, original)
    np.testing.assert_array_equal(adjusted[:, 84:], original[:, 84:])
    np.testing.assert_array_equal(adjusted[:, :, :15], original[:, :, :15])
    np.testing.assert_array_equal(adjusted[:, :, 22:], original[:, :, 22:])
    np.testing.assert_allclose(
        adjusted[:, :84], original[:, :84] + np.pad(pulses @ base, ((0, 0), (12, 0)))
    )
    with pytest.raises(ArithmeticError):
        direction([np.zeros_like(gradient)], arm.shape, 1.0)
    with pytest.raises(ValueError):
        direction(samples, arm.shape, np.inf)
    arm[1, 0] = 0.5
    with pytest.raises(ValueError):
        reference_commands(commands, pulses, arm)


def test_guide_step_replays_native_objective_and_enforces_margin(tools):
    pytest.importorskip("casadi")
    from fit_g1_contact import _solve
    from g1_contact_loss import NormalEquations

    shape = (1, 17)
    coeffs = np.ones((1, 1))
    adjust = SimpleNamespace(
        shape=shape,
        margin=0.0085,
        apply=lambda w: 0.1 - np.max(abs(w)),
        system=lambda w, linearize: NormalEquations(w.size if linearize else 0),
    )

    def evaluate(w, linearize):
        eq = NormalEquations(17 if linearize else 0)
        eq.add(w[0] - 0.03, 0.01, np.eye(17))
        return [(eq, dict(min_foot_n=22.0))]

    def solve(value):
        return list(
            _solve(adjust, coeffs, evaluate, 2, first_step=np.full(shape, value))
        )

    first, second = solve(0.012)
    assert first["updates"] == 1 and second["updates"] == 2
    assert first["initial_loss"] == pytest.approx(17 * 3**2)
    assert first["loss"] == pytest.approx(17 * 1.8**2)
    assert first["loss"] > second["loss"] > 0
    assert second["initial_loss"] == first["initial_loss"]

    def with_load(w, linearize):
        ((row, metrics),) = evaluate(w, linearize)
        return [(row, dict(metrics, peak_demand_fraction=100 * float(abs(w).max())))]

    def below_limit(old, new):
        return new["peak_demand_fraction"] < 1

    (reduced,) = _solve(adjust, coeffs, with_load, 1, accept=below_limit)
    assert 0 < reduced["peak_demand_fraction"] < 1
    assert 0 < reduced["loss"] < reduced["initial_loss"]
    with pytest.raises(ArithmeticError, match="violated contact"):
        list(
            _solve(
                adjust,
                coeffs,
                with_load,
                1,
                accept=below_limit,
                first_step=np.full(shape, 0.012),
            )
        )
    for rejected in (-0.01, 0.0, 0.095, np.nan):
        with pytest.raises(ArithmeticError):
            solve(rejected)


def test_support_transfer_is_json_safe_for_numpy_durations(
    tools, tmp_path, monkeypatch
):
    import g1_support_cases as cases
    from review_g1_shot import support_transfer

    from embodiedforge.runtime.hashing import file_sha256

    folder = tmp_path / "support_grid"
    folder.mkdir()
    monkeypatch.setattr(cases, "COUNT", 2)
    path = folder / "pairs.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for i in range(2):
            both = dict(six_ms=220, longest_ms=184)
            lift = dict(previous=dict(both=both), current=dict(both=both))
            print(json.dumps(dict(trial=cases.trial(i), lift=lift)), file=stream)
    manifest = dict(policy_sha256="current", court_sha256="court")
    report = dict(
        seed=cases.SEED,
        trials=2,
        response="support-grid",
        court="arena",
        pairs_sha256=file_sha256(path),
        previous=dict(policy_sha256="previous"),
        current=dict(**manifest, lift={}, valid_swishes=2),
    )
    (folder / "summary.json").write_text(json.dumps(report), encoding="utf-8")
    actual = np.array([[220.0, 184.0], [220.0, 182.0]])
    result = support_transfer(tmp_path, manifest, actual)
    assert json.loads(json.dumps(result, allow_nan=False))["unchanged"] == 1
    assert result["max_ms"] == 2


def test_hold_counts_include_threshold_and_validate_time_grid(tools):
    from review_g1_shot import hold_counts

    spans = [0, 2, 98, 100, 102, 270]
    counts = hold_counts(spans)
    assert len(counts) == 136
    for i, n in enumerate(counts):
        assert n == sum(t >= 2 * i for t in spans)
    for bad in ([], [-2], [272], [2.1], [1], [np.nan], [np.inf], [[10]]):
        with pytest.raises(ValueError):
            hold_counts(bad)


def test_six_tip_support_excludes_shaft_and_uses_one_shared_interval(tools):
    from g1_finger_loads import LIFT, SUPPORT, lift_loads
    from review_g1_shot import tip_counts

    from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS

    delay = 10
    start, stop = LIFT.start + delay, LIFT.stop + delay
    patches = np.zeros((220, 2, len(PATCHES)))
    grouped = np.zeros((220, 2, len(REGIONS)))
    for digit in SUPPORT:
        patches[:, :, list(PATCHES).index(digit)] = 2
        grouped[:, :, REGIONS.index(digit)] = 2
    # Keep the grouped load unchanged when the right index rolls onto its shaft.
    tip = list(PATCHES).index("index")
    end = list(PATCHES).index("index_end")
    patches[start : start + 60, 1, tip] = 0.1
    patches[start : start + 60, 1, end] = 1.9
    patches[stop - 1, 1, tip] = 0.5
    patches[stop - 1, 1, end] = 1.5
    actual = lift_loads(grouped, delay, patches=patches)
    assert actual["both"]["longest_ms"] == 270
    assert actual["tips"] == dict(
        six_ms=150,
        longest_ms=150,
        longest_over_half_n_ms=148,
        longest_over_one_n_ms=148,
        best_150ms_floor_n=0.5,
        outside_tip_samples=60,
    )
    (counts,) = tip_counts([[actual["tips"]]])
    assert [col[75] for col in counts] == [1, 0, 0]
    with pytest.raises(ValueError, match="interval"):
        tip_counts([[dict(actual["tips"], best_150ms_floor_n=0.51)]])
    with pytest.raises(ValueError, match="thresholds"):
        tip_counts([[dict(actual["tips"], longest_over_one_n_ms=150)]])
    patches[stop - 1, 1, tip] = 1
    assert (
        lift_loads(grouped, delay, patches=patches)["tips"]["longest_over_one_n_ms"]
        == 148
    )
    with pytest.raises(ValueError, match="patch"):
        lift_loads(grouped, delay, patches=patches[: stop - 1])
    for invalid in (np.nan, 3, -0.1):
        patches[stop - 1, 1, tip] = invalid
        with pytest.raises(ValueError, match="Inconsistent"):
            lift_loads(grouped, delay, patches=patches)


def test_paired_replays_bound_outstanding_work_and_preserve_order(tools):
    from evaluate_g1_drive_transfer import _pairs

    class Queue:
        def map(self, fn, batch):
            assert len(batch) <= 36
            return iter(batch)

    assert list(_pairs(Queue(), iter(range(147)), 3)) == list(range(147))


def test_support_edge_preserves_noise_across_both_radii_and_all_pads(tools):
    from audit_g1_support_edges import COUNT, LAG, PADS, SHAPE, trial

    assert COUNT == 131072
    seed = 4465
    for i, slot in [(0, 0), (16, 13), (70, 22), (127, 31)]:
        baseline = None
        for side in (0, 1):
            settings = set()
            for pad in range(len(PADS)):
                index = int(np.ravel_multi_index((i, side, pad, slot), SHAPE))
                item = trial(index, seed)
                assert item.pop("radius") == pytest.approx([0.1185, 0.1215][side])
                settings.add(tuple(item.pop("rubber").values()))
                assert item["noise_seed"] == seed + i
                assert item["noise_slot"] == slot
                assert item["noise_batch"] == 32
                assert item["delay"] == int(LAG[slot])
                if baseline is None:
                    baseline = item
                assert item == baseline
            assert len(settings) == 16
    for invalid in (-1, COUNT, False):
        with pytest.raises(ValueError, match="index"):
            trial(invalid)


def test_support_edge_counts_require_the_same_reset_across_materials(tools):
    from audit_g1_support_edges import summarize

    from embodiedforge.basketball.finger_loads import sustained, tip_support

    weak = np.ones((1024, 135))
    # Two failing pads on the same reset, one on a different radius.
    weak[[1, 1 + 32, 1 + 512], 68] = 0.1
    weak[5, 68] = 0.5
    stats = sustained(weak)
    for i in [1, 5, 14]:
        raw = np.broadcast_to(weak[i, :, None, None], (135, 2, 3))
        single = tip_support(raw, raw)
        assert all(v[i] == single[k] for k, v in stats.items())
    result = summarize(
        {
            **stats,
            "loaded_outside_tips": np.zeros(1024),
            "peak_guard_n": np.zeros(1024),
        }
    )
    assert result["paired_resets"] == 64
    cut = result["thresholds"]
    assert cut["longest_ms"]["150"] == dict(shots=1021, every_pad=62)
    assert cut["longest_over_half_n_ms"]["150"] == dict(shots=1020, every_pad=61)
    assert cut["longest_over_one_n_ms"]["100"] == dict(shots=0, every_pad=0)
    assert result["paired_span_ms"]["max"] == 134
    with pytest.raises(ValueError, match="complete"):
        summarize(dict(longest_ms=weak[:, 0][:-1]))
    with pytest.raises(ValueError, match="nonnegative"):
        sustained(-weak)


def test_stress_replay_uses_original_encoder_stream_and_opposite_pads(tools):
    from g1_support_cases import STRESS_COUNT, settings, trial

    assert STRESS_COUNT == 12288
    a = trial(9579, stress=True)
    assert a["radius"] == pytest.approx(0.1215)
    assert a["delay"] == 4 and a["offset"] == [-0.003, 0.002, 0.002]
    assert a["noise_seed"] == 5751996 and a["encoder_sigma"] == 0.00023
    assert a["noise_batch"] == 32 and a["noise_slot"] == 11
    b = trial(9515, stress=True)
    assert a["rubber"] == b["rubber"] and b["radius"] == 0.12
    assert settings(9579, stress=True)["shift"] == [1.5, -0.04, 0.04, 0.04, -0.04]
    with pytest.raises(ValueError, match="index"):
        trial(9579)


def test_sliding_movie_uses_lowest_load_and_shared_velocity(tools):
    for name in ("casadi", "trimesh", "PIL", "scipy"):
        pytest.importorskip(name)
    from render_g1_sliding import focus

    def make_prediction():
        n = np.ones((135, 2, 3))
        return SimpleNamespace(force=n, loaded=n > 0.1, speed=np.full_like(n, 75.0))

    a, b = make_prediction(), make_prediction()
    b.force[60, 0, 2] = 0
    b.loaded[60, 0, 2] = False
    b.speed[60, 0, 2] = 400
    b.speed[66, 1, 0] = 100
    b.speed[75, 0, 1] = 2
    assert focus("shortest", a, b) == (60, 0)
    assert focus("fastest", a, b) == (66, 1)
    assert focus("typical", a, b) == (75, 0)
    assert focus("stress", a, b) == (60, 0)


def test_boundary_restarts_distinguish_first_touch_from_later_unloading(tools):
    for name in ("casadi", "trimesh", "PIL", "scipy"):
        pytest.importorskip(name)
    from render_g1_continuity import restart_choices, select_tick

    def row(old, new):
        return dict(tip_intervals=dict(previous=old, current=new))

    single = [[50, 150]]
    onset = [[41, 42], [59, 150]]
    settled = [[42, 70], [77, 155]]
    rows = [
        row(single, onset),
        row(single, settled),
        row(single, [[49, 52], [69, 157]]),
        row(onset, single),
    ]
    assert restart_choices(rows) == {
        0: "restart",
        2: "restart",
        1: "held",
        3: "restored",
    }
    assert restart_choices([row(single, single)]) == {0: "single"}
    with pytest.raises(ValueError, match="No simultaneous"):
        restart_choices([row(single, [])])
    forces = np.zeros((2, 220, 2, 3))
    forces[:, 41:151] = 1.1
    forces[1, 42:59, 0, 0] = 0.1
    forces[1, 70:77, 1, 2] = 0.06
    for key, expected in (
        ("restart", (50, 0, 0, (42, 59))),
        ("held", (73, 1, 2, (70, 77))),
    ):
        tick, hand, digit, _, pair = select_tick(forces, key)
        assert (tick, hand, digit, pair) == expected
    assert select_tick(forces[::-1], "restored")[-1] == (42, 59)
    with pytest.raises(ValueError, match="internal break"):
        select_tick(forces, "restored")


def test_encoder_trim_pipeline_precedes_post_release_fit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    root = Path("trial")
    stages = dict(
        pipeline(
            root,
            Path("original"),
            encoder_trim=True,
            foot_load=True,
            smooth_lift=True,
            traction=True,
        )
    )
    assert list(stages).index("inverse") < list(stages).index("encoder-trim")
    assert list(stages).index("encoder-trim") < list(stages).index("foot-load")
    inverse = stages["inverse"]
    trim = stages["encoder-trim"]
    assert "--specialize" in inverse
    assert trim[2:5] == [inverse[6], root / "observed", root / "supplement"]
    assert trim[5] == inverse[inverse.index("--save-examples") + 1]
    assert trim[6] == inverse[inverse.index("--save-supplement") + 1]
    assert trim[7] == stages["foot-load"][2] == root / "before_stance/train"
    assert stages["foot-load"][3] == root / "roll_trim_stance/train"
    assert stages["before-stance"][-3] == trim[-1]
    original = dict(pipeline(root, Path("original"), specialize=True))
    assert "encoder-trim" not in original
    assert "--save-examples" not in original["inverse"]


def test_middle_capsule_remeasures_launch_before_fitting_contact(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    root, previous = Path("trial"), Path("original")
    stages = dict(
        pipeline(
            root,
            previous,
            middle_capsule=True,
            videos=True,
            foot_load=True,
            encoder_trim=True,
            support_reference=Path("prior/deploy"),
            depth_reference=Path("prior"),
        )
    )
    depth = root / "preloaded_cap_trim_stance"
    assert stages["depth"] == [
        "review_g1_depth.py",
        Path("prior"),
        depth,
        depth / "depth",
        "--group",
        "extreme",
    ]
    original = previous / "deploy/court.xml"
    teacher = root / "cap_nominal"
    court, observed = teacher / "court.xml", root / "cap_observed"
    assert stages["middle-capsule"][1:] == [
        original,
        root / "preload_aim",
        root / "catch_smooth",
        teacher,
    ]
    assert stages["preload-film"][6] == root / "before_capsule/traction"
    assert stages["support-film"][-1] == root / "before_capsule/support"
    assert stages["cap-observed"][1:7] == [
        court,
        observed,
        "--profiles",
        8192,
        "--transfer-lift",
        root / "catch_smooth",
    ]
    assert "--reuse" not in stages["cap-observed"]
    assert stages["cap-readout"][1:] == [court, observed, root / "cap_read"]
    assert stages["cap-retune"][1:6] == [
        court,
        teacher,
        observed,
        root / "cap_retuned",
        "--retune-middle",
    ]
    assert (
        stages["inverse"][:5]
        == stages["fixed"][:5]
        == [
            "fit_g1_ball_inverse.py",
            court,
            root / "cap_retuned",
            root / "cap_read",
            observed,
        ]
    )
    assert stages["encoder-trim"][3] == observed
    assert stages["foot-load"][3] == root / "preloaded_cap_trim_stance/train"
    for step in (
        "supplement",
        "projection",
        "pressure",
        "pressure-gradient",
        "foot-load",
    ):
        assert stages[step][1] == court
    for step in ("fixed-export", "before-stance", "export", "gradcheck"):
        assert stages[step][2] == court
    assert stages["holdout"][1] == root / "fixed/deploy" == stages["fixed-arena"][2]
    assert "--compare-lifts" not in stages["tight"]
    assert "--compare-lifts" in stages["support_grid"]
    assert "--compare-lifts" in stages["support_stress"]
    assert "--compare-lifts" in stages["support_boundary"]
    default = dict(pipeline(root, previous, preload=True, smooth_lift=True))
    assert "middle-capsule" not in default
    assert default["inverse"][1] == original


def test_capsule_nominal_requires_same_lift_and_fresh_paired_trials(
    tools, monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    import g1_lift_readout
    from fit_g1_nominal_inverse import capsule_lift

    from embodiedforge.basketball.hand_geometry import MIDDLE_END_MM
    from embodiedforge.basketball.scene import (
        CRADLE_COURT_SHA256,
        MIDDLE_CAPSULE_SHA256,
    )
    from embodiedforge.runtime.hashing import file_sha256

    timing = {"start_tick": 30}
    weights = tmp_path / "lift.npz"
    weights.write_bytes(b"measured")
    common = dict(
        court_sha256=MIDDLE_CAPSULE_SHA256,
        transfer_court_sha256=CRADLE_COURT_SHA256,
        transfer_run_sha256="source",
        support_timing=timing,
        lift_sha256=file_sha256(weights),
    )
    info = dict(common, kind="g1-middle-capsule", checkpoint_sha256="teacher")
    (tmp_path / "run.json").write_text(json.dumps(info))
    actor = SimpleNamespace(source_sha256="teacher", lift_feedback=None)
    contract = dict(middle_capsule_end_mm=list(MIDDLE_END_MM))
    meta = dict(common, contract=contract)
    monkeypatch.setattr(g1_lift_readout, "load_weights", lambda path: path)
    monkeypatch.setattr(
        g1_lift_readout,
        "support_window",
        lambda _: SimpleNamespace(contract=lambda: timing),
    )

    def read(**changes):
        return capsule_lift(tmp_path, actor, tmp_path, {**meta, **changes})

    pickup, fields = read()
    assert pickup == weights
    assert fields["capsule_sha256"] == file_sha256(tmp_path / "run.json")
    for change in (
        dict(initial_pairs_sha256="old"),
        dict(court_sha256=CRADLE_COURT_SHA256),
        dict(transfer_run_sha256="other"),
        dict(support_timing={}),
        dict(contract=dict(middle_capsule_end_mm=[1, 2, 3])),
    ):
        with pytest.raises(ValueError, match="fresh middle capsule"):
            read(**change)
    weights.write_bytes(b"other lift")
    with pytest.raises(ValueError, match="fresh middle capsule"):
        read()


def test_soft_release_uses_remeasured_pairs_before_retraining_aim(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    root = Path("trial")
    settings = dict(sustained_catch=True, foot_load=True, workers=2, share_graphs=True)
    ordinary = dict(pipeline(root, Path("prior"), **settings))
    assert not any(key.startswith("soft-") for key in ordinary)
    plan = dict(pipeline(root, Path("prior"), soft_release=True, **settings))
    sequence = list(plan)
    assert sequence[sequence.index("cap-retune") : sequence.index("fixed") + 1] == [
        "cap-retune",
        "soft-release",
        "soft-gradient",
        "soft-aim",
        "soft-validation",
        "fixed",
    ]
    court = root / "cap_nominal/court.xml"
    pairs = root / "cap_observed"
    fit = root / "cap_soft_fit"
    start = root / "cap_retuned"
    calibrated = root / "cap_soft_nominal"
    for step in ("soft-release", "soft-gradient", "soft-validation"):
        assert plan[step][1:5] == [court, start, pairs, fit]
    assert (
        "--share-graphs" in plan["soft-release"]
        and "--soft-release" in plan["soft-release"]
    )
    assert plan["soft-aim"][1:6] == [court, fit, pairs, calibrated, "--retune-release"]
    assert (
        plan["fixed"][1:5]
        == plan["inverse"][1:5]
        == [court, calibrated, root / "cap_read", pairs]
    )
    assert root / "sustained_preload_cap_soft_stance/train" in plan["foot-load"]


def test_balanced_release_consumes_the_reaimed_soft_policy_and_rebuilds_feedback(
    monkeypatch,
):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    root = Path("training")
    plan = dict(
        pipeline(
            root,
            Path("prior"),
            balanced_release=True,
            foot_load=True,
            videos=True,
            workers=3,
            share_graphs=True,
        )
    )
    keys = list(plan)
    assert keys[keys.index("soft-film") : keys.index("fixed") + 1] == [
        "soft-film",
        "balanced-release",
        "balanced-gradient",
        "balanced-aim",
        "balanced-validation",
        "balanced-film",
        "fixed",
    ]
    fit = root / "cap_balanced_fit"
    init = root / "cap_soft_nominal"
    retuned = root / "cap_balanced_nominal"
    matches = [root / "cap_nominal/court.xml", init, root / "cap_observed", fit]
    for entry in (
        "balanced-release",
        "balanced-gradient",
        "balanced-validation",
        "balanced-film",
    ):
        assert plan[entry][1:5] == matches
    assert "--balanced-release" in plan["balanced-release"]
    assert plan["soft-aim"][4] == init
    assert plan["balanced-aim"][2:5] == [fit, root / "cap_observed", retuned]
    assert plan["fixed"][2] == plan["inverse"][2] == retuned
    assert root / "cap_soft_fit/handoff" in plan["soft-film"]
    assert root / "preloaded_cap_balanced_stance/handoff" in plan["balanced-film"]


@pytest.mark.parametrize("balanced", [False, True])
def test_traction_refines_the_forecast_arm_before_inverse(monkeypatch, balanced):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    root = Path("pad")
    plan = dict(
        pipeline(
            root,
            Path("prior"),
            pad_traction=True,
            balanced_release=balanced,
            foot_load=True,
            videos=True,
            workers=2,
            share_graphs=True,
        )
    )
    prefix = "preloaded_cap_balanced" if balanced else "preloaded_cap"
    path = root / "pad_traction"
    keys = list(plan)
    assert keys[keys.index("pressure") : keys.index("inverse") + 1] == [
        "pressure",
        "pressure-gradient",
        "pad-traction",
        "pad-gradient",
        "inverse",
    ]
    fit = plan["pad-traction"]
    assert fit[1:6] == plan["pressure"][1:6] == plan["pad-gradient"][1:6]
    assert fit[6:11] == [path, "--traction-from", root / "pressure", "--updates", 5]
    assert fit[-3:] == ["--workers", 2, "--share-graphs"]
    assert "--guide-mm" not in fit
    assert path / "gradient.json" in plan["pad-gradient"]
    for step in (
        "pressure-progress",
        "pressure-film",
        "inverse",
        "push-grid",
        "pad-paths",
    ):
        assert path in plan[step]
    target = root / f"{prefix}_drag_stance"
    index = plan["pressure-progress"].index("--deployment")
    assert plan["pressure-progress"][index + 1] == target / "deploy"
    assert plan["pad-paths"][-2:] == [target, target / "pad_paths"]
    assert (
        keys.index("tight") < keys.index("pressure-progress") < keys.index("pad-paths")
    )
    assert target / "train" in plan["foot-load"]


def test_interval_catch_replays_wrist_contacts_on_original_court(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    root = Path("interval")
    plan = dict(
        pipeline(
            root,
            Path("prior"),
            interval_catch=True,
            middle_capsule=True,
            videos=True,
            workers=2,
        )
    )
    seed = root / "sustained_seat"
    assert plan["sustained-catch"][3] == seed
    assert plan["sustained-catch"][-1] == "--sustained"
    assert plan["catch"][-3:] == ["--interval", "--resume-from", seed]
    assert plan["wrist-film"][1:] == [
        Path("prior/deploy/court.xml"),
        seed,
        root / "catch_seat",
        root / "before_capsule/wrist_clearance",
    ]
    assert plan["inverse"][6] == root / "interval_preload_cap/train"


@pytest.mark.parametrize("share,folder", [(False, "rise_wrist"), (True, "rise_shared")])
def test_rise_replays_both_populations_and_relearns_pressure(
    monkeypatch, share, folder
):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_relaxed import command
    from train_g1_response import pipeline

    root = Path("training")
    steps = list(
        pipeline(
            root,
            Path("cradle"),
            workers=3,
            rise=not share,
            share_rise=share,
            videos=True,
            pad_traction=True,
            foot_load=True,
            share_graphs=True,
            near_reach=True,
        )
    )
    assert all(command(args) for _, args in steps)
    plan = dict(steps)
    assert len(plan) == len(steps)
    parent = root / "preloaded_cap_balanced_drag_stance"
    update = parent / folder / "updates"
    prior = root / "cap_observed"
    source = root / "cap_nominal/court.xml"
    work = root / folder
    final = root / f"{parent.name}_{folder}"
    assert list(plan).index("export") < list(plan).index("rise")
    assert plan["rise"][1:4] == [parent, prior, update]
    assert ("--share" in plan["rise"]) == share
    for factor in (1, 2, 4):
        check = plan[f"rise-corners-{factor}"]
        assert check[1:4] == [parent, prior, update]
        assert check[6] == factor
    assert plan["rise-wrist-film"][1:4] == [source, prior, update]
    assert plan["rise-film"][2:4] == [update / "previous.npz", update / "lift.npz"]
    assert plan["rise-observed"][1:7] == [
        source,
        work / "observed",
        "--reuse",
        prior,
        "--rise-lift",
        update,
    ]
    assert plan["rise-aim"][1:7] == [
        source,
        root / "cap_balanced_nominal",
        work / "observed",
        work / "nominal",
        "--previous-rise",
        prior,
    ]
    fresh = plan["rise-supplement"]
    assert fresh[1:4] == [source, update, work / "supplement"]
    assert fresh[fresh.index("--previous-lifts") + 1] == root / "supplement"
    assert plan["rise-projection"][2:5] == [
        work / "fixed/train",
        work / "supplement",
        work / "projection",
    ]
    assert plan["rise-inverse"][2:6] == [
        work / "nominal",
        work / "readout",
        work / "observed",
        work / "pad_traction",
    ]
    assert plan["rise-foot-load"][2:4] == [
        work / "before_stance/train",
        final / "train",
    ]
    assert plan["rise-export"][-1] == final / "deploy"
    for group in ("holdout", "extreme"):
        args = plan["rise_" + group]
        assert args[1:3] == [parent / "deploy", final / "deploy"]
        assert args[4:] == plan[group][4:]
        assert "--compare-lifts" not in args
    assert plan["tight"][1] == work / "fixed/deploy"
    assert work / "pad_traction" in plan["pressure-progress"]
    assert work / "supplement" in next(
        a for a in plan.values() if a[0] == "fit_g1_near_reach.py"
    )


@pytest.mark.parametrize("early", [False, True])
def test_mixed_rise_refits_the_last_two_sensors_when_support_is_early(
    monkeypatch, early
):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    root = Path("mixed")
    items = list(
        pipeline(
            root,
            Path("prior"),
            prepared_support=early,
            mixed_rise=not early,
            workers=2,
            foot_load=True,
            shallow_entry=True,
            videos=True,
        )
    )
    plan = dict(items)
    assert len(plan) == len(items)
    base = plan["export"][-1].parent
    warm = base / "rise_shared/updates"
    late = base / "rise_clock/updates"
    assert plan["rise-shared"][3] == warm
    assert plan["rise-shared-corners"][3:7] == [
        warm,
        warm.parent / "corners-2",
        "--factor",
        2,
    ]
    assert plan["rise"][3] == late
    assert plan["rise"][-6:] == [
        "--warm-start",
        warm,
        "--mixed-audit",
        warm.parent / "corners-2",
        "--updates",
        11,
    ]
    assert plan["rise-training"][2] == late
    if early:
        folder = base / "rise_prepared"
        assert plan["early-support"][2:5] == [
            root / "cap_observed",
            late,
            folder / "support",
        ]
        assert plan["prepared-support"][2:5] == [
            folder / "support",
            late,
            folder / "updates",
        ]
        assert plan["prepared-matched"][1:6] == [
            base,
            root / "cap_observed",
            late,
            folder / "updates",
            folder / "matched",
        ]
        for factor in (1, 2, 4):
            command = plan[f"prepared-corners-{factor}"]
            assert command[3:5] == [folder / "updates", folder / f"corners-{factor}"]
            assert "--prepared" in command
        assert plan["rise-observed"][5:7] == ["--prepared-lift", folder / "updates"]
        assert plan["rise-aim"][5] == "--previous-prepared"
        assert plan["prepared-catch"][1:] == [base, folder, folder / "catch"]
        assert "--hand-mesh" in plan["prepared-onset"]
        assert plan["prepared-onset"][1:5] == [
            base,
            root / "cap_observed",
            folder,
            folder / "onset",
        ]
        assert plan["prepared-progress"][1:5] == [
            base,
            root / "cap_observed",
            folder,
            folder / "progress",
        ]
        assert plan["prepared-training"][1:] == [base, folder, folder / "training"]
    else:
        folder = late.parent
        assert "prepared-support" not in plan
        assert "prepared-training" not in plan
        assert plan["rise-observed"][5:7] == ["--rise-lift", late]
        assert plan["rise-aim"][5] == "--previous-rise"
    assert plan["rise-supplement"][2:4] == [
        folder / "updates",
        root / folder.name / "supplement",
    ]
    assert plan["entry-fit"][2:4] == [
        root / folder.name / "observed",
        root / folder.name / "supplement",
    ]
    assert "shallow" in plan["entry-shallow"]
    assert list(plan).index("release-review") > list(plan).index("entry-film")


def test_pressure_gradient_preserves_nominal_check_and_restores_solver(tools):
    pytest.importorskip("casadi")
    import audit_g1_pad_gradient as audit

    opt = SimpleNamespace(tolerance=1e-14, iterations=30)
    world = SimpleNamespace(
        sim=SimpleNamespace(model=SimpleNamespace(opt=opt)),
        batch=SimpleNamespace(features=[np.eye(1)]),
    )
    changed = False
    settings = []

    def evaluate(w, linearize, *, contacts=None):
        settings.append((opt.tolerance, opt.iterations, linearize))
        if contacts is not None:
            contacts.append([1 + int(changed and opt.iterations > 30)])
        value = w[0] ** 2
        if not linearize and opt.tolerance == 1e-14:
            value += w[0] * 0.1
        return [(SimpleNamespace(loss=value, gradient=w), {})]

    world.evaluate = evaluate
    args = world, np.array([2.0]), np.array([1.0]), 2e-7
    plain = audit.compare(*args)
    assert len(settings) == 3
    assert plain["relative_error"] > 0.001
    result = audit.compare(*args, equilibrium=True)
    assert all(result["nominal"][k] == v for k, v in plain.items())
    assert result["reference"]["analytic"] == 4.0
    assert result["relative_error"] < 1e-8
    assert len(result["reference"]["trials"]) == 3
    assert (opt.tolerance, opt.iterations) == (1e-14, 30)
    changed = True
    with pytest.raises(ArithmeticError, match="contact set"):
        audit.compare(*args, equilibrium=True)
    assert (opt.tolerance, opt.iterations) == (1e-14, 30)


@pytest.mark.parametrize("index,slot", [(7725, 6), (7085, 11), (7338, 19), (80, 1)])
def test_paired_arena_rows_preserve_sensor_history_and_target(tools, index, slot):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from evaluate_g1_ball_transfer import encoder_error
    from evaluate_g1_drive_transfer import paired_conditions
    from g1_ball_trials import SHOTS, variation

    from embodiedforge.basketball import adaptive_residual as domain
    from embodiedforge.basketball.motion import Spot
    from embodiedforge.basketball.relaxed_lift import RubberDynamics
    from embodiedforge.basketball.scene import BALL_RADIUS

    (entry,) = paired_conditions([[index, slot]])
    trial = json.loads(json.dumps(entry))
    offsets, lag, targets, sigma, rng = domain._contact_reset(index, smooth=True)
    spot = Spot(**trial["spot"])
    assert spot.yaw == 0 and trial["delay"] == lag[slot]
    np.testing.assert_allclose(spot.target, targets[slot], atol=1e-15, rtol=0)
    np.testing.assert_array_equal(offsets[slot], trial["offset"])
    radius, *pads = variation(index)
    assert trial["radius"] == BALL_RADIUS + radius * 1e-3
    assert RubberDynamics(**trial["rubber"]) == RubberDynamics(*(1 + np.array(pads)))
    assert trial["noise_slot"] == slot and trial["noise_batch"] == SHOTS == 28
    expected = sigma * grip.encoder_noise((SHOTS,), rng)[slot] if sigma else None
    for _ in range(2):
        noise = encoder_error(trial["encoder_sigma"], trial["noise_seed"], slot, SHOTS)
        np.testing.assert_array_equal(noise, expected)
    assert trial == entry


def test_paired_replay_rejects_mixed_batches_and_duplicate_samples(tools):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from evaluate_g1_ball_transfer import encoder_error
    from evaluate_g1_drive_transfer import paired_conditions

    for rows in ([], [(77, 0), (77, 0)], [(-1, 2)], [(32, 28)], [(0, False)]):
        with pytest.raises(ValueError, match="paired"):
            paired_conditions(rows)
    with pytest.raises(ValueError, match="reset generator"):
        encoder_error(0.0002, {}, 1, 16)


def test_guide_recontact_peaks_at_second_tick(tools):
    pytest.importorskip("scipy")
    pytest.importorskip("PIL")
    from render_g1_guide import guide_peak

    normal = np.zeros((2, 300))
    normal[:, 12:244] = 8
    with pytest.raises(ValueError, match="uninterrupted"):
        guide_peak(normal)
    runs, left, tick = guide_peak(normal, allow_clean=True)
    assert len(runs[0]) == len(runs[1]) == 1
    assert (left, tick) == (244, 243)
    normal[0, 261:263] = (1.49, 141.15)
    runs, left, peak = guide_peak(normal)
    assert left == 244 and runs[0][1] == [261, 263] and peak == 262
    normal[1, 245:262] = 0.01
    with pytest.raises(ValueError, match="uninterrupted"):
        guide_peak(normal)
    normal[1, 244] = 1
    with pytest.raises(ValueError, match="separate"):
        guide_peak(normal)


def test_prepared_support_can_resume_a_mined_early_fit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    warm = Path("prior/early")
    rows = Path("more/selection.json")
    options = dict(support_selection=rows, support_warm_start=warm, support_updates=7)
    plan = dict(pipeline(Path("training"), Path("prior"), **options))
    assert plan["early-support"][-6:] == [
        "--selection",
        rows,
        "--warm-start",
        warm,
        "--updates",
        7,
    ]
    assert plan["prepared-support"][2] == plan["early-support"][4]
    assert plan["rise-observed"][5:7] == [
        "--prepared-lift",
        plan["prepared-support"][4],
    ]
    assert [k for k, command in plan.items() if rows in command or warm in command] == [
        "early-support"
    ]
    with pytest.raises(ValueError, match="support update"):
        list(pipeline(Path("training"), Path("prior"), support_updates=0))


def test_rise_tail_recalibrates_every_later_observation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    root = Path("refine")
    plan = dict(pipeline(root, Path("prior"), rise_tail=True, videos=True, workers=2))
    study = plan["prepared-support"][4].parent
    parent = plan["export"][-1].parent
    tail = study / "tail"
    assert plan["rise-tail"][1:5] == [parent, root / "cap_observed", study, tail]
    assert plan["rise-tail-progress"][3:5] == [tail, study / "tail_progress"]
    assert plan["rise-tail-training"][1:] == [
        parent,
        tail,
        study / "tail_progress",
        study / "tail_training",
    ]
    for factor in (1, 2, 4):
        args = plan[f"rise-tail-corners-{factor}"]
        assert args[3:7] == [tail, study / f"tail-corners-{factor}", "--factor", factor]
    assert plan["rise-observed"][5:7] == ["--prepared-lift", tail]
    assert plan["rise-supplement"][2] == tail
    assert plan["rise-aim"][5] == "--previous-prepared"
    assert list(plan).index("rise-tail-corners-4") < list(plan).index("rise-observed")


def test_rise_tail_exchange_and_drive_reserve_only_change_their_fit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    def plan(**modes):
        return dict(pipeline(Path("refine"), Path("prior"), videos=True, **modes))

    baseline = plan(rise_tail=True)
    exchange = plan(finger_exchange=True, support_reserve=True)
    assert list(exchange) == list(baseline)
    assert [k for k, v in exchange.items() if "--exchange" in v] == ["rise-tail"]
    assert [k for k, v in exchange.items() if "--drive-reserve" in v] == [
        "early-support"
    ]
    assert [k for k in baseline if baseline[k] != exchange[k]] == [
        "early-support",
        "rise-tail",
    ]
    assert "rise-tail" not in plan(support_reserve=True)
    gentle = plan(balance_tips=True, rise_tail=True)
    assert [k for k in baseline if baseline[k] != gentle[k]] == ["early-support"]
    assert gentle["early-support"] == baseline["early-support"] + ["--balance-tips"]
    restrained = plan(limit_tip_slip=True)
    assert "rise-tail" not in restrained
    assert restrained["early-support"][-2:] == ["--balance-tips", "--limit-tip-slip"]
    guarded = plan(guard_lift=True)
    assert guarded["early-support"][-1] == "--guard-lift"
    visible = plan(shell_clearance=True)
    assert visible["early-support"] == guarded["early-support"] + ["--shell-clearance"]
    retained = plan(retain_support=True)
    spread = plan(spread_tip_load=True)
    assert spread["early-support"] == retained["early-support"] + ["--spread-tip-load"]
    assert [k for k in spread if spread[k] != retained[k]] == ["early-support"]
    assert retained["early-support"] == restrained["early-support"] + [
        "--retain-support"
    ]
    progress = restrained["prepared-progress"]
    assert progress[-1] == "--sliding"
    assert restrained["prepared-slip"] == [
        "render_g1_pickup_slip.py",
        progress[1],
        progress[3],
        progress[4],
        progress[3] / "slide",
    ]
    assert "prepared-slip" not in gentle
    assert "--sliding" not in gentle["prepared-progress"]
    viewer = plan(finger_exchange=True, notices=Path("licenses"))
    assert "prepared-catch-inspect" not in baseline
    assert viewer["prepared-catch-inspect"][1:] == [
        *viewer["prepared-catch"][1:3],
        viewer["prepared-catch"][2] / "catch_inspect",
        "--notices",
        Path("licenses"),
    ]
    assert viewer["rise-tail-inspect"][1:4] == viewer["rise-tail-training"][1:4]
    assert viewer["rise-tail-inspect"][4:] == [
        viewer["rise-tail"][4].parent / "tail_inspect",
        "--notices",
        Path("licenses"),
    ]
    assert "rise-tail-inspect" not in plan(rise_tail=True, notices=Path("licenses"))
    rolling = plan(rolling_exchange=True, notices=Path("licenses"))
    assert rolling["rise-tail"] == viewer["rise-tail"] + ["--rolling"]
    assert [k for k in viewer if viewer[k] != rolling[k]] == ["rise-tail"]
    shared = plan(share_load=True, notices=Path("licenses"))
    assert shared["rise-tail"] == rolling["rise-tail"] + ["--share-load"]
    assert shared["rise-tail-window"] == [
        "render_g1_transfer_window.py",
        *shared["rise-tail-training"][1:3],
        shared["rise-tail"][4].parent / "window",
    ]
    assert "rise-tail-window" not in rolling
    steady = plan(steady_transfer=True, notices=Path("licenses"))
    assert steady["rise-tail"] == shared["rise-tail"] + ["--steady-transfer"]
    friction = plan(friction_margin=True, notices=Path("licenses"))
    assert friction["rise-tail"] == steady["rise-tail"] + ["--friction-margin"]
    assert [k for k in friction if friction[k] != steady[k]] == ["rise-tail"]
    speed = plan(match_surface_speed=True, notices=Path("licenses"))
    assert speed["rise-tail"] == friction["rise-tail"] + ["--match-surface-speed"]
    balance = plan(balance_transfer=True, notices=Path("licenses"))
    assert balance["rise-tail"] == speed["rise-tail"] + ["--balance-transfer"]
    assert [k for k in speed if speed[k] != friction[k]] == ["rise-tail"]
    refreshed = plan(refresh_release=True, notices=Path("licenses"))
    assert refreshed["rise-tail"] == steady["rise-tail"] + ["--refresh-release"]
    guided = plan(guide_release=True, notices=Path("licenses"))
    assert guided["rise-tail"] == refreshed["rise-tail"] + ["--guide-release"]
    assert [k for k in guided if guided[k] != refreshed[k]] == ["rise-tail"]
    guarded = plan(guard_release=True, notices=Path("licenses"))
    assert guarded["rise-tail"] == guided["rise-tail"] + ["--guard-release"]
    assert [k for k in guarded if guarded[k] != guided[k]] == ["rise-tail"]
    assert refreshed["rise-tail-prefix"] == [
        "audit_g1_release_prefix.py",
        *steady["rise-tail"][1:3],
        steady["rise-tail"][4],
        steady["rise-tail"][4].parent / "release_prefix",
        *steady["rise-tail-progress"][5:],
    ]
    assert [k for k in shared if shared[k] != steady[k]] == ["rise-tail"]
    assert [k for k in rolling if rolling[k] != shared[k]] == ["rise-tail"]
    wide = plan(tail_ridge=52e6, notices=Path("licenses"))
    assert wide["rise-tail"] == rolling["rise-tail"] + ["--tail-ridge", 52e6]
    assert [k for k in rolling if rolling[k] != wide[k]] == ["rise-tail"]
    for invalid in (0, -2, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="positive finite"):
            plan(tail_ridge=invalid)
    chosen = plan(
        tail_ridge=52e6,
        tail_center=True,
        tail_selection=Path("resets.json"),
        notices=Path("licenses"),
    )
    assert chosen["rise-tail"] == wide["rise-tail"] + [
        "--selection",
        Path("resets.json"),
        "--tail-center",
    ]
    assert [k for k in wide if wide[k] != chosen[k]] == ["rise-tail"]
    tuned = plan(tail_updates=9, tail_keep=32)
    assert tuned["rise-tail"] == baseline["rise-tail"] + ["--updates", 9, "--keep", 32]
    for invalid in (dict(tail_updates=True), dict(tail_keep=-1)):
        with pytest.raises(ValueError, match="positive late rise"):
            plan(**invalid)


def test_clean_three_tip_window_keeps_unloaded_overlaps_and_native_clock(tools):
    from render_g1_transfer_window import FIRST, STOP, movie_info, schedule
    from review_g1_shot import chapters

    n = STOP - FIRST
    clip = SimpleNamespace(
        poses=np.empty((3, n, 43)),
        tips=np.zeros((3, n, 2, 3)),
        gaps=np.full((3, n, 3), -0.02),
        regions=np.zeros((3, n, 6)),
        solo=np.ones((3, n), bool),
        durations=np.full(3, 2 * n),
        policy="policy",
        court="court",
    )
    clip.tips[:, :, 1, 1] = 8
    clip.regions[:, :, 0] = 8
    clip.tips[2, 194 - FIRST, 1, 0] = 0.58
    clip.regions[2, 194 - FIRST, 1] = 0.58
    clip.solo[2, 194 - FIRST] = False
    clip.durations[2] -= 2
    cuts = {(j, t): [SimpleNamespace(gap=-0.04)] * 3 for j, t in np.ndindex(3, n)}
    info = movie_info("fit", clip, cuts)
    rows = info["timeline"]
    assert [row["ms"] for row in rows[:n]] == list(range(330, 440, 2))
    assert [row["ms"] for row in rows[n:]] == [434] * 3
    assert [row["readings"][1]["update"] for row in rows[n:]] == [0, 1, 2]
    old, new = rows[194 - FIRST]["readings"]
    assert old["solo"] and not new["solo"]
    assert old["tips_n"] == [0, 8, 0] and new["tips_n"] == [0.58, 8, 0]
    assert old["mesh_mm"] == [-0.04] * 3 and old["collider_mm"] == [-0.02] * 3
    assert info["frames"] == rows[-1]["frame"] + rows[-1]["hold"]
    chapter = chapters(info, "rise_transfer/window")[1]
    assert chapter == [rows[194 - FIRST]["frame"] / 50, "看食指"]
    with pytest.raises(ValueError, match="initial pickup"):
        list(schedule(1))


@pytest.mark.parametrize("revision", [1, 2, 3])
def test_index_handoff_uses_measured_tip_velocity_and_senses_open_gaps(tools, revision):
    pytest.importorskip("casadi")
    from g1_contact_loss import NormalEquations
    from g1_pressure_loss import index_handoff_loss

    rng = np.random.default_rng(888299)
    shape = (56, 2, 3)
    speed = rng.normal(0, 0.145, size=(*shape, 3))
    # The index touches at t=8. The middle briefly unloads at t=9.
    # A fast approach at t=6 should affect the loss but not the measurement.
    speed[:11, 1, :2] = [0.09, 0.12, 0.0]
    speed[6, 1, 0] = [0.9, 0.12, 0.0]
    speed[10, 1, 1] = [0.12, 0.16, 0.0]
    speed[11:40, 1, 0] = [0, 0, 0.14]
    speed[11:40, 1, 1] = [0, 0, 0.1]
    normal = rng.uniform(2.4, 22.0, size=shape)
    normal[:8, 1, 0] = 0.0
    normal[9, 1, 1] = 0.1
    normal[16, 1, 0] = 0.9
    normal[40, 1, 0] = 0.0
    data = dict(
        tip_normal_n=normal,
        slip_m_s=speed,
        tips_m=rng.uniform(-0.00035, 0.0016, size=(56, 2, 5)),
        stick_normal_n=rng.uniform(3.0, 10.0, size=shape),
        stick_required_n=rng.uniform(2.0, 20.0, size=shape),
    )
    jac = {
        k: rng.normal(0, scale, size=(*v.shape, 3))
        for (k, v), scale in zip(data.items(), (2, 0.1, 0.0004, 2, 4), strict=True)
    }
    jac["tip_normal_n"][normal == 0] = 0
    for v in jac.values():
        v[..., 2] = 0
    # tips_m is in region order (middle first). slip_m_s is in pad
    # order (index first). This direction moves an unloaded index tip.
    data["tips_m"][6, 1, 1] = 0.0007
    jac["tips_m"][6, 1, 1, 2] = 0.0005
    jac["slip_m_s"][6, 1, 0, 0, 2] = 0.22

    def score(delta):
        measured = SimpleNamespace(**{k: x + jac[k] @ delta for k, x in data.items()})
        loss = NormalEquations(3)
        row = index_handoff_loss(
            loss, measured, SimpleNamespace(**jac), revision=revision
        )
        return loss, row

    result, metrics = score(np.zeros(3))
    assert metrics == pytest.approx(
        dict(
            **({"min_handoff_lead_ms": 2.0} if revision >= 3 else {}),
            min_handoff_pair_ms=4.0,
            max_handoff_speed_mm_s=200.0,
            min_push_pad_n=0.9,
            max_push_pad_path_mm=8.12,
        )
    )
    assert result.gradient[2] > 0
    for j, change in enumerate(1e-6 * np.eye(3)):
        derivative = (score(change)[0].loss - score(-change)[0].loss) / 2e-6
        assert derivative == pytest.approx(2 * result.gradient[j], rel=1e-6)


def test_index_handoff_changes_only_the_pressure_refinement(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_response import pipeline

    args = (Path("pressure"), Path("prior"))
    plan = dict(pipeline(*args, pad_traction=True))
    new = dict(pipeline(*args, index_handoff=True))
    call = new.pop("pad-traction")
    assert call.count("--index-handoff") == 1
    call.remove("--index-handoff")
    assert call == plan.pop("pad-traction")
    assert new == plan


def test_handoff_guard_preserves_feasible_load_and_aim(tools):
    pytest.importorskip("casadi")
    from fit_g1_pad_pressure import accepts_handoff

    ready = dict(
        peak_demand_fraction=0.996,
        min_push_pad_n=2.1,
        min_handoff_lead_ms=8.0,
        max_training_error_cm=0.6,
        contact_break_ticks=0,
        min_foot_n=17.0,
        min_late_guide_gap_mm=1.2,
    )
    for name, value in zip(ready, (1.0, 1.4, 4.0, 1.71, 1, 4.0, 0.32), strict=True):
        assert not accepts_handoff(ready, dict(ready, **{name: value})), name
    departed = dict(ready, min_handoff_lead_ms=0, min_push_pad_n=0.03)
    assert accepts_handoff(departed, dict(ready, min_handoff_lead_ms=2.0))
    assert accepts_handoff(ready, dict(ready, min_handoff_lead_ms=6.0))
