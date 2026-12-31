"""Release modifiers must not change the handoff or depend on a hidden trial label."""

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.11")
from embodiedforge.basketball.shot_styles import (
    ORDER,
    START,
    WINDOW,
    ReleaseTable,
    StyleController,
    mirror_joints,
    mirror_ready,
)


def test_mirror_is_involutive_and_preserves_flexible_net():
    q = np.arange(76, dtype=float)
    reflected = mirror_ready(q)
    np.testing.assert_array_equal(reflected[43:], q[43:])
    np.testing.assert_array_equal(mirror_ready(reflected), q)
    for i in (1, 4, 6, 37, 40, 42):
        assert reflected[i] == -q[i]
    x = np.arange(29)
    np.testing.assert_array_equal(mirror_joints(mirror_joints(x)), x)
    assert ORDER[15] == 22 and ORDER[0] == 6
    assert reflected[22] == q[29] and reflected[23] == -q[30]


def test_interpolated_release_uses_range_at_reset_only():
    waves = np.zeros((3, WINDOW, 29))
    waves[:, 6, 22] = [0.01, 0.03, 0.07]
    table = ReleaseTable([2, 2.6, 3.2], waves)
    waves[:] = 0
    for d, expected in [(2, 0.01), (2.3, 0.02), (2.6, 0.03), (2.9, 0.05), (3.2, 0.07)]:
        np.testing.assert_allclose(table.at([d, 0])[6, 22], expected)
        np.testing.assert_allclose(table.at(d * np.array([0.8, 0.6]))[6, 22], expected)
    for target in ([1.99, 0], [3.21, 0], [np.nan, 0], [-2, 0], [2]):
        with pytest.raises(ValueError):
            table.at(target)


@pytest.mark.parametrize(
    "i,j,value",
    [
        (0, 22, 0.01),
        (67, 24, 0.01),
        (1, 22, np.nan),
        (2, 22, 0.11),
        (8, 26, 0.01),
        (8, 12, 0.01),
    ],
)
def test_table_refuses_wrong_motor_clock_and_amplitude(i, j, value):
    w = np.zeros((2, WINDOW, 29))
    w[0, i, j] = value
    with pytest.raises(ValueError):
        ReleaseTable([2, 3.2], w)


def test_left_controller_maps_both_observation_and_delivered_command():
    class Base:
        finished = False

        def step(self, tick, ball, joints):
            np.testing.assert_array_equal(joints, mirror_joints(np.arange(29)))
            return np.zeros(29)

    pulse = np.zeros((WINDOW, 29))
    pulse[2, 23] = 0.02
    c = StyleController(Base(), pulse, True, (-np.ones(29), np.ones(29)))
    for k in (START - 1, START, START + 2, START + WINDOW):
        out = c.step(k, None, np.arange(29))
        assert np.count_nonzero(out) == int(k == START + 2)
        assert out[16] == (-0.02 if k == START + 2 else 0)


def test_discrete_arc_and_world_spin_derivative():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from fit_g1_shot_styles import Launch

    launch = Launch.__new__(Launch)
    launch.distance = 2.4
    launch.factor = 4
    state = np.zeros(84)
    state[36:40] = [-2, 0.02, 1.62, 1]
    state[78:] = [2.2, 0.01, 6.3, 3, -7, 1]
    val, j = launch.flight(state)
    assert val[3] == pytest.approx(7)
    from g1_substep_release import free_flight

    xy, _, apex, _ = free_flight(state, np.eye(84), 0.0005)
    np.testing.assert_allclose(val[:3], np.r_[xy, apex], atol=1e-12)
    for k in (36, 37, 38, 78, 79, 80, 81, 82, 83):
        delta = np.eye(84)[k] * 1e-6
        approx = (
            launch.flight(state + delta)[0] - launch.flight(state - delta)[0]
        ) / 2e-6
        np.testing.assert_allclose(j[:, k], approx, atol=1e-8)


def test_bank_shot_prepares_a_stance_not_an_impulse():
    from types import SimpleNamespace

    from embodiedforge.basketball.motion import Spot
    from embodiedforge.basketball.shot_styles import BankShot

    dummy = SimpleNamespace(
        form="adaptive", model=lambda: SimpleNamespace(jnt_range=np.zeros((30, 2)))
    )
    for d in [2.0, 2.17, 2.6]:
        for a in [12, 47, 60]:
            lhs, rhs = (BankShot(dummy, d, angle) for angle in (-a, a))
            assert lhs.left and not rhs.left
            assert lhs.heading == pytest.approx(-rhs.heading)
            assert lhs.board_y == pytest.approx(-rhs.board_y)
            assert 2 <= lhs.aim_range <= 3.2
            setup = lhs.align(dict(name="bank", distance=d, angle=-a))
            spot = Spot(**setup)
            ray = np.array([np.cos(spot.yaw), np.sin(spot.yaw)])
            np.testing.assert_allclose(
                spot.origin + ray * (lhs.aim_range - 0.30),
                [0.261, lhs.board_y],
                atol=1e-12,
            )
    for d, a in [(1.9, 0), (2.61, 0), (2.5, -61), (2.3, np.nan)]:
        with pytest.raises(ValueError):
            BankShot(dummy, d, a)


@pytest.mark.parametrize(
    "made,board,rim,expected",
    [
        (True, 7, 9, True),
        (True, 7, None, True),
        (True, 7, 7, False),
        (True, 8, 7, False),
        (False, 7, 9, False),
        (True, None, None, False),
    ],
)
def test_bank_requires_board_first_and_full_ball_passage(made, board, rim, expected):
    from audit_g1_bank import board_first

    assert (
        board_first(dict(made=made, first_board_tick=board, first_rim_tick=rim))
        == expected
    )


def test_aim_changes_only_after_readout_and_never_reads_later_encoders():
    from embodiedforge.basketball import grip_history as g
    from embodiedforge.basketball.shot_styles import AimCorrection

    class Echo:
        def step(self, tick, ball, joints):
            return np.zeros(29)

    payload = {k: np.zeros(shape) for k, shape in AimCorrection.SHAPES.items()}
    payload["transform"][2, 0] = 1
    for k in ("w0", "w1", "w2"):
        payload[k][0, 0] = 1
    axes = np.zeros((2, WINDOW, 29, 2))
    axes[:, 2, 22, 0] = 1
    payload["axes"] = axes
    table = ReleaseTable([2, 3.2], np.zeros(axes.shape[:-1]), payload)
    controller = StyleController(
        Echo(), table.at([2, 0]), False, (-np.ones(29), np.ones(29)), table, [2, 0]
    )
    for tick in range(START + 3):
        values = np.ones(29) if tick <= g.READOUT else -np.ones(29)
        u = controller.step(tick, None, values)
        if tick < START + 2:
            assert not u.any()
    assert 0 < u[22] <= 0.016
    reference = table.at([2, 0], np.ones(g.WIDTH))
    np.testing.assert_allclose(u, reference[2])
    axes[:, 1, 0, 0] = 1
    with pytest.raises(ValueError):
        ReleaseTable([2, 3.2], np.zeros(axes.shape[:-1]), payload)


def test_release_payload_is_bound_to_the_deployment(tmp_path):
    from embodiedforge.runtime.hashing import file_sha256

    manifest = tmp_path / "manifest.json"
    manifest.write_text("original")
    path = tmp_path / "spin.npz"
    fields = dict(
        style="spin",
        parent=file_sha256(manifest),
        distances=[2.0, 3.2],
        waves=np.zeros((2, WINDOW, 29)),
    )
    np.savez(path, **fields)
    assert ReleaseTable.load(path, tmp_path).aim is None
    np.savez(path, **fields, axes=np.zeros((2, WINDOW, 29, 2)))
    with pytest.raises(ValueError, match="Incomplete"):
        ReleaseTable.load(path, tmp_path)
    manifest.write_text("other")
    with pytest.raises(ValueError, match="different deployment"):
        ReleaseTable.load(path, tmp_path)


def test_paired_boundary_schedule_is_reproducible():
    from audit_g1_shot_styles import trials

    rows = list(trials(16, 781332, [2, 4], [0], True))
    assert rows == list(trials(16, 781332, [2, 4], [0], True))
    assert {t["mass"] for _, _, t in rows} == {0.580, 0.630}
    for idx, clock, t in rows:
        assert clock == (2, 4)[idx % 2]
        assert t["spot"]["distance"] in (2.0, 2.6, 3.2)
        assert t["delay"] in (0, 4, 7, 10)
    with pytest.raises(ValueError):
        list(trials(0, 0, [2, 4], [0], True))


def test_bank_replay_must_match_original_trial_and_result():
    from summarize_g1_shot_styles import bank_summary

    row = dict(slot=13, trial={"delay": 4}, shot={"bank_made": False})
    with pytest.raises(ValueError, match="Missing"):
        bank_summary([row])
    changed = dict(row, shot={"bank_made": True, "bank_made_2400ms": True})
    with pytest.raises(ValueError, match="changed"):
        bank_summary([row], [changed])


def test_demand_gate_falls_back_to_exact_baseline_and_binds_to_grid(tmp_path):
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.shot_styles import DemandGate
    from embodiedforge.runtime.hashing import file_sha256

    params = {key: np.zeros(shape) for key, shape in DemandGate.SHAPES.items()}
    manifest = tmp_path / "manifest.json"
    manifest.write_text("deploy")
    grid = tmp_path / "style.npz"
    guard = tmp_path / "guard.npz"
    waves = np.zeros((2, WINDOW, 29))
    waves[:, 1, 24] = 0.013
    np.savez(
        grid,
        distances=[2.0, 3.2],
        waves=waves,
        axes=np.zeros((*waves.shape, 2)),
        style="spin",
        parent=file_sha256(manifest),
        **params,
    )
    for threshold in (-1.0, 1.0):
        np.savez(guard, threshold=threshold, grid=file_sha256(grid), **params)
        table = ReleaseTable.load(grid, tmp_path, guard=guard)
        command = table.at([2.4, 0], np.zeros(grip.WIDTH))
        assert command[1, 24] == pytest.approx(0 if threshold < 0 else 0.013)
    with pytest.raises(ValueError, match="another release"):
        DemandGate.load(guard, manifest)


def test_matched_guard_scores_require_identical_shots():
    from audit_g1_style_guard import paired

    base = [
        dict(slot=i, substeps=4, trial=dict(delay=i), shot="base") for i in range(2)
    ]
    styled = [dict(r, shot="spin") for r in base]
    assert list(paired(base, styled, [False, True])) == [styled[0], base[1]]
    styled[0]["trial"] = dict(delay=1)
    with pytest.raises(ValueError, match="paired"):
        list(paired(base, styled, [True, True]))


def test_bank_passes_queued_inference_to_the_mirrored_controller():
    from types import SimpleNamespace

    from embodiedforge.basketball.motion import Spot
    from embodiedforge.basketball.shot_styles import BankShot

    worker = object()
    calls = []

    def start(target, *, inference_executor):
        calls.append((target, inference_executor))
        return object()

    actor = SimpleNamespace(
        form="adaptive",
        controller=start,
        model=lambda: SimpleNamespace(jnt_range=np.zeros((30, 2))),
    )
    shot = BankShot(actor, 2.2, -16)
    spot = Spot(**shot.align(dict(name="test", distance=2.2, angle=-16)))
    ctrl = shot.controller(spot.target, inference_executor=worker)
    assert ctrl.left and calls[0][1] is worker
    np.testing.assert_allclose(calls[0][0], [shot.aim_range, 0.0], atol=1e-12)


def test_style_archive_only_adds_runtime_files(tmp_path, monkeypatch):
    import hashlib
    from zipfile import ZipFile

    import package_g1_styles as pack

    base = tmp_path / "g1-shot-20261230/shot/offline" / f"{pack.BASE}.zip"
    evidence = tmp_path / "g1-styles-20261230/evidence.zip"
    for path in (base, evidence):
        path.parent.mkdir(parents=True)
    with ZipFile(base, "w") as z:
        for path in (
            "README.md",
            "SHA256SUMS",
            "deploy/court.xml",
            "notices/LICENSE",
            "g1_paced.py",
        ):
            z.writestr(f"{pack.BASE}/{path}", b"original")
    with ZipFile(evidence, "w") as z:
        z.writestr("evidence/training/log", b"data")
        for style in ("spin", "direct", "high"):
            for suffix in ("", "-guard"):
                z.writestr(f"evidence/models/{style}{suffix}.npz", b"grid")
    monkeypatch.setattr(pack, "ASSETS", tmp_path)
    monkeypatch.setattr(pack, "D21_SHA", pack.sha(base))
    with pytest.raises(ValueError, match="recorded"):
        pack.build(tmp_path)
    monkeypatch.setattr(pack, "EVIDENCE_SHA", pack.sha(evidence))
    pack.build(tmp_path)
    with ZipFile(tmp_path / f"{pack.NAME}.zip") as z:
        assert z.read(f"{pack.NAME}/notices/LICENSE") == b"original"
        assert z.read(f"{pack.NAME}/models/spin-guard.npz") == b"grid"
        assert z.read(f"{pack.NAME}/g1_paced.py") != b"original"
        assert not any("training/" in name for name in z.namelist())
        assert f"{pack.NAME}/models/wrist.npz" not in z.namelist()
        assert (
            len(z.read(f"{pack.NAME}/SHA256SUMS").splitlines()) == len(z.namelist()) - 1
        )
    with pytest.raises(FileExistsError):
        pack.build(tmp_path)

    optional = tmp_path / "optional"
    optional.mkdir()
    for name in ("queue", "wrist"):
        with ZipFile(evidence.with_name(name + ".zip"), "w") as z:
            z.writestr(f"{name}/{name}.npz", name.encode())
            z.writestr(f"{name}/train.npz", b"training")
    with pytest.raises(ValueError, match="Unexpected queue model"):
        pack.build(optional, wrist=True)
    for name in ("queue", "wrist"):
        monkeypatch.setitem(
            pack.WRIST_MODELS, name, hashlib.sha256(name.encode()).hexdigest()
        )
    pack.build(optional, wrist=True)
    with ZipFile(optional / f"{pack.NAME}.zip") as z:
        assert z.read(f"{pack.NAME}/models/wrist.npz") == b"wrist"
        assert z.read(f"{pack.NAME}/models/queue.npz") == b"queue"
        assert f"{pack.NAME}/g1_wrist_feedback.py" in z.namelist()
        assert not any(name.endswith("train.npz") for name in z.namelist())


def test_stance_replay_varies_only_encoder_noise():
    from audit_g1_stance import disturbances

    rows = list(disturbances())
    assert len(rows) == len({r["noise_seed"] for r in rows}) == 24
    assert rows[0]["spot"]["name"] == "transfer-0260"
    assert rows[0]["noise_seed"] == 455375759
    for row in rows:
        assert dict(row, noise_seed=rows[0]["noise_seed"]) == rows[0]


def test_stance_variant_scales_arm_and_aim_together(tmp_path):
    from audit_g1_stance import export_variant

    from embodiedforge.basketball.shot_styles import AimCorrection
    from embodiedforge.runtime.hashing import file_sha256

    manifest = tmp_path / "manifest.json"
    manifest.write_text("original")
    source = tmp_path / "direct.npz"
    dest = tmp_path / "direct65.npz"
    waves = np.zeros((2, WINDOW, 29))
    waves[:, 1, 22] = 0.04
    axes = np.zeros((*waves.shape, 2))
    axes[:, 1, 22, 0] = 0.4
    fields = dict(
        distances=[2.0, 3.2],
        parent=file_sha256(manifest),
        waves=waves,
        axes=axes,
        **{key: np.zeros(shape) for key, shape in AimCorrection.SHAPES.items()},
    )
    np.savez(source, style="spin", **fields)
    with pytest.raises(ValueError, match="low arc"):
        export_variant(source, tmp_path, dest, 65)
    np.savez(source, style="direct", **fields)
    with pytest.raises(ValueError, match="percent"):
        export_variant(source, tmp_path, dest, 101)
    export_variant(source, tmp_path, dest, 65)
    variant = ReleaseTable.load(dest, tmp_path)
    np.testing.assert_array_equal(variant.waves, waves * 0.65)
    np.testing.assert_array_equal(variant.axes, axes * 0.65)
    with pytest.raises(FileExistsError):
        export_variant(source, tmp_path, dest, 75)
