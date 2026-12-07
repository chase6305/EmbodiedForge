import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from embodiedforge.workflows.uni_supermimic_pack import pack_library


def clip(path, *, fps=50):
    names = [f"joint_{i}" for i in range(29)]
    positions = np.arange(58, dtype=np.float32).reshape(2, 29)
    np.savez(
        path,
        fps=fps,
        joint_names=names[::-1],
        body_names=["foot", "pelvis"],
        joint_pos=positions[:, ::-1],
        joint_vel=positions[:, ::-1] + 10,
        body_pos_w=np.arange(12).reshape(2, 2, 3),
        body_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (2, 2, 1)),
        body_lin_vel_w=np.ones((2, 2, 3)),
        body_ang_vel_w=np.zeros((2, 2, 3)),
    )
    return names, positions


def test_named_npz_layout_and_compact_boundaries(tmp_path):
    torch = pytest.importorskip("torch")
    names, positions = clip(tmp_path / "b.npz")
    clip(tmp_path / "a.npz")
    result = pack_library(tmp_path, tmp_path, names)
    data = torch.load(tmp_path / result["library"], weights_only=True, mmap=True)
    assert (
        data["names"] == ["a", "b"]
        and data["starts"] == [0, 2]
        and data["lengths"] == [2, 2]
    )
    assert data["ref"].dtype == torch.float16
    rows = data["ref"].numpy()
    np.testing.assert_array_equal(rows[0, :7], [3, 4, 5, 1, 0, 0, 0])
    np.testing.assert_array_equal(rows[:2, 7:36], positions)
    np.testing.assert_array_equal(rows[2:, 42:], positions + 10)
    np.testing.assert_array_equal(rows[:, 36:39], np.ones((4, 3)))
    np.testing.assert_array_equal(rows[:, 39:42], np.zeros((4, 3)))


@pytest.mark.parametrize("issue", ["rate", "joints", "shape", "overflow", "frames"])
def test_bad_clip_does_not_publish_partial_library(tmp_path, issue):
    pytest.importorskip("torch")
    names, _ = clip(tmp_path / "a.npz")
    with np.load(tmp_path / "a.npz") as source:
        fields = dict(source)
    changes = {
        "rate": {"fps": 30},
        "joints": {"joint_names": [names[0]] * 29},
        "shape": {"body_pos_w": np.zeros((2, 1, 3))},
        "frames": {"joint_vel": np.zeros((1, 29))},
        "overflow": {"joint_vel": np.full((2, 29), 1e8)},
    }
    np.savez(tmp_path / "b.npz", **(fields | changes[issue]))
    with pytest.raises(ValueError, match="b.npz"):
        pack_library(tmp_path, tmp_path, names)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.npz", "b.npz"]


def test_recovery_pack_merges_nearby_events_and_preserves_exact_reference(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "dance.npz"
    joints, _ = clip(path)
    with np.load(path) as source:
        data = dict(source)
    for key in (
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
    ):
        data[key] = np.repeat(data[key][:1], 500, axis=0).astype(np.float32)
    data["joint_pos"][:, 0] = np.arange(500)
    pelvis = data["body_pos_w"][:, 1, 2]
    pelvis[:] = 0.9
    pelvis[20:35] = 0.25
    pelvis[250:257] = 0.1  # Seven frames are too short to form an event.
    pelvis[470:] = 0.25
    data["body_quat_w"][90:110, 1] = [0, -1, 0, 0]
    np.savez(path, **data)
    result = pack_library(tmp_path, tmp_path, joints, recovery_windows=True)
    assert [(x["start"], x["end"]) for x in result["recovery_windows"]] == [
        (0, 210),
        (420, 500),
    ]
    assert result["source_clips"] == 1 and result["clips"] == 3
    payload = torch.load(tmp_path / result["library"], weights_only=True)
    assert payload["names"] == [
        "dance",
        "dance__recovery_0_210",
        "dance__recovery_420_500",
    ]
    assert torch.equal(payload["ref"][500:710], payload["ref"][:210])
    assert torch.equal(payload["ref"][710:], payload["ref"][420:500])


def test_offline_cli_isolation_and_missing_sdk_record(tmp_path):
    workspace = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(workspace / "src"))
    for cli in (
        [sys.executable, "-m", "embodiedforge", "uni-supermimic"],
        [sys.executable, str(workspace / "supermimic"), "uni"],
    ):
        result = subprocess.run(
            [*cli, "--help"], env=env, cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0 and "pack" in result.stdout
    output = tmp_path / "failed"
    result = subprocess.run(
        [*cli, "train", "--output", str(output), "--root", str(tmp_path / "missing")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
    )
    assert result.returncode != 0
    assert json.loads((output / "run.json").read_text())["status"] == "failed"


def test_upstream_generated_mjcf_and_resume_identity(tmp_path):
    import hashlib

    from embodiedforge.workflows.supermimic_source import source_identity
    from embodiedforge.workflows.uni_supermimic_worker import checkpoint_config

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    (tmp_path / "task.py").write_text("v1")
    model = tmp_path / "robot.xml"
    model.write_text("tracked model")
    git("add", ".")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-qm",
        "source",
    )
    head = git("rev-parse", "HEAD")
    model.write_text("SDK-generated model")
    result = source_identity(tmp_path, head, ["task.py"], generated_files=["robot.xml"])
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    assert result["generated_files"] == {"robot.xml": digest}
    assert set(result["files"]) == {"task.py"}
    with pytest.raises(ValueError, match="Tracked source"):
        source_identity(tmp_path, head)
    (tmp_path / "task.py").write_text("v2")
    with pytest.raises(ValueError, match="Tracked source"):
        source_identity(tmp_path, head, generated_files=["robot.xml"])
    checkpoint = tmp_path / "last.pt"
    snapshot = {"run": {"robot_xml_sha256": digest}}
    (tmp_path / "run_config.json").write_text(json.dumps(snapshot))
    assert checkpoint_config(checkpoint, digest) == snapshot
    with pytest.raises(ValueError, match="MJCF"):
        checkpoint_config(checkpoint, "different")


@pytest.mark.parametrize("rows,clips", [(1, 1), (1, 7), (2, 7), (6, 11), (7, 7)])
def test_curriculum_covers_tied_and_easy_clips_without_duplicate_exam_rows(rows, clips):
    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_curriculum import select_exam_clips

    risk = torch.zeros(clips)
    risk[-1] = 0.9
    initial = risk.clone()
    seen = set()
    for refresh in range(2 * clips):
        selected = select_exam_clips(risk, rows, refresh).tolist()
        assert len(set(selected)) == rows
        assert all(0 <= i < clips for i in selected)
        if rows != 1 or refresh % 2:
            assert clips - 1 in selected
        seen.update(selected)
    assert seen == set(range(clips))
    assert torch.equal(initial, risk)


def test_paired_comparison_preserves_opposing_clip_outcomes(tmp_path):
    from embodiedforge.uni_supermimic import main
    from embodiedforge.workflows.uni_supermimic_comparison import (
        evaluation_protocol,
        paired_comparison,
    )

    library = tmp_path / "motions.pt"
    library.write_bytes(b"first")
    snapshot = {
        "config": {"env": {"commands": {"motion": {"motion_files": [str(library)]}}}},
        "contract_snapshot": {"env.actions": {"scale": 1}, "algo.policy_type": "mlp"},
    }
    protocol = evaluation_protocol(snapshot, [library], "mujoco", "robot")
    snapshot["contract_snapshot"]["algo.policy_type"] = "joint"
    assert evaluation_protocol(snapshot, [library], "mujoco", "robot") == protocol

    def publish(label, failed_clip):
        root = tmp_path / label
        root.mkdir()
        manifest = {
            "status": "complete",
            "source": {"revision": "sdk"},
            "run_contract": {"workflow": "uni-supermimic", "operation": "eval"},
        }
        result = {
            "iteration": 4000,
            "evaluation_protocol": protocol,
            "actor_state_sha256": "f" * 64,
            "per_clip": {
                n: {
                    "failed": n == failed_clip,
                    "steps": 2 if n == failed_clip else {"walk": 10, "jump": 6}[n],
                    "norm_return": 0.25 if n == failed_clip else 0.75,
                }
                for n in ("walk", "jump")
            },
            "n_failed": 1,
            "norm_return_framew": 0.6,
        }
        (root / "run.json").write_text(json.dumps(manifest))
        if label == "candidate":
            result["reference_steps"] = {"walk": 10, "jump": 6}
        (root / "result.json").write_text(json.dumps(result))
        return root

    baseline, candidate = publish("baseline", "jump"), publish("candidate", "walk")
    output = tmp_path / "delta"
    main(
        [
            "compare",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--output",
            str(output),
        ]
    )
    comparison = json.loads((output / "result.json").read_text())
    assert comparison["recovered"] == ["jump"] and comparison["regressed"] == ["walk"]
    assert comparison["mean_return_delta"] == 0
    assert comparison["same_actor_state"] is True
    assert comparison["per_clip"] == {"jump": 0.5, "walk": -0.5}
    assert comparison["per_clip_step_delta"] == {"jump": 4, "walk": -8}
    assert comparison["tracking_delta"]["tracked_steps"] == -4
    assert comparison["tracking_delta"]["frame_fraction"] == -0.25

    library.write_bytes(b"second")
    new_id = evaluation_protocol(snapshot, [library], "mujoco", "robot")
    assert new_id["motions_sha256"] != protocol["motions_sha256"]
    new_id.update(eval_seed=0, num_envs=2)
    result_path = candidate / "result.json"
    result_path.write_text(
        json.dumps(
            json.loads(result_path.read_text()) | {"evaluation_protocol": new_id}
        )
    )
    with pytest.raises(ValueError, match="eval_seed, motions_sha256, num_envs"):
        paired_comparison(baseline, candidate)


def test_rewind_tracks_only_completed_exams_and_clears_success():
    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_curriculum import (
        rewind_window_end,
        update_exam_failures,
    )

    table = torch.tensor([-1, 210, 500, -1])
    update_exam_failures(
        table,
        torch.tensor([0, 0, 1, 2, 3]),
        torch.tensor([80, 50, 299, 530, 601]),
        torch.tensor([True, True, True, False, True]),
        torch.tensor([True, True, False, True, True]),
        800,
    )
    assert table.tolist() == [50, -1, 500, 601]
    starts, ends = torch.tensor([0, 100, 300, 600]), torch.tensor([99, 299, 599, 799])
    upper = rewind_window_end(table, starts, ends)
    assert upper.tolist() == [39, 101, 489, 601]
    assert torch.maximum(starts, upper - 89).tolist() == [0, 100, 400, 600]


def test_eval_library_uses_separate_snapshot(tmp_path):
    from embodiedforge.workflows.uni_supermimic_policy import evaluation_directory

    key = "env.commands.motion.motion_files"
    source = tmp_path / "run_config.json"
    snapshot = {
        "config": {"env": {"commands": {"motion": {"motion_files": ["train.pt"]}}}},
        "contract_snapshot": {key: ["train.pt"], "env.ctrl_dt": 0.02},
    }
    source.write_text(json.dumps(snapshot))
    checkpoint = tmp_path / "ckpt.pt"
    output = tmp_path / "validation"
    output.mkdir()
    library = tmp_path / "heldout.pt"
    library.touch()
    assert evaluation_directory(checkpoint, snapshot, None, output) == tmp_path
    assert evaluation_directory(checkpoint, snapshot, library, output) == output
    effective = json.loads((output / "run_config.json").read_text())
    assert effective["contract_snapshot"] == {key: [str(library)], "env.ctrl_dt": 0.02}
    assert effective["config"]["env"]["commands"]["motion"]["motion_files"] == [
        str(library)
    ]
    assert json.loads(source.read_text())["contract_snapshot"][key] == ["train.pt"]


@pytest.mark.parametrize("legacy_storage", [False, True])
def test_export_keeps_exact_deployed_weights_and_contract(
    tmp_path, monkeypatch, legacy_storage
):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_policy import (
        actor_state_sha256,
        export_policy,
        load_checkpoint,
    )

    monkeypatch.setitem(
        sys.modules,
        "unisupermimic",
        SimpleNamespace(ALGORITHM="supermimic", CHECKPOINT_FORMAT=2),
    )
    state = {
        "algorithm": "supermimic",
        "format": 2,
        "iteration": 10,
        "task": {"action_dim": 29},
        "config": {"z_dim": 32},
        "models": {
            "policy": {"w": torch.tensor([1.25])},
            "policy_live": {"w": torch.tensor([-5.0])},
            "critic": {"w": torch.ones(1024)},
        },
        "optimizers": {"step": 42},
    }
    initial = tmp_path / "last.pt"
    torch.save(state, initial, _use_new_zipfile_serialization=not legacy_storage)
    output = tmp_path / "export"
    output.mkdir()
    result = export_policy(initial, {"run": {"seed": 1}}, output)
    exported = load_checkpoint(output / result["policy"])
    assert set(exported) == {
        "algorithm",
        "format",
        "iteration",
        "task",
        "config",
        "models",
    }
    assert set(exported["models"]) == {"policy"}
    assert result["actor_state_sha256"] == actor_state_sha256(
        exported["models"]["policy"]
    )
    assert torch.equal(
        exported["models"]["policy"]["w"], state["models"]["policy"]["w"]
    )
    assert (
        exported["task"] == state["task"]
        and result["policy_bytes"] < result["source_bytes"]
    )
    assert json.loads((output / "run_config.json").read_text())["run"]["seed"] == 1


def test_mirror_packs_polar_axial_and_joint_channels_and_recovery(tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_pack import mirror_rows

    path = tmp_path / "walk.npz"
    names, _ = clip(path)
    joints = [
        "right_hip_roll_joint",
        "waist_yaw_joint",
        "left_elbow_joint",
        "left_hip_roll_joint",
        "right_elbow_joint",
        *names[5:],
    ]
    with np.load(path) as source:
        data = dict(source)
    data["joint_names"] = joints[::-1]
    for key in (
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "joint_pos",
        "joint_vel",
    ):
        data[key] = np.repeat(data[key][:1], 20, axis=0).astype(np.float32)
    data["body_pos_w"][:, 1] = [3, 5, 0.3]
    data["body_quat_w"][:, 1] = [0.5, -0.5, 0.5, 0.5]
    data["body_lin_vel_w"][:, 1] = [7, 8, -9]
    data["body_ang_vel_w"][:, 1] = [10, -11, 12]
    np.savez(path, **data)
    result = pack_library(
        tmp_path, tmp_path, joints, mirror=True, recovery_windows=True
    )
    pack = torch.load(tmp_path / result["library"], weights_only=True)
    assert result["mirrored_clips"] == 1
    assert pack["names"] == [
        "walk",
        "walk__recovery_0_20",
        "walk__mirror",
        "walk__mirror__recovery_0_20",
    ]
    src, copy = pack["ref"][:20].numpy(), pack["ref"][40:60].numpy()
    np.testing.assert_allclose(
        copy[0, :7], [3, -5, 0.3, 0.5, 0.5, 0.5, -0.5], atol=0.0001
    )
    np.testing.assert_array_equal(copy[0, 36:42], [7, -8, -9, -10, -11, -12])
    for start in (7, 42):
        np.testing.assert_array_equal(
            copy[0, start : start + 5],
            src[0, start + np.array([3, 1, 4, 0, 2])] * [-1, -1, 1, -1, 1],
        )
    np.testing.assert_array_equal(mirror_rows(copy, joints), src)
    assert torch.equal(torch.from_numpy(copy), pack["ref"][60:])
    (tmp_path / result["library"]).unlink()
    (tmp_path / "walk__mirror.npz").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="collides"):
        pack_library(tmp_path, tmp_path, joints, mirror=True)
    assert not (tmp_path / result["library"]).exists()


def test_export_averages_deployed_parameters_and_keeps_latest_moments(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_policy import (
        export_policy,
        load_checkpoint,
    )

    monkeypatch.setitem(
        sys.modules,
        "unisupermimic",
        SimpleNamespace(ALGORITHM="supermimic", CHECKPOINT_FORMAT=2),
    )

    def save(step, value, *, config=32):
        actor = {
            key: torch.tensor([float(x)])
            for key, x in (
                ("dec.0.weight", value),
                ("dec.0.bias", -value),
                ("obs_norm.mean", step),
                ("goal_norm.count", 100 * step),
            )
        }
        path = tmp_path / f"ckpt_{step:06d}.pt"
        torch.save(
            dict(
                algorithm="supermimic",
                format=2,
                iteration=step,
                task={"obs_dim": 3},
                config={"z_dim": config},
                models={
                    "policy": actor,
                    "policy_live": {"dec.0.weight": torch.tensor([-999.0])},
                },
            ),
            path,
        )
        return path

    save(1, 900)
    save(2, 4)
    save(3, 8)
    final = save(4, 0)
    out = tmp_path / "averaged"
    out.mkdir()
    result = export_policy(final, {}, out, average_from=2)
    actor = load_checkpoint(out / result["policy"])["models"]["policy"]
    assert actor["dec.0.weight"].item() == 4 and actor["dec.0.bias"].item() == -4
    assert actor["obs_norm.mean"].item() == 4 and actor["goal_norm.count"].item() == 400
    assert [row["iteration"] for row in result["averaged_checkpoints"]] == [2, 3, 4]
    assert all(len(row["sha256"]) == 64 for row in result["averaged_checkpoints"])
    assert load_checkpoint(final)["models"]["policy"]["dec.0.weight"].item() == 0
    bad = tmp_path / "bad"
    bad.mkdir()
    save(3, 8, config=16)
    with pytest.raises(ValueError, match="Incompatible"):
        export_policy(final, {}, bad, average_from=3)
    with pytest.raises(ValueError, match="precede"):
        export_policy(final, {}, bad, average_from=4)
    assert list(bad.iterdir()) == []


def test_pack_filters_sources_before_augmentation(tmp_path):
    torch = pytest.importorskip("torch")
    names = []
    for name in (
        "dance_subject1",
        "walk_subject1",
        "dance_subject2",
        "walk_subject2",
        "run_subject3",
    ):
        names, _ = clip(tmp_path / (name + ".npz"))
    result = pack_library(
        tmp_path,
        tmp_path,
        names,
        include=["dance*.npz", "walk*.npz"],
        exclude=["*_subject2.npz"],
        mirror=True,
    )
    assert result["selected_sources"] == ["dance_subject1.npz", "walk_subject1.npz"]
    payload = torch.load(tmp_path / result["library"], weights_only=True)
    assert payload["names"] == [
        "dance_subject1",
        "dance_subject1__mirror",
        "walk_subject1",
        "walk_subject1__mirror",
    ]
    with pytest.raises(ValueError, match="No NPZ clips"):
        pack_library(tmp_path, tmp_path, names, exclude=["*.npz"])


def test_actor_fingerprint_includes_layout_and_buffers_but_ignores_archive_order():
    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_policy import actor_state_sha256

    weight = torch.arange(6, dtype=torch.float32).reshape(3, 2).T
    actor = {"dec.weight": weight, "obs_norm.count": torch.tensor(34.0)}
    digest = actor_state_sha256(actor)
    reordered = {
        "obs_norm.count": torch.tensor(34.0),
        "dec.weight": weight.contiguous(),
    }
    assert actor_state_sha256(reordered) == digest
    assert actor_state_sha256(actor | {"obs_norm.count": torch.tensor(35.0)}) != digest
    assert actor_state_sha256(actor | {"dec.weight": weight.flatten()}) != digest
    assert (
        actor_state_sha256(actor | {"dec.weight": weight.view(torch.int32)}) != digest
    )


@pytest.mark.parametrize("history", [None, 2])
def test_failure_recorder_uses_pre_reset_state_and_ignores_idle_rows(history):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_diagnostics import FailureRecorder

    def decode(state):
        pos = torch.zeros(len(state), 3)
        rot = torch.zeros(len(state), 3, 3)
        pos[:, 2], rot[:, 2, 2] = state[:, 0], state[:, 1]
        return pos, rot

    class Env:
        device, num_envs = "cpu", 2

        def reset_to_frames(self, frames, env_ids=None):
            return frames, env_ids

        def step(self, action):
            return SimpleNamespace(info={"transition": action})

    env = Env()
    motion = SimpleNamespace(
        names=["a", "b", "c"],
        clip_id=torch.arange(3).repeat_interleave(4),
        clip_len=torch.tensor([4, 4, 4]),
        clip_start=torch.tensor([0, 4, 8]),
        ref_state=lambda f: decode(torch.stack((f.float(), torch.ones_like(f)), 1)),
    )
    env.supermimic_mdp = SimpleNamespace(
        motion=motion,
        codec=SimpleNamespace(unflatten=decode),
        cfg=SimpleNamespace(term_height=0.25, term_tilt=0.8),
    )
    recorder = FailureRecorder(env, "transition", history=history)
    recorder.reset_to_frames(torch.tensor([0, 4]))
    first = {
        "f": torch.tensor([1, 5]),
        "s1": torch.tensor([[1.5, 1.0], [6.0, 1.0]]),
        "done": torch.tensor([True, True]),
        "term": torch.tensor([True, False]),
    }
    assert recorder.step(first).info["transition"] is first
    assert recorder.failures["a"]["frame"] == 2
    assert (
        recorder.failures["a"]["height_exceeded"]
        and not recorder.failures["a"]["tilt_exceeded"]
    )
    recorder.reset_to_frames(torch.tensor([8]), env_ids=torch.tensor([1]))
    second = {
        "f": torch.tensor([5, 9]),
        "s1": torch.tensor([[0.0, -1.0], [10.0, -0.5]]),
        "done": torch.tensor([True, True]),
        "term": torch.tensor([True, True]),
    }
    recorder.step(second)
    details = recorder.result()
    assert details["height_threshold_m"] == 0.25 and details["up_z_threshold"] == 0.8
    assert set(details["per_clip"]) == {"a", "c"}
    last = details["per_clip"]["c"].copy()
    if history:
        samples = last.pop("history")
        assert all(values == [last[key]] for key, values in samples.items())
        assert set(samples) == {
            "frame",
            "reference_height_m",
            "simulated_height_m",
            "reference_up_z",
            "simulated_up_z",
        }
    assert last == {
        "frame": 2,
        "reference_height_m": 10.0,
        "simulated_height_m": 10.0,
        "reference_up_z": 1.0,
        "simulated_up_z": -0.5,
        "height_exceeded": False,
        "tilt_exceeded": True,
    }


def test_failure_practice_bounds_follow_names_and_stay_inside_source_clips():
    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_practice import practice_bounds

    names = ["dance", "short", "walk"]
    starts = torch.tensor([0, 300, 310])
    ends = torch.tensor([299, 309, 499])
    low, high = practice_bounds({"short": 1, "dance": 250}, names, starts, ends)
    assert low.tolist() == [300, 150]
    assert high.tolist() == [300, 238]
    for failures in ({}, {"unknown": 2}, {"short": 0}, {"short": 10}):
        with pytest.raises(ValueError):
            practice_bounds(failures, names, starts, ends)


@pytest.mark.parametrize(
    "args",
    [
        ["--practice-from-eval", "eval"],
        ["--practice-fraction", "0.5"],
        ["--resume", "last.pt", "--practice-fraction", "nan"],
        [
            "--resume",
            "last.pt",
            "--practice-from-eval",
            "eval",
            "--practice-fraction",
            "1.1",
        ],
    ],
)
def test_practice_cli_rejects_incomplete_recipe_before_creating_output(tmp_path, args):
    from embodiedforge.uni_supermimic import main

    output = tmp_path / "output"
    with pytest.raises(SystemExit) as error:
        main(["train", "--output", str(output), *args])
    assert error.value.code == 2
    assert not output.exists()


def test_failure_practice_matches_actor_and_training_library_without_using_heldout_clips():
    from embodiedforge.workflows.uni_supermimic_practice import matched_failure_frames

    protocol = {
        "robot_xml_sha256": "g1",
        "task_sha256": "task",
        "motions_sha256": "train",
    }
    result = {
        "evaluation_protocol": protocol | {"backend": "mujoco"},
        "actor_state_sha256": "actor",
        "iteration": 42,
        "reference_steps": {"finished": 13, "stopped": 20},
        "per_clip": {
            "finished": {"steps": 13, "failed": False},
            "stopped": {"steps": 8, "failed": True},
        },
    }
    assert matched_failure_frames(result, protocol, "actor", 42) == {"stopped": 8}
    for field in protocol:
        with pytest.raises(ValueError, match=field):
            matched_failure_frames(result, protocol | {field: "different"}, "actor", 42)
    for actor, iteration in (("other", 42), ("actor", 41)):
        with pytest.raises(ValueError, match="resumed actor"):
            matched_failure_frames(result, protocol, actor, iteration)
    result["per_clip"]["stopped"] = {"steps": 20, "failed": False}
    with pytest.raises(ValueError, match="at least one failed clip"):
        matched_failure_frames(result, protocol, "actor", 42)


def test_failure_history_wraps_and_discards_previous_row_assignments():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from embodiedforge.workflows.uni_supermimic_diagnostics import _PelvisHistory

    def decode(values):
        pos, rot = torch.zeros(len(values), 3), torch.zeros(len(values), 3, 3)
        pos[:, 2], rot[:, 2, 2] = values[:, 0], values[:, 1]
        return pos, rot

    motion = SimpleNamespace(
        clip_len=torch.tensor([5, 5]),
        clip_start=torch.tensor([0, 5]),
        ref_state=lambda f: decode(torch.stack((f.float(), 1 - f.float() / 10), 1)),
    )
    mdp = SimpleNamespace(motion=motion, codec=SimpleNamespace(unflatten=decode))
    env = SimpleNamespace(num_envs=2, device="cpu", supermimic_mdp=mdp)
    assert _PelvisHistory(env, 1000).capacity == 4
    history = _PelvisHistory(env, 2)
    history.reset(slice(None))
    for step in (0, 1, 2):
        if step == 2:
            history.reset(torch.tensor([1]))
        frames = torch.tensor([step, 5 if step == 2 else step])
        history.append(
            {"f": frames, "s1": torch.stack((frames + 0.5, -frames.float()), 1)}
        )
    first, recycled = history.read(0, 0), history.read(1, 1)
    assert first["frame"] == [2, 3] and first["reference_height_m"] == [2.0, 3.0]
    assert first["simulated_height_m"] == [1.5, 2.5]
    assert recycled["frame"] == [1] and recycled["reference_height_m"] == [6.0]
    assert recycled["simulated_up_z"] == [-5.0]
