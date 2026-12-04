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
