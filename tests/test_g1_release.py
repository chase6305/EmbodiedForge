"""Regression checks for the published controller without training dependencies."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
NAME = "g1-basketball-apg-20261224"
PACKAGE = EXPERIMENTS / "assets" / f"{NAME}.zip"


def test_g1_release_inventory():
    """Link the measured results to the actual checkpoint, graphs and audit."""
    with ZipFile(PACKAGE) as archive:

        def read(path):
            return archive.read(f"{NAME}/{path}")

        lines = read("SHA256SUMS").decode("ascii").splitlines()
        entries = {path: value for value, path in (s.split("  ", 1) for s in lines)}
        assert len(lines) == len(entries) == len(archive.namelist()) - 1
        for path, expected in entries.items():
            assert sha256(read(path)).hexdigest() == expected

        proof = read(f"evidence/{NAME}.json")
        assert proof == (EXPERIMENTS / f"{NAME}.json").read_bytes()
        report = json.loads(proof)
        model = json.loads(read("bundle/manifest.json"))
        assert entries["bundle/manifest.json"] == report["manifest_sha256"]
        assert entries["training/checkpoint.json"] == model["checkpoint_sha256"]
        assert entries["bundle/policy.onnx"] == model["policy_sha256"]
        for engine in ("mujoco", "mjbatch"):
            check = json.loads(read(f"evidence/gradcheck-{engine}.json"))
            assert (
                check["passed"]
                and check["checkpoint_sha256"] == model["checkpoint_sha256"]
            )
        stream = report["stream_validation"]
        assert stream["manifest_sha256"] == report["manifest_sha256"]
        assert entries["evidence/audit_g1_stream.py"] == stream["script_sha256"]
        assert entries["evidence/stream-validation.json"] == stream["summary_sha256"]


def test_g1_release_streaming_from_collision_model(tmp_path, monkeypatch):
    """The distributed runtime must not require the original visual model."""
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("onnxruntime", minversion="1.20")

    from embodiedforge.basketball.audit import audit
    from embodiedforge.basketball.evaluation import evaluate

    monkeypatch.setenv("EMBODIEDFORGE_G1_XML", str(tmp_path / "absent.xml"))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with ZipFile(PACKAGE) as archive:
        for entry in archive.namelist():
            if entry.startswith(f"{NAME}/bundle/"):
                (bundle / Path(entry).name).write_bytes(archive.read(entry))

    for encoders, tolerance_cm in ((False, 0.15), (True, 0.8)):
        output = tmp_path / ("joints" if encoders else "ball")
        result = evaluate(bundle, output, encoder_only=encoders, trials=0, record=True)
        assert result["policy"]["valid_swishes"] == 16
        assert result["policy"]["shots_with_saturation"] == 0
        assert result["policy"]["mean_radial_cm"] < tolerance_cm
        checked = audit(bundle, output)
        assert checked["passed"] and checked["encoder_only"] == encoders
        assert checked["shots"] == 16 and checked["steps_per_shot"] == 950
