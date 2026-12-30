"""Cross-check the portable overhead release and run without visual assets."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
NAME = "g1-overhead-20261224"
ARCHIVE = EXPERIMENTS / "assets" / f"{NAME}.zip"


def test_overhead_release_identity():
    with ZipFile(ARCHIVE) as archive:

        def read(name):
            return archive.read(f"{NAME}/{name}")

        def load(name):
            return json.loads(read(name))

        lines = read("SHA256SUMS").decode("ascii").splitlines()
        entries = {
            path: value for value, path in (line.split("  ", 1) for line in lines)
        }
        assert len(entries) == len(lines) == len(archive.namelist()) - 1
        for name, digest in entries.items():
            assert sha256(read(name)).hexdigest() == digest
        proof = load(f"evidence/{NAME}.json")
        assert (
            read(f"evidence/{NAME}.json") == (EXPERIMENTS / f"{NAME}.json").read_bytes()
        )
        graph = load("bundle/manifest.json")
        assert proof["simulation_only"] and graph["simulation_only"]
        assert proof["form"] == graph["contract"]["form"] == "overhead"
        assert proof["manifest_sha256"] == entries["bundle/manifest.json"]
        assert graph["checkpoint_sha256"] == entries["training/fast/checkpoint.json"]
        assert (
            graph["phase"]["delayed_checkpoint_sha256"]
            == entries["training/delayed/checkpoint.json"]
        )
        assert (
            graph["encoders"]["correction_sha256"] == entries["bundle/joint_lift.onnx"]
        )
        assert graph["correction"]["sha256"] == entries["bundle/correction.onnx"]
        assert graph["policy_sha256"] == entries["bundle/policy.onnx"]
        assert (
            read("compare.jpg") == (EXPERIMENTS / "assets" / f"{NAME}.jpg").read_bytes()
        )
        assert b"__SHOT_DATA__" not in read("index.html")

        for backend in ("mjbatch", "mujoco"):
            estimates = load(f"evidence/gradcheck-{backend}.json")
            assert estimates["checkpoint_sha256"] == graph["checkpoint_sha256"]
            assert all(e["passed"] for e in (estimates, *estimates["additional_shots"]))

        for key, run, mesh in (
            ("ball_and_joints", "final", "overhead"),
            ("encoders_only", "release-joints", "joints"),
        ):
            proof_run = proof["results"][key]
            assert entries[f"evidence/{run}.json"] == proof_run["summary_sha256"]
            surface = load(f"evidence/{mesh}-mesh.json")
            assert surface["source"] == proof_run["recordings"]["policy"]["sha256"]
            assert surface["summary"] == proof["hand_surfaces"][key]["summary"]
            for side in ("left", "right"):
                detail = surface["summary"][side]
                assert (
                    detail["backside_steps"]
                    == detail["breaks"]
                    == detail["unloaded_overlap_steps"]
                    == 0
                )
                assert detail["max_bend_deg"] < 65
                assert (
                    max(abs(detail[x]) for x in ["signed_min_mm", "signed_max_mm"])
                    < 2.1
                )
            for backend in ("mjbatch", "mujoco"):
                audit = load(f"evidence/audit-{run}-{backend}.json")
                assert audit == proof_run["audits"][backend]
                assert audit["passed"] and audit["steps_per_shot"] == 950

        sweep = proof["delay_sweep"]
        assert [s["delay_ticks"] for s in sweep["rows"]] == list(range(11))
        for row in sweep["rows"]:
            ticks = row["delay_ticks"]
            assert row["script_sha256"] == entries["evidence/audit_g1_stream.py"]
            assert row["manifest_sha256"] == entries["bundle/manifest.json"]
            assert row["summary_sha256"] == entries[f"evidence/delays/{ticks}.json"]
        for mode in ("60hz", "joints"):
            for key, count in sweep["totals"][mode].items():
                assert sum(r[mode][key] for r in sweep["rows"]) == count


@pytest.fixture
def released(tmp_path, monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("onnxruntime", minversion="1.20")
    monkeypatch.setenv("EMBODIEDFORGE_G1_XML", str(tmp_path / "absent-mesh.xml"))
    path = tmp_path / "bundle"
    path.mkdir()
    with ZipFile(ARCHIVE) as archive:
        for f in archive.namelist():
            if f.startswith(NAME + "/bundle/"):
                (path / Path(f).name).write_bytes(archive.read(f))
    return path


def test_delayed_graph_is_bound_to_encoder_deployment(released):
    from embodiedforge.basketball.deploy import Deployment

    deployment = Deployment(released)
    assert deployment.encoders.correction is not deployment.correction
    manifest = released / "manifest.json"
    info = json.loads(manifest.read_text())
    original = info["phase"]["waist_threshold_rad"]
    info["phase"]["waist_threshold_rad"] += 0.01
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="phase estimators"):
        Deployment(released)
    info["phase"]["waist_threshold_rad"] = original
    manifest.write_text(json.dumps(info))
    (released / "joint_lift.onnx").write_bytes(
        (released / "correction.onnx").read_bytes()
    )
    with pytest.raises(ValueError, match="delayed joint correction"):
        Deployment(released)


def test_overhead_release_replays_both_paths(released, tmp_path):
    from embodiedforge.basketball.audit import audit
    from embodiedforge.basketball.camera import CameraProfile
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.evaluation import evaluate
    from embodiedforge.basketball.motion import Spot
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.report import report

    policy = Deployment(released)
    paths = [tmp_path / "sensors", tmp_path / "joints"]
    for joint, path in enumerate(paths):
        result = evaluate(
            released, path, encoder_only=bool(joint), trials=0, record=True
        )["policy"]
        assert result["valid_swishes_without_saturation"] == 16
        assert result["mean_radial_cm"] < 0.65
        assert result["backside_steps"] == result["max_hand_contact_breaks"] == 0
        assert 48 <= result["min_guide_lead_ms"] <= result["max_guide_lead_ms"] <= 54
        assert audit(released, path)["passed"]
        camera = (
            None
            if joint
            else policy.camera_filter(CameraProfile.from_hz(60, latency=6))
        )
        shot = replay(
            policy.model(),
            Spot("R-Elbow", 2.2, -16),
            policy,
            delay=10,
            correction=None if joint else policy.correction,
            camera_filter=camera,
            encoders=policy.encoders if joint else None,
        )
        assert shot.metrics["swish"] and shot.metrics["motion_valid"]
        assert shot.metrics["hands"]["guide_lead_ms"] == pytest.approx(50, abs=2)
    with pytest.raises(ValueError, match="motor delay|control delay"):
        replay(policy.model(), Spot("test", 2.6, 0), policy, delay=-1)
    path = report(released, paths[0], tmp_path / "report", encoders=paths[1])
    text = path.read_text(encoding="utf-8")
    assert '"form":"overhead"' in text and 'id="leftOff"' in text
    assert '"jointMode":' in text and "__SHOT_DATA__" not in text
