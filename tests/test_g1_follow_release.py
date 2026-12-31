"""Portable G1 controller, signal history and auditable trial counts."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
NAME = "g1-follow-20261224"
ARCHIVE = EXPERIMENTS / "assets" / f"{NAME}.zip"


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


def test_dense_adaptive_filter_matches_delivered_bias_and_drift(released):
    """The switch at tick 90 must use the exact previously delivered packets."""
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.motion import (
        LIFT_SAMPLES,
        SPOTS,
        rotation,
        sensor_noise,
    )
    from embodiedforge.basketball.replay import _steering_noise, replay

    actor = Deployment(released)
    seed, sigma = 703901, 0.0008
    spot = SPOTS[5]
    bias = np.array([0.0007, -0.0005])
    drift = np.array([0.0003, 0.0002])
    result = replay(
        actor.model(),
        spot,
        actor,
        correction=actor.correction,
        bias_estimator=actor.bias_estimator,
        steering=actor.steering,
        recovery=actor.recovery,
        sensor_error=bias,
        sensor_drift=drift,
        encoder_sigma=sigma,
        noise_seed=seed,
    )
    assert result.metrics["high_encoder_jitter"]
    # Use a noiseless camera with a known bias and linear clock drift. Send
    # individual packets without relying on the batch camera noise generator.
    _, late, held = sensor_noise(
        np.random.default_rng(seed), (), encoder=sigma, hold=True
    )
    noise = _steering_noise(seed, sigma, None, held, late, LIFT_SAMPLES)
    controller = actor.controller(spot.target)
    forward = rotation(spot.yaw)[:, 0]
    for tick, state in enumerate(result.states[:206]):
        q = state[7:36].copy()
        if 1 <= tick <= len(noise):
            q += noise[tick - 1]
        ball = np.array([(state[36:38] - spot.origin) @ forward, state[38]])
        ball += bias + tick / LIFT_SAMPLES[-1] * drift
        actual = controller.step(tick, ball, q)
        np.testing.assert_allclose(actual, result.commands[tick], rtol=0, atol=1e-9)
    assert controller.feedback_metrics()["high_encoder_jitter"]


def test_release_hashes_and_paired_sweep():
    with ZipFile(ARCHIVE) as archive:

        def read(name):
            return archive.read(f"{NAME}/{name}")

        def load(name):
            return json.loads(read(name))

        lines = read("SHA256SUMS").decode("ascii").splitlines()
        entries = {
            name: digest for digest, name in (line.split("  ", 1) for line in lines)
        }
        assert len(entries) == len(lines) == len(archive.namelist()) - 1
        for name, digest in entries.items():
            assert sha256(read(name)).hexdigest() == digest
        assert (
            read("compare.jpg") == (EXPERIMENTS / "assets" / f"{NAME}.jpg").read_bytes()
        )
        assert (
            read(f"evidence/{NAME}.json") == (EXPERIMENTS / f"{NAME}.json").read_bytes()
        )
        proof = load(f"evidence/{NAME}.json")
        manifest = load("bundle/manifest.json")
        assert proof["simulation_only"] and manifest["simulation_only"]
        assert proof["manifest_sha256"] == entries["bundle/manifest.json"]
        assert manifest["checkpoint_sha256"] == entries["training/fast/checkpoint.json"]
        assert (
            manifest["phase"]["delayed_checkpoint_sha256"]
            == entries["training/delayed/checkpoint.json"]
        )
        training = proof["training"]
        for stage in ("return", "return-mujoco", "anticipate", "robust"):
            assert training[stage] == load(f"training/{stage}/run.json")
            assert training[stage]["status"] == "complete"
        assert (
            manifest["recovery"]["sha256"]
            == training["return"]["recovery_sha256"]
            == entries["bundle/recovery.npz"]
        )
        assert training["return"]["gradient"]["relative_error"] < 1e-5
        assert (
            training["return-mujoco"]["recovery_sha256"]
            == training["return"]["recovery_sha256"]
        )
        assert (
            entries["training/return-mujoco/metrics.jsonl"]
            == proof["recovery_metrics_sha256"]
            == entries["training/return/metrics.jsonl"]
        )
        assert proof["inspector_sha256"] == entries["inspect.html"]
        assert b"__STREAM_RECORDS__" not in read("inspect.html")
        for key, record in proof["noise_profiles"].items():
            assert record["script_sha256"] == entries["evidence/compare_g1_noise.py"]
            assert record["stream_sha256"] == entries["evidence/audit_g1_stream.py"]
            assert record["summary_sha256"] == entries[f"evidence/{key}.json"]
            assert record["manifest_sha256"] == proof["manifest_sha256"]
            summary = load(f"evidence/{key}.json")
            for profile, row in record["cases"].items():
                assert summary[profile].items() >= row.items()
                assert row["high_jitter_shots"] == record["trials"]
        assert training["robust"]["steering_sha256"] == entries["bundle/steering.json"]
        assert manifest["steering"] == load("bundle/steering.json")
        for graph in ("load", "aim", "noisy_aim", "final"):
            assert (
                manifest["steering"][graph + "_sha256"]
                == entries[f"bundle/{graph}.onnx"]
            )
        for mode in ("eval", "joints"):
            detail = proof["results"][mode]
            assert detail["summary_sha256"] == entries[f"evidence/{mode}.json"]
            policy = load(f"evidence/{mode}.json")["policy"]
            assert policy["valid_swishes_without_saturation"] == 16
            for kind in ("clearance", "mesh"):
                report = load(f"evidence/{mode}-{kind}.json")
                assert report["source"] == detail["recordings"]["policy"]["sha256"]
            bounds = detail["sampled_clearance"]
            assert bounds["inconclusive"] == 0 and bounds["bound_mm"] >= 25
            for side in ("left", "right"):
                hand = detail["hand_surfaces"][side]
                assert (
                    hand["backside_steps"]
                    == hand["breaks"]
                    == hand["unloaded_overlap_steps"]
                    == 0
                )
            for backend in ("mujoco", "mjbatch", "mujoco310"):
                audit = load(f"evidence/audit-{mode}-{backend}.json")
                assert audit == detail["audits"][backend]
                assert audit["passed"] and audit["steps_per_shot"] == 950
        sweep = proof["delay_sweep"]
        assert [v["delay_ticks"] for v in sweep["rows"]] == list(range(11))
        for key, row in [
            (f"sweep/{i}", row) for i, row in enumerate(sweep["rows"])
        ] + list(proof["independent_trials"].items()):
            assert row["script_sha256"] == entries["evidence/audit_g1_stream.py"]
            assert row["summary_sha256"] == entries[f"evidence/{key}.json"]
            assert row["manifest_sha256"] == proof["manifest_sha256"]
            raw = load(f"evidence/{key}.json")
            for feedback in ("60hz", "joints"):
                assert raw[feedback].items() >= row[feedback].items()
                assert row[feedback]["verified_steps"] == row["trials"] * 2300
                assert row[feedback]["max_state_delta"] == 0
        for feedback, total in sweep["totals"].items():
            for field in (
                "shots",
                "made",
                "valid_swishes",
                "stable_returns",
                "shots_with_saturation",
            ):
                assert total[field] == sum(
                    row[feedback][field] for row in sweep["rows"]
                )
            assert total["shots"] == total["made"] == total["stable_returns"] == 704
            assert total["valid_swishes"] == 703 and total["shots_with_saturation"] == 0


def test_calibration_rejects_mixed_files_and_run_identity(released):
    from embodiedforge.basketball.deploy import Deployment

    actor = Deployment(released)
    with ZipFile(ARCHIVE) as archive:
        run = json.loads(archive.read(f"{NAME}/evidence/eval-run.json"))
    assert actor.feedback_for(run) == (actor.correction, actor.bias_estimator)
    for name in ("steering", "recovery"):
        with pytest.raises(ValueError, match=name):
            actor.feedback_for({**run, f"{name}_sha256": None})
    for name, match in (("final.onnx", "steering"), ("recovery.npz", "recovery")):
        path = released / name
        original = path.read_bytes()
        path.write_bytes(original[:-1])
        with pytest.raises(ValueError, match=match):
            Deployment(released)
        path.write_bytes(original)
    spec = actor.manifest
    spec["steering"]["parent"]["policy"] = spec["court_sha256"]
    (released / "manifest.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="parent policy"):
        Deployment(released)


def test_inspector_records_match_paired_audits():
    """Counts in the offline view must cover misses and late impacts too."""
    with ZipFile(ARCHIVE) as archive:
        proof = json.loads(archive.read(f"{NAME}/evidence/{NAME}.json"))
        html = archive.read(f"{NAME}/inspect.html").decode("utf-8")
    runs, _ = json.JSONDecoder().raw_decode(html.split("const runs=", 1)[1])
    expected = {
        row["shots_sha256"]: row
        for row in (
            *proof["delay_sweep"]["rows"],
            *proof["independent_trials"].values(),
        )
    }
    assert len(runs) == len(expected) == 15
    for run in runs:
        audit = expected.pop(run["sha256"])
        assert run["seed"] == audit["seed"]
        assert run["delay"] == 2 * audit["delay_ticks"]
        assert len(run["shots"]) == 2 * audit["trials"]
        starts = {}
        for mode in ("60hz", "joints"):
            shots = [s for s in run["shots"] if s["mode"] == mode]
            data = audit[mode]
            starts[mode] = {s["id"]: (s["range"], s["angle"]) for s in shots}
            assert len(starts[mode]) == len(shots) == data["shots"]
            assert sum(s["made"] for s in shots) == data["made"]
            assert sum(s["clean"] for s in shots) == data["valid_swishes"]
            assert sum(s["stable"] for s in shots) == data["stable_returns"]
            assert (
                sum(s["hit"] is not None for s in shots)
                == data["shots_with_late_ball_impact"]
            )
            assert (
                sum(s["saturation"] > 0 for s in shots) == data["shots_with_saturation"]
            )
            assert all(s["hands"][0] < s["hands"][1] for s in shots)
        assert starts["60hz"] == starts["joints"]


@pytest.mark.parametrize("joint", (False, True))
def test_arm_return_and_delayed_replay(released, joint):
    from embodiedforge.basketball.camera import CameraProfile
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.recovery import HOLD_STEPS
    from embodiedforge.basketball.replay import observation, replay

    actor = Deployment(released)
    model, spot = actor.model(), SPOTS[5]
    camera = (
        None if joint else actor.camera_filter(CameraProfile.from_hz(60, latency=6))
    )
    shot = replay(
        model,
        spot,
        actor,
        delay=10,
        correction=None if joint else actor.correction,
        camera_filter=camera,
        encoders=actor.encoders if joint else None,
        recovery=actor.recovery,
        steering=actor.steering,
    )
    assert shot.metrics["motion_valid"] and shot.metrics["swish"]
    # The first incoming sample at tick 290 must be finite even though the
    # ankle filters do not apply a correction on initialization.
    controller = actor.controller(spot.target, encoder_only=joint, camera=camera)
    requests = np.empty_like(shot.commands)
    for tick, state in enumerate(shot.states[:-1]):
        ball = None
        if camera and tick in camera.arrivals:
            ball = observation(spot, shot.states[tick - camera.profile.latency, 36:39])[
                2:
            ]
        if tick == 290:
            with pytest.raises(ValueError, match="recovery"):
                controller.step(tick, ball, None)
        requests[tick] = controller.step(tick, ball, state[7:36])
    assert (
        controller.finished
        and controller.recovery_enabled
        and controller.steering_enabled
    )
    assert 0 < controller.feedback_metrics()["ankle_feedback_rad"] <= 0.03
    np.testing.assert_array_equal(requests[-1], actor.recovery.targets[-1])
    # Drain all ten queued commands before holding the final target.
    applied = np.pad(requests, ((10, HOLD_STEPS - 10), (0, 0)), mode="edge")
    np.testing.assert_allclose(
        applied[: len(requests)], shot.commands, rtol=0, atol=1e-9
    )
    held = replay(model, spot, applied_controls=applied)
    assert held.metrics["post_shot_ball_impact"] is None
    assert held.metrics["motion_valid"] and held.metrics["swish"]
    assert np.linalg.norm(held.states[-251:, 43:46], axis=1).max() < 0.01
