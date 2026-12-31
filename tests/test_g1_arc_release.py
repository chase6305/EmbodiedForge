"""Check the portable G1 experiment, saved observations and both CPU schedules."""

import io
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs" / "experiments"
NAME = "g1-arc-20261225"
ARCHIVE = DOCS / "assets" / f"{NAME}.zip"


def evidence():
    return json.loads((DOCS / f"{NAME}.json").read_bytes())


def test_archive_checksums_and_dependencies():
    report = evidence()
    assert report["simulation_only"] and report["control_period_s"] == 0.002
    with ZipFile(ARCHIVE) as package:
        manifest = package.read(f"{NAME}/SHA256SUMS").decode().splitlines()
        expected = {}
        for line in manifest:
            value, path = line.split("  ", 1)
            assert not path.startswith("/") and ".." not in Path(path).parts
            assert path not in expected
            expected[path] = value
        files = [f"{NAME}/{k}" for k in [*expected, "SHA256SUMS"]]
        assert sorted(package.namelist()) == sorted(files)
        for name, digest in expected.items():
            value = sha256()
            with package.open(f"{NAME}/{name}") as stream:
                while block := stream.read(512 * 1024):
                    value.update(block)
            assert value.hexdigest() == digest, name
        assert (
            package.read(f"{NAME}/evidence.json")
            == (DOCS / f"{NAME}.json").read_bytes()
        )
        assert (
            expected["finger/poster.jpg"]
            == sha256((DOCS / "assets" / f"{NAME}.jpg").read_bytes()).hexdigest()
        )
        assert expected["inspect.html"] == report["inspector_sha256"]
        assert expected["anatomy/index.html"] == report["viewers"]["anatomy"]["sha256"]
        assert (
            expected["finger/replay.mp4"] == report["media"]["finger"]["video_sha256"]
        )
        assert expected["bundle/manifest.json"] == report["manifest_sha256"]
        assert expected["bundle/court.xml"] == report["court_sha256"]
        assert expected["split/manifest.json"] == report["split_manifest_sha256"]
        assert expected["trim/manifest.json"] == report["trim_manifest_sha256"]
        assert expected["soft/manifest.json"] == report["soft"]["manifest_sha256"]
        assert expected["soft/wrist.npz"] == report["soft"]["wrist_sha256"]
        for key, audit in report["wrist_streams"].items():
            assert expected[f"evidence/{key}-wrist.json"] == audit["sha256"]
            assert audit["combined"]["trials"] == 384
        archived = report["reproduction"]["archived"]
        assert archived["all_identical"] and archived["used_archived_guard"]
        assert archived["compared_files"] == sum(
            d["verified_files"] for d in archived["stages"].values()
        )
        for key, run in archived["fixed"].items():
            assert run["audit"]["passed"]
            assert (
                run["replay_sha256"]
                == report["fixed"][f"split-{key}"]["recordings"]["policy"]["sha256"]
            )
        for key, info in report["training"].items():
            assert expected[f"training/{key}/metrics.jsonl"] == info["metrics_sha256"]
        guard = json.loads(package.read(f"{NAME}/training/guarded-flick/steering.json"))
        assert (
            expected["training/guarded-flick/track178.onnx"] == guard["track178_sha256"]
        )
        assert (
            guard["recovery_sha256"] == report["training"]["flick"]["recovery_sha256"]
        )
        for key, digest in report["command_sample"].items():
            if key in ("inputs_sha256", "commands_sha256"):
                assert expected[f"loss-3d/{key.split('_')[0]}-01-1.npz"] == digest


def test_angles_clearance_and_contact_results():
    report = evidence()
    fixed = report["fixed"]
    old = fixed["baseline-shots"]["wrist"]
    assert report["unchanged_first_commands"] == 187
    assert old["finger_axis"]["observed"] == 8
    assert old["right_elbow"]["finger_below_ms"] == 230
    for key in ("eval", "joints"):
        shot = fixed[f"final-{key}"]
        assert shot["recordings"] == fixed[f"split-{key}"]["recordings"]
        stats = shot["results"]["policy"]
        assert stats["valid_swishes_without_saturation"] == stats["shots"] == 16
        assert stats["backside_steps"] == stats["max_hand_contact_breaks"] == 0
        assert stats["net_contacts"] == stats["cleared_below_net"] == 16
        assert all(x["passed"] for x in shot["engines"].values())
        gap = shot["static_mesh"]["clearance"]
        assert gap["checked"] == gap["poses"] * gap["pairs_per_pose"]
        assert gap["inconclusive"] == 0 and gap["bound_mm"] >= 25
        timing = shot["wrist"]["finger_axis"]
        assert timing["observed"] == 16 and timing["max_ms"] <= 164
    pose = fixed["final-eval"]["wrist"]["right_elbow"]
    assert (pose["contact_below_ms"], pose["finger_below_ms"]) == (108, 156)
    angles = pose["angles_after_ms"]["120"]
    assert angles["contact_center_deg"] < 0 < angles["finger_axis_deg"] < 7
    assert report["split_parity"]["identical_requests"]
    assert report["split_parity"]["identical_metrics"]
    assert report["split_parity"]["max_command_delta_rad"] < 1e-9


def test_stream_counts_keep_repeated_conditions_and_failures_separate():
    report = evidence()
    order = report["inspector_order"]
    assert len(set(order)) == len(order) == 27
    count = 0
    with ZipFile(ARCHIVE) as package:
        for key in order:
            audit = report["audits"][key]
            raw = package.read(f"{NAME}/evidence/{key}/summary.json")
            assert sha256(raw).hexdigest() == audit["summary_sha256"]
            for name, stats in json.loads(raw).items():
                for field in ("shots", "made", "valid_swishes", "stable_returns"):
                    assert stats[field] == audit["modes"][name][field]
                assert stats["verified_steps"] == 2300 * stats["shots"]
                count += stats["shots"]
    assert count == report["inspected_rows"] == 13868
    high = report["audits_by_group"]["noise"]
    assert high["shots"] == high["made"] == high["stable_returns"] == 384
    assert high["shots_with_saturation"] == 0
    assert report["paired"]["previous-high"]["gained"] == 17
    edge = report["audits"]["return-edge"]
    assert edge["modes"]["60hz"]["made"] == 1980
    assert edge["modes"]["joints"]["made"] == 1973
    failed = {row["name"] for row in edge["exceptions"]}
    assert len(failed) == 10
    for track in report["viewers"]["return-3d"]["tracks"]:
        assert {f"stream-{item['index']:04d}" for item in track["samples"]} == failed


def test_gentler_wrist_keeps_launch_and_distinguishes_rotation_from_drop():
    report = evidence()
    streams = report["wrist_streams"]
    base = streams["final-high"]["combined"]
    soft = report["soft"]
    trial = streams["soft-high"]["combined"]
    assert streams["previous-high"]["combined"]["turned"] == 348
    assert base["turned"] == trial["turned"] == 384
    assert trial["returned_above"] == base["returned_above"] == 0
    assert trial["time_ms"][1] == base["time_ms"][1] == 158
    assert trial["largest_20ms_drop_deg"][1] < base["largest_20ms_drop_deg"][1]
    changes = soft["hand_changes"]
    assert changes["largest_20ms_drop_deg"]["lower"] == 384
    assert changes["rms_20ms_hand_turn_deg"]["lower"] == 384
    assert changes["largest_20ms_hand_turn_deg"]["equal"] == 358
    assert soft["unchanged_first_commands"] == 200
    assert soft["high_noise"]["made"] == soft["high_noise"]["stable_returns"] == 384
    assert soft["long"]["made"] == 1757 and soft["long"]["shots"] == 1760
    assert soft["selected_cases"]["same_result"] == 20
    for row in soft["fixed"].values():
        assert row["results"]["valid_swishes_without_saturation"] == 16
        assert row["lower_peak_drop"] == 16 and row["audit"]["passed"]
        assert row["clearance"]["bound_mm"] >= 25
    for pair in soft["paired"].values():
        assert pair["identical_start"]
        counts = pair["identical_values"]
        assert all(value == counts["pairs"] for value in counts.values())


def test_browser_distinguishes_hand_release_foot_load_and_late_collision(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "benchmarks"))
    from inspect_g1_stream import _shot

    with ZipFile(ARCHIVE) as package:

        def shot(key):
            row = json.loads(package.read(f"{NAME}/evidence/{key}.json"))
            return _shot(row["metrics"] | {"feedback": row["feedback"]})

        cut = shot("camera-cut")
        impact = shot("hip-impact")
    assert cut["hands"] == [336, 384] and cut["minFoot"] > 40
    assert cut["unloaded"] == 0 and cut["turn"]["below_wrist_ms"] == 108
    assert cut["fallback"] == 113 and cut["received"] == 5 and cut["lost"] == 2
    assert cut["stable"] and cut["hit"] is None
    assert impact["made"] and not impact["stable"] and not impact["valid"]
    assert impact["hit"] == [4.38, "left_hip_yaw_link"]


def test_combined_delay_loss_and_cut_trial_keeps_all_three_modes():
    report = evidence()
    pair = report["offline_comparison"]
    assert pair["identical_values"]["pairs"] == 198
    with ZipFile(ARCHIVE) as package:
        for name in ("split", "soft"):
            model = pair[name]
            assert model["seed"] == 733891701 and model["trials"] == 66
            assert model["camera_rates_hz"] == [30, 60]
            assert model["camera_latency_ticks"] == 20
            assert model["camera_cut_tick"] == 99
            assert model["camera_loss_probability"] == 0.35
            path = f"{NAME}/evidence/offline-{name}"
            raw = package.read(path + "/summary.json")
            assert sha256(raw).hexdigest() == model["summary_sha256"]
            assert {k: v["made"] for k, v in json.loads(raw).items()} == {
                "30hz": 65,
                "60hz": 66,
                "joints": 66,
            }
            assert all(x["stable_returns"] == 66 for x in model["modes"].values())
            assert model["exceptions"][0]["name"] == "stream-0043"
            assert (
                sha256(package.read(path + "-wrist.json")).hexdigest()
                == model["wrist"]["file_sha256"]
            )
    tracks = pair["viewer"]["tracks"]
    assert [t["sample"]["feedback"] for t in tracks] == ["joints", "30hz", "60hz"]
    assert {t["sample"]["index"] for t in tracks} == {43}
    assert [t["measurements"]["made"] for t in tracks] == [True, False, True]
    assert [t["measurements"]["encoder_fallback_tick"] for t in tracks[1:]] == [110, 82]
    changes = pair["hand_changes"]["largest_20ms_drop_deg"]
    assert (changes["pairs"], changes["lower"], changes["higher"]) == (132, 128, 0)


def test_command_tape_without_training_or_original_xml(tmp_path, monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("onnxruntime", minversion="1.20")
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.tape import replay_inputs

    monkeypatch.setenv("EMBODIEDFORGE_G1_XML", str(tmp_path / "missing.xml"))
    with ZipFile(ARCHIVE) as package:
        inputs = package.read(f"{NAME}/loss-3d/inputs-01-1.npz")
        reference = package.read(f"{NAME}/loss-3d/commands-01-1.npz")
        previous = None
        for prefix in ("bundle", "split"):
            for name in package.namelist():
                if name.startswith(f"{NAME}/{prefix}/"):
                    (tmp_path / Path(name).name).write_bytes(package.read(name))
            actor = Deployment(tmp_path)
            with np.load(io.BytesIO(inputs), allow_pickle=False) as tape:
                assert not {"states", "requested_rad", "applied_rad"}.intersection(tape)
                assert tape["rate_hz"] == 30 and tape["latency_ticks"] == 20
                assert tape["delivery_ticks"][-1] < 99
                requests, applied = replay_inputs(actor, tape)
            assert requests.shape == applied.shape == (2300, 29)
            with np.load(io.BytesIO(reference), allow_pickle=False) as data:
                np.testing.assert_allclose(
                    requests, data["requested_rad"], rtol=0, atol=1e-9
                )
                np.testing.assert_allclose(
                    applied, data["applied_rad"], rtol=0, atol=1e-9
                )
            if previous is not None:
                np.testing.assert_allclose(requests, previous, rtol=0, atol=1e-12)
            previous = requests


def test_wrist_binding_and_guard_window(tmp_path):
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("onnxruntime", minversion="1.20")
    from embodiedforge.basketball import wrist
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.recovery import FOLLOW, START

    with ZipFile(ARCHIVE) as package:
        for prefix in ("bundle", "split", "soft"):
            for name in package.namelist():
                if name.startswith(f"{NAME}/{prefix}/"):
                    (tmp_path / Path(name).name).write_bytes(package.read(name))
            actor = Deployment(tmp_path)
            if prefix == "bundle":
                base = actor
            if prefix == "split":
                assert wrist.parent_id(actor.manifest) == wrist.parent_id(base.manifest)
        run = json.loads(package.read(f"{NAME}/evidence/soft-eval/run.json"))
    actor.feedback_for(run)
    with pytest.raises(ValueError, match="recovery"):
        base.feedback_for(run)

    path = tmp_path / "wrist.npz"
    correction = path.read_bytes()
    assert actor.recovery_sha256 == sha256(correction).hexdigest()
    original = base.recovery.follow
    change = actor.recovery.follow - original
    assert not actor.recovery.follow.flags.writeable
    assert not change[: wrist.FIRST + 1 - FOLLOW].any()
    assert not change[-10:].any()
    assert set(np.flatnonzero(change.any(axis=0))) == set(wrist.JOINTS)
    parent = base.manifest
    model = base.model()
    modified = dict(parent, policy_sha256="0" * 64)
    with pytest.raises(ValueError, match="base deployment"):
        wrist.apply(correction, modified, model, base.recovery)
    for index, value in ((0, 0.1), (-1, 0.1), (-10, 1e-6), (5, np.nan), (6, np.inf)):
        invalid = np.zeros((START - wrist.FIRST, len(wrist.JOINTS)))
        invalid[index, 0] = value
        with pytest.raises(ValueError, match="transition"):
            wrist.apply(wrist.payload(invalid, parent), parent, model, base.recovery)
    path.write_bytes(correction + b"x")
    with pytest.raises(ValueError, match="wrist adjustment"):
        Deployment(tmp_path)
