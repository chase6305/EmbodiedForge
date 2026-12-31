"""Keep the portable G1 controller, diagnostics, and published replays in sync."""

import io
import json
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
TAG = "g1-touch-20261225"
ARCHIVE = DOCS / "assets" / f"{TAG}.zip"


def report():
    return json.loads((DOCS / f"{TAG}.json").read_bytes())


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
        self.chapters = []

    def handle_starttag(self, tag, attrs):
        for attr, value in attrs:
            if attr in ("src", "href", "poster"):
                self.targets.append(urlsplit(value))
            if tag == "button" and attr == "data-start":
                self.chapters.append(float(value))


def test_portable_contents_and_viewer_provenance():
    r = report()
    assert r["simulation_only"] and r["control_period_s"] == 0.002
    assert ARCHIVE.stat().st_size < 50 * 1024**2
    with ZipFile(ARCHIVE) as z:
        checks = {}
        for line in z.read(f"{TAG}/SHA256SUMS").decode().splitlines():
            expected, path = line.split("  ", 1)
            assert not Path(path).is_absolute() and ".." not in Path(path).parts
            assert path not in checks
            checks[path] = expected
            data = sha256()
            with z.open(f"{TAG}/{path}") as f:
                while block := f.read(512 * 1024):
                    data.update(block)
            assert data.hexdigest() == expected, path
        assert sorted(z.namelist()) == sorted(
            f"{TAG}/{p}" for p in [*checks, "SHA256SUMS"]
        )
        assert z.read(f"{TAG}/evidence.json") == (DOCS / f"{TAG}.json").read_bytes()
        assert checks["bundle/manifest.json"] == r["manifest_sha256"]
        assert checks["bundle/court.xml"] == r["court_sha256"]
        assert checks["inspect.html"] == r["inspector_sha256"]
        assert checks["film/replay.mp4"] == r["media"]["compact_sha256"]
        assert (
            checks["film/poster.jpg"]
            == sha256((DOCS / "assets" / f"{TAG}.jpg").read_bytes()).hexdigest()
        )
        assert checks["gesture/index.html"] == r["viewers"]["compact"]["sha256"]
        page = LocalLinks()
        page.feed(z.read(f"{TAG}/index.html").decode())
        assert page.chapters == [
            part["frame"] / r["media"]["fps"] for part in r["media"]["chapters"]
        ]
        assert any(
            "view=profile" in u.fragment and "tick=308" in u.fragment
            for u in page.targets
        )
        assert any("filter=reach" in u.fragment for u in page.targets)
        for link in page.targets:
            assert not link.netloc and not link.scheme
            assert not link.path or link.path in checks
        for name, expected in r["variants"].items():
            files = json.loads(z.read(f"{TAG}/variants/{name}/files.json"))
            assert files["manifest.json"] == expected
            for file, value in files.items():
                assert (
                    checks.get(f"variants/{name}/{file}", checks.get(f"bundle/{file}"))
                    == value
                )
        for key, item in r["training"].items():
            assert {q["physics"] for q in item["runs"]} == {"mujoco", "mjbatch"}
            assert len({q["output_sha256"] for q in item["runs"]}) == 1
            for run in item["runs"]:
                path = "training/" + run["run"]
                assert checks[path + "/run.json"] == run["run_sha256"]
                assert checks[path + "/metrics.jsonl"] == run["metrics_sha256"]
                log = json.loads(z.read(f"{TAG}/{path}/run.json"))
                assert log["status"] == "complete" and log["algorithm"] == "apg", key
                assert (
                    log[Path(item["artifact"]).stem + "_sha256"] == run["output_sha256"]
                )
        assert r["forecast"]["jitter_sha256"] == checks["bundle/jitter.npz"]
        assert r["forecast"]["extends_sha256"] == checks["variants/near/jitter.npz"]
        assert r["forecast"]["manifest_sha256"] == r["variants"]["near"]


def test_two_arm_hold_and_ball_orientation_have_independent_checks():
    r = report()
    assert r["hold_gradient"]["relative_error"] < 1e-7
    fixed = r["fixed"]
    for name in ("guarded-eval", "guarded-joints"):
        s = fixed[name]
        assert s["shots"] == s["valid_swishes_without_saturation"] == 16
        assert s["both_hands_loaded"] == 16 and s["max_hand_contact_breaks"] == 0
        assert s["backside_steps"] == s["separation"]["inconclusive"] == 0
        assert s["separation"]["bound_mm"] > 24
        assert s["min_hold_ms"] >= 290
        assert s["max_spin_rate_disagreement_rad_s"] < 1e-9
        assert set(s["audit"]) == {"mujoco", "mujoco310", "mjbatch"}
        assert all(x["passed"] for x in s["audit"].values())
    for view in ("gesture", "compact"):
        assert [t["sha256"] for t in r["viewers"][view]["tracks"]] == [
            fixed[k]["replay_sha256"]
            for k in ("guarded-eval", "hold-eval", "guarded-joints", "soft-eval")
        ]
    old, base, current = (r["right_elbow"][k] for k in ("soft", "hold", "guarded"))
    assert old["together"]["span_ms"] == 0
    assert current["together"]["span_ms"] == 298
    pose = current["samples"]["250"]
    assert min(pose["left_wrist_m"], pose["right_wrist_m"]) > pose["head_top_m"]
    assert pose["right_forearm_deg"] >= 45 and pose["right_axis_deg"] <= -10
    assert current["backspin_rad_s"] > 21 > base["backspin_rad_s"]
    assert current["spin_axis_error_deg"] < 1 < base["spin_axis_error_deg"]


def test_grouped_streams_keep_repeated_starts_and_late_makes_separate():
    r = report()
    trial = r["streams"]
    groups = trial["groups"]
    assert len({g["settings"]["seed"] for g in groups}) == len(groups) == 21
    assert sum(g["settings"]["trials"] for g in groups) == trial["starts"] == 4163
    assert sum(trial["trials_by_mode"].values()) == 10295
    a, b = (trial["results"][k] for k in ("previous", "current"))
    assert a["made"] == 10288 and a["impact"] == 6
    assert b["made"] == b["stable"] == b["valid"] == 10295
    assert b["saturated"] == b["impact"] == 0
    assert 0 < b["spin"] < b["trials"] and b["opposite"] == 1
    assert b["max_demand"] > a["max_demand"] and b["max_demand"] < 1
    for side in ("previous", "current"):
        for k in ("trials", "made", "stable", "clean", "impact", "opposite"):
            assert (
                sum(g["results"][side][k] for g in groups) == trial["results"][side][k]
            )
    for key in ("made", "clean", "valid", "stable"):
        change = trial["results"]["changes"][key]
        assert b[key] - a[key] == change["gained"] - change["lost"]
    assert r["near"]["calibration_cases"] and r["near"]["selected"] == 248
    assert r["near"]["current"]["made"] == 219
    assert r["near"]["current"]["post_shot_ball_impact"] == 3
    far = r["far"]
    assert far["previous_sha256"] == r["variants"]["near"]
    assert far["partitions"]["independent"]["count"] == 38
    assert far["changes"] == dict(count=97, previous=73, current=86, gained=14, lost=1)
    (late,) = far["late"]["current"]["records"]
    assert late["index"] == 7075
    assert late["late_tick"] == 1000 > r["score_steps"] == 950
    assert r["near"]["late"]["current"]["count"] == 4


def test_replay_portable_sensor_tape_on_both_schedules(tmp_path, monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("onnxruntime", minversion="1.20")
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.tape import replay_inputs

    monkeypatch.setenv("EMBODIEDFORGE_G1_XML", str(tmp_path / "missing.xml"))
    with ZipFile(ARCHIVE) as z:
        for variant in ("bundle", "single"):
            root = tmp_path / variant
            root.mkdir()
            if variant == "bundle":
                for entry in z.namelist():
                    if entry.startswith(f"{TAG}/bundle/"):
                        (root / Path(entry).name).write_bytes(z.read(entry))
            else:
                prefix = f"{TAG}/variants/single/"
                files = json.loads(z.read(prefix + "files.json"))
                for name in files:
                    path = prefix + name
                    if path in z.namelist():
                        (root / name).write_bytes(z.read(path))
                    else:
                        (root / name).write_bytes(
                            (tmp_path / "bundle" / name).read_bytes()
                        )
            actor = Deployment(root)
            contract = actor.manifest["jitter"]["contract"]
            assert contract["kind"] == "g1-overhead-jitter-v3"
            assert contract["reach_forecast"]["observed_through"] == 166
            assert contract["reach_forecast"]["max_scale"] == 1.0
            assert actor.steering.jitter.adaptive
            with np.load(
                io.BytesIO(z.read(f"{TAG}/tape/inputs.npz")), allow_pickle=False
            ) as inputs:
                assert not {"states", "requested_rad", "applied_rad"}.intersection(
                    inputs
                )
                assert inputs["rate_hz"] == 30 and inputs["delivery_ticks"][-1] < 99
                requested, applied = replay_inputs(actor, inputs)
            assert requested.shape == applied.shape == (2300, 29)
            with np.load(
                io.BytesIO(z.read(f"{TAG}/tape/commands.npz")), allow_pickle=False
            ) as saved:
                np.testing.assert_allclose(
                    requested, saved["requested_rad"], atol=1e-9, rtol=0
                )
                np.testing.assert_allclose(
                    applied, saved["applied_rad"], atol=1e-9, rtol=0
                )


def test_frozen_controller_on_new_starts_and_camera_changes():
    tag = TAG + "-confirmation"
    record = json.loads((DOCS / f"{tag}.json").read_bytes())
    original = report()
    profiles = record["transfer"]
    config = record["settings"]
    assert config["manifest_sha256"] == original["manifest_sha256"]
    assert profiles["manifest_sha256"] == config["manifest_sha256"]
    seeds = {g["seed"] for g in config["groups"]}
    assert len(seeds) == 6 and profiles["settings"]["seed"] not in seeds
    assert not seeds.intersection(
        g["settings"]["seed"] for g in original["streams"]["groups"]
    )
    assert record["starts"] == len(seeds) * config["trials_per_group"] == 660
    total = sum(record["trials_by_mode"].values())
    previous, current = (record["results"][k] for k in ("previous", "current"))
    assert total == current["valid"] == current["stable"] == 1980
    assert previous["made"] == 1967 and current["made"] == 1976
    assert current["impact"] == current["saturated"] == 0
    misses = [r for r in record["exceptions"] if not r["after"]["made"]]
    assert len(misses) == total - current["made"]
    assert {r["shot"] for r in misses} == {"stream-0020", "stream-0042"}
    first = record["continuous_camera"]["60hz-12ms"]["stats"]["current"]
    assert first["made"] == first["trials"] == profiles["starts"] == 110
    paired = profiles["camera"]
    assert paired["changes"]["made"] == {"gained": 2, "lost": 1}
    assert paired["previous"]["impact"] == 1 and paired["current"]["impact"] == 0
    assert paired["current"]["made"] == 109
    archive = DOCS / "assets" / f"{tag}.zip"
    assert sha256(archive.read_bytes()).hexdigest() == record["viewer_archive_sha256"]
    with ZipFile(archive) as z:
        viewer = LocalLinks()
        viewer.feed(z.read(f"{tag}/index.html").decode())
        for url in viewer.targets:
            assert not url.scheme and f"{tag}/{url.path}" in z.namelist()
        for name, digest in record["viewers"].items():
            assert sha256(z.read(f"{tag}/{name}/index.html")).hexdigest() == digest
