"""Regenerate selected paired stream trials and export the measured sensor tapes.

The viewer shows the entire 4.6 s trajectory including any rebound. An
optional second bundle is evaluated on the same disturbances. The two
original feedback paths must reproduce their recorded scores and metrics.
Supply --comparison-audit to check the second policy's scores as well.
"""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
from audit_g1_stream import RANGE, YAW_BAND, plant_model, plant_world, stream
from inspect_g1_stream import read_audit
from review_g1_3d import encode_track, publish

from embodiedforge.basketball.camera import CameraProfile
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.tape import replay_inputs, sensor_inputs
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def _trials(trials, manifest, rate, *, second_rate=None):
    """Read each audit once. Preserve the order of the requested views."""
    if second_rate == rate:
        raise ValueError("Choose two distinct camera rates")
    rates = (rate,) if second_rate is None else (rate, second_rate)
    order = [(Path(p), int(i)) for p, i in trials]
    groups = {}
    for path, index in order:
        groups.setdefault(path, {})[f"stream-{index:04d}"] = {}
    selected = {}
    for path, by_name in groups.items():
        meta, modes, rows = read_audit(
            path, manifest, lambda r, names=by_name: r if r["name"] in names else None
        )
        if not rows or any(f"{hz}hz" not in modes for hz in rates):
            raise ValueError(f"Trial index or rate unavailable in {path}")
        for row in rows:
            by_name[row["name"]][row["feedback"]] = row
        # The first stream audits used a fixed 60 Hz camera with a 12 ms queue.
        latency = meta.setdefault("camera_latency_ticks", 6)
        phases = {}
        for hz in rates:
            count = ceil(CameraProfile.from_hz(hz, latency=latency).period)
            phases[f"{hz}hz"] = np.random.default_rng(meta["seed"]).integers(
                count, size=meta["trials"]
            )
        for name, pair in by_name.items():
            if not pair:
                raise ValueError(f"Trial index or rate unavailable in {path}")
            index = int(name.removeprefix("stream-"))
            if any(
                pair[mode]["phase_ticks"] != phase[index]
                for mode, phase in phases.items()
            ):
                raise ValueError("Camera phase does not match audit seed")
            selected[path, index] = index, meta, pair
    return [selected[key] for key in order]


def _paired_trials(inputs, directories, identity, rate, *, camera=False):
    """Require matching disturbances, independently of the two policy scores."""
    if len(directories) == 1:
        directories = directories * len(inputs)
    if len(directories) != len(inputs):
        raise ValueError("Supply one comparison audit or one per selected trial")
    requests = [(p, t[0]) for p, t in zip(directories, inputs, strict=True)]
    paired = _trials(requests, identity, rate)
    for (_, meta, rows), (_, other, records) in zip(inputs, paired, strict=True):
        if camera:
            for key in (
                "camera_sigma_mm",
                "camera_latency_ticks",
                "camera_loss_probability",
                "camera_cut_tick",
            ):
                if meta.get(key) != other.get(key):
                    raise ValueError(f"Comparison camera differs at {key}")
            if rows[f"{rate}hz"]["phase_ticks"] != records[f"{rate}hz"]["phase_ticks"]:
                raise ValueError("Comparison camera phase differs")
        for key, default in (("plant", "derated"), ("placement_scale", 1.0)):
            if other.get(key, default) != meta.get(key, default):
                raise ValueError(f"Comparison trial differs at {key}")
        for key in (
            "seed",
            "world_sha256",
            "encoder_sigma_mrad",
            "encoder_bias_std_mrad",
            "return_test",
        ):
            if other[key] != meta[key]:
                raise ValueError(f"Comparison trial differs at {key}")
        for key in (
            "distance",
            "angle",
            "aim_error",
            "range_error_m",
            "bearing_error_deg",
            "offset_m",
            "delay_ticks",
        ):
            if records["joints"][key] != rows["joints"][key]:
                raise ValueError(f"Comparison trial differs at {key}")
    return paired


def _check_row(row, measured):
    """Allow roundoff in continuous measurements. Preserve all discrete events."""

    def match(a, b):
        if isinstance(a, dict):
            return (
                isinstance(b, dict)
                and a.keys() == b.keys()
                and all(match(a[k], b[k]) for k in a)
            )
        if isinstance(a, list):
            return (
                isinstance(b, list)
                and len(a) == len(b)
                and all(match(i, j) for i, j in zip(a, b, strict=True))
            )
        if isinstance(a, float):
            return isinstance(b, float) and abs(a - b) <= 1e-8
        return type(a) is type(b) and a == b

    for key, value in row.items():
        if key != "feedback" and (
            key not in measured or not match(value, measured[key])
        ):
            raise ValueError(f"Regenerated trial differs at {key}")


def _simulate(actor, model, meta, index, row, rate, verify):
    camera = None
    if rate:
        profile = CameraProfile.from_hz(
            rate,
            latency=meta["camera_latency_ticks"],
            phase=row["phase_ticks"],
            bias_mm=0.3,
        )
        camera = actor.camera_filter(profile)
    trace = {}
    result = stream(
        model,
        actor,
        camera,
        meta["seed"],
        index,
        row["delay_ticks"],
        settle=True,
        sensor_noise=(meta["encoder_sigma_mrad"], meta["camera_sigma_mm"]),
        yaw_band=meta.get("yaw_band_deg", YAW_BAND),
        distance_band=meta.get("distance_band_m", RANGE),
        yaw_sign=meta.get("yaw_sign", "both"),
        camera_loss=meta.get("camera_loss_probability", 0.0) if rate else 0.0,
        camera_cut=meta.get("camera_cut_tick") if rate else None,
        placement_scale=meta.get("placement_scale", 1.0),
        trace=trace,
    )
    if verify:
        _check_row(row, result)
    spot = trace.pop("spot")
    scored = trace.pop("result")
    trace.update(
        initial_offset_m=np.asarray(result["offset_m"]),
        applied_rad=scored.commands,
        states=scored.states,
        hand_loads_n=scored.hand_loads_n,
        foot_loads_n=scored.foot_loads_n,
        arm_gaps_m=scored.arm_gaps_m,
        capture_ticks=trace["delivery_ticks"]
        - (meta["camera_latency_ticks"] if rate else 0),
        delay_ticks=row["delay_ticks"],
        dt=DT,
    )
    if scored.net is not None:
        trace["net_m"] = scored.net
    return spot, scored, trace, result


def _model(actor, meta):
    court = meta["court"]
    plant = meta.get("plant", "derated")
    if plant_world(actor, court, plant) != meta["world_sha256"]:
        raise ValueError("Use the same court as the stream audit")
    return plant_model(actor, court, plant)


def _camera_events(policy, tape, result, rate, meta):
    """Keep the received packet clock separate from the planned camera cut."""
    profile = CameraProfile.from_hz(
        rate,
        phase=result["phase_ticks"],
        latency=meta["camera_latency_ticks"],
        bias_mm=0.3,
    )
    planned = policy.camera_filter(profile).late.ticks + profile.latency
    received = tape["delivery_ticks"]
    missing = np.setdiff1d(planned, received)
    first = int(missing[0]) if len(missing) else None
    if (
        len(received) != result["received"]
        or len(missing) != result.get("missing_camera_packets", 0)
        or first != result.get("encoder_fallback_tick")
        or not np.array_equal(np.intersect1d(planned, received), received)
    ):
        raise ValueError("Packet times disagree with the recorded camera switch")
    return dict(
        rate=rate,
        latency=profile.latency,
        received=received.tolist(),
        missing=missing.tolist(),
        cut=meta.get("camera_cut_tick"),
        fallback=first,
    )


def export(
    bundle,
    trials,
    output,
    notices,
    *,
    rate=60,
    second_rate=None,
    comparison=None,
    comparison_audit=None,
    comparison_camera=False,
    source=None,
    label="",
    comparison_label="对照",
):
    manifest = file_sha256(bundle / "manifest.json")
    inputs = _trials(trials, manifest, rate, second_rate=second_rate)
    if not inputs or len({m["world_sha256"] for _, m, _ in inputs}) != 1:
        raise ValueError("Use one or more paired trials on the same court")
    conditions = []
    for _, meta, _ in inputs:
        cut = meta.get("camera_cut_tick")
        loss = meta.get("camera_loss_probability", 0.0)
        parts = []
        if loss:
            parts.append(f"丢包 {loss:.0%}")
        if cut is not None:
            parts.append(f"{round(1000 * DT * cut)} ms 断流")
        conditions.append(" · ".join(parts) or "正常收帧")
    if (comparison_audit or comparison_camera) and comparison is None:
        raise ValueError("Comparison audits require a comparison policy")
    actor = Deployment(bundle)
    pending = [
        (f"{label} 纯关节".strip(), actor, None, manifest, inputs, True),
        (f"{label} {rate} Hz 相机".strip(), actor, rate, manifest, inputs, True),
    ]
    if second_rate is not None:
        pending.append(
            (
                f"{label} {second_rate} Hz 相机".strip(),
                actor,
                second_rate,
                manifest,
                inputs,
                True,
            )
        )
    if comparison is not None:
        identity = file_sha256(comparison / "manifest.json")
        other = (
            _paired_trials(
                inputs, comparison_audit, identity, rate, camera=comparison_camera
            )
            if comparison_audit
            else inputs
        )
        mode = f"{rate} Hz 相机" if comparison_camera else "纯关节"
        pending.append(
            (
                f"{comparison_label} {mode}".strip(),
                Deployment(comparison),
                rate if comparison_camera else None,
                identity,
                other,
                bool(comparison_audit),
            )
        )
    return _write_tracks(output, notices, source, pending, conditions)


def _write_tracks(output, notices, source, pending, conditions):
    """Resimulate each policy and verify its saved observations before publishing."""
    meta0 = pending[0][4][0][1]
    output.mkdir(parents=True, exist_ok=False)
    tracks = []
    for rank, (label, policy, camera, identity, batch, verify) in enumerate(pending):
        model = _model(policy, batch[0][1])
        spots, checks, records, paths, events = [], [], [], [], []
        for number, (index, meta, rows) in enumerate(batch):
            if meta.get("plant", "derated") != meta0.get("plant", "derated"):
                raise ValueError("Select trials from the same physical test conditions")
            row = rows[f"{camera}hz" if camera else "joints"]
            spot, scored, tape, metrics = _simulate(
                policy, model, meta, index, row, camera, verify
            )
            events.append(
                _camera_events(policy, tape, metrics, camera, meta) if camera else None
            )
            name = f"trial-{number + 1:02d}-{rank}.npz"
            inputs_name = f"inputs-{number + 1:02d}-{rank}.npz"
            sensors = sensor_inputs(
                tape,
                camera,
                row["phase_ticks"],
                meta["camera_latency_ticks"],
                meta.get("camera_loss_probability", 0.0) > 0
                or meta.get("camera_cut_tick") is not None,
            )
            np.savez_compressed(output / inputs_name, **sensors)
            with np.load(output / inputs_name, allow_pickle=False) as archive:
                requests, queued = replay_inputs(policy, archive)
            np.testing.assert_allclose(
                requests, tape["requested_rad"], atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(queued, tape["applied_rad"], atol=1e-10, rtol=0)
            np.savez_compressed(output / name, **tape)
            paths.append(
                dict(
                    file=name,
                    sha256=file_sha256(output / name),
                    inputs=inputs_name,
                    inputs_sha256=file_sha256(output / inputs_name),
                    seed=meta["seed"],
                    index=index,
                    source=meta["shots_sha256"],
                    feedback=row["feedback"],
                    metrics=metrics,
                )
            )
            spots.append(spot)
            checks.append(scored)
            records.append(metrics)
        record = output / f"track-{rank}.json"
        write_json(
            record,
            dict(
                manifest_sha256=identity,
                label=label,
                verified_audit=verify,
                trials=paths,
            ),
        )
        track = encode_track(
            label,
            file_sha256(record),
            spots,
            checks,
            state_error=max(r["max_state_delta"] for r in records),
            net_error=max(r["max_net_delta_m"] or 0 for r in records),
        )
        track["file"] = record.name
        for view, item, sensor, condition in zip(
            track["shots"], paths, events, conditions, strict=True
        ):
            result = item["metrics"]
            view.update(
                name=f"#{item['index']:04d}",
                condition=condition if len(set(conditions)) > 1 else None,
                seed=item["seed"],
                delay=round(1000 * DT * result["delay_ticks"]),
                stable=result["stable_return"],
                spinGate=result.get("spin_gate"),
                jitterPhase=result.get("jitter_phase"),
                fallbackRoll=result.get("fallback_roll"),
                radius=result["free_radial_cm"],
                tape=item["inputs"],
                sensor=sensor,
            )
        tracks.append(track)
    return publish(
        output,
        notices,
        source,
        tracks,
        meta0["court"],
        bool(model.nflex),
        STEPS + HOLD_STEPS + 1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--trial",
        dest="trials",
        nargs=2,
        action="append",
        required=True,
        metavar=("AUDIT", "INDEX"),
        help="audit folder and zero-based trial index",
    )
    parser.add_argument("--rate", type=int, default=60)
    parser.add_argument(
        "--second-rate",
        type=int,
        help="show another audited camera rate on the same trials",
    )
    parser.add_argument(
        "--label", default="", help="short display name of the audited bundle"
    )
    parser.add_argument(
        "--comparison-label",
        default="对照",
        help="short display name of the added policy",
    )
    parser.add_argument(
        "--comparison",
        type=Path,
        help="also run another bundle (joint-only by default)",
    )
    parser.add_argument(
        "--comparison-camera",
        action="store_true",
        help="run the comparison with the same camera timing, dropout and noise",
    )
    parser.add_argument(
        "--comparison-audit",
        action="append",
        type=Path,
        help="verify against a paired audit of the comparison policy, in --trial order",
    )
    parser.add_argument("--notices", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(export(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
