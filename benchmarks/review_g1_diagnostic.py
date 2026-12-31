"""Check late baskets without changing the 1.9 s score of a paired diagnostic.

Supply the report from compare_g1_near.py and its original selection. For
every recorded miss, rerun that controller and check the entire first flight
up to the first ground contact. Optionally publish selected pairs as 3D
replays using the same inputs, state and sensor checks as the stream viewer.
"""

import argparse
import json
from pathlib import Path

from audit_g1_stream import Deployment, plant_world
from review_g1_3d import late_tick
from review_g1_trial import DT, STEPS, _model, _simulate, _write_tracks

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def _inputs(bundle, previous, cases, report):
    data = json.loads(report.read_bytes())
    selection = json.loads(cases.read_bytes())
    if (
        data["cases_sha256"] != file_sha256(cases)
        or data["manifest_sha256"] != file_sha256(bundle / "manifest.json")
        or data["previous_sha256"] != file_sha256(previous / "manifest.json")
        or data["previous_sha256"] != selection["selection_parent"]
        or data["court"] != "arena"
        or data["selected"] != len(selection["cases"])
        or [p["settings"] for p in data["cases"]] != selection["cases"]
    ):
        raise ValueError("Mismatched diagnostic, selection or bundles")
    return data, selection


def _trial(pair, selection, policy, source, key):
    cfg = pair["settings"]
    rate = cfg["camera_hz"] or None
    mode = f"{rate}hz" if rate else "joints"
    plant = cfg["plant"]
    metadata = dict(
        seed=cfg["seed"],
        plant=plant,
        court="arena",
        world_sha256=plant_world(policy, "arena", plant),
        distance_band_m=cfg.get("distance_band_m", selection["distance_band_m"]),
        yaw_band_deg=cfg.get("yaw_band_deg", selection["yaw_band_deg"]),
        yaw_sign=cfg.get("yaw_sign", "both"),
        encoder_sigma_mrad=cfg["encoder_mrad"],
        camera_sigma_mm=cfg["camera_mm"],
        camera_latency_ticks=cfg["latency_ticks"],
        camera_loss_probability=cfg["loss"],
        camera_cut_tick=cfg["cut_tick"],
        shots_sha256=source,
    )
    row = pair[key]
    if row["delay_ticks"] != cfg["delay_ticks"] or (
        rate and row["phase_ticks"] != cfg["phase_ticks"]
    ):
        raise ValueError("Recorded timing differs from the case")
    return cfg["index"], metadata, {mode: dict(row, feedback=mode)}


def review(
    bundle, previous, cases, report, output, *, indices=(), notices=None, source=None
):
    data, selection = _inputs(bundle, previous, cases, report)
    if len(set(indices)) != len(indices) or any(
        not 0 <= i < data["selected"] for i in indices
    ):
        raise ValueError("Choose distinct, zero-based report indices")
    selected = [data["cases"][i]["settings"] for i in indices]
    if selected and (
        not notices or len({(s["plant"], s["camera_hz"]) for s in selected}) != 1
    ):
        raise ValueError("Supply notices and select one drive, ball and camera mode")
    if output.exists():
        raise FileExistsError(output)
    digest = file_sha256(report)
    result = dict(
        report_sha256=digest,
        cutoff_s=STEPS * DT,
        simulation_only=True,
        selected=data["selected"],
        viewer_indices=list(indices),
    )
    pending = []
    for key, path, label in (
        ("current", bundle, "新版"),
        ("previous", previous, "对照"),
    ):
        policy = Deployment(path)
        models = {}
        missed = []
        for i, pair in enumerate(data["cases"]):
            if pair[key]["made"]:
                continue
            index, meta, rows = _trial(pair, selection, policy, digest, key)
            plant = meta["plant"]
            if plant not in models:
                models[plant] = _model(policy, meta)
            row = next(iter(rows.values()))
            _, scored, _, actual = _simulate(
                policy,
                models[plant],
                meta,
                index,
                row,
                pair["settings"]["camera_hz"] or None,
                True,
            )
            tick = late_tick(scored.states[:, 36:39], round(actual["release_s"] / DT))
            missed.append(dict(pair=i, index=index, seed=meta["seed"], late_tick=tick))
        made = data["selected"] - len(missed)
        if made != data[key]["made"]:
            raise ValueError("Inconsistent make count")
        result[key] = dict(
            made=made,
            late=sum(r["late_tick"] is not None for r in missed),
            misses=missed,
        )
        if selected:
            rate = selected[0]["camera_hz"] or None
            mode = f"{rate} Hz 相机" if rate else "纯关节"
            trials = [
                _trial(data["cases"][i], selection, policy, digest, key)
                for i in indices
            ]
            pending.append(
                (
                    f"{label} {mode}",
                    policy,
                    rate,
                    file_sha256(path / "manifest.json"),
                    trials,
                    True,
                )
            )
    if selected:
        _write_tracks(output, notices, source, pending, [""] * len(selected))
    else:
        output.mkdir(parents=True, exist_ok=False)
    write_json(output / "timing.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bundle", "previous", "cases", "report", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", default=())
    parser.add_argument("--notices", type=Path)
    parser.add_argument("--source", type=Path)
    summary = review(**vars(parser.parse_args()))
    for variant in ("previous", "current"):
        row = summary[variant]
        print(variant, row["made"], "in time", row["late"], "late")
