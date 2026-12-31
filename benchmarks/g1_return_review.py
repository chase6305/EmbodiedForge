"""Cross-check supplemental G1 replay reports against both frozen policies."""

import json

import audit_g1_substeps as sub
import numpy as np
from evaluate_g1_arm_return import sample
from g1_arm_return_samples import summary
from g1_ball_trials import SHOTS
from g1_palm_review import read, verified

from embodiedforge.basketball.arm_return import START
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.scene import DT


def settling(folder, selection, files):
    report = read(folder / "run.json")
    verified(selection, report["selection_sha256"])
    verified(folder / "metrics.npz", report["metrics_sha256"])
    config = read(selection)
    groups = sample(config, report["divisor"], report["seed"])
    if (
        report["kind"] != "g1-arm-return-pairs"
        or report["split"] != config["split"]
        or report["groups"] != groups
        or report["return_files"] != files
        or report["dt"] != DT
        or report["hold_ticks"] != HOLD_STEPS
        or report["start_tick"] != START
        or report["slots"] != SHOTS
        or report["window_poses"] != 261
        or not report["local_court"]
        or read(folder / "selection.json")
        != {k: v for k, v in report.items() if k not in ("total", "metrics_sha256")}
    ):
        raise ValueError("Mismatched settling evaluation")
    shape = (sum(map(len, groups.values())), SHOTS)
    with np.load(folder / "metrics.npz", allow_pickle=False) as z:
        for name in ("raised", "return"):
            prefix = name + "_"
            values = {k[len(prefix) :]: z[k] for k in z if k.startswith(prefix)}
            if any(
                v.shape != shape or not np.isfinite(v).all() for v in values.values()
            ):
                raise ValueError("Missing or invalid reset measurements")
            for key in ("rest_speed_m_s", "rest_rate_rad_s"):
                if np.any(values["exact_" + key] > values[key]):
                    raise ValueError("Settling window exceeds training envelope")
            if summary(values) != report["total"][name]:
                raise ValueError("Incorrect settling totals")
    return report["total"]


def substeps(folder, files):
    report = read(folder / "run.json")
    source = folder / "shots.jsonl"
    verified(source, report["shots_sha256"])
    if (
        report["kind"] != "g1-integration-substeps"
        or report["sample"] != "nominal"
        or report["policy_sha256"] != files["policy.onnx"]
        or report["recovery_sha256"] != files["recovery.npz"]
        or report["court_sha256"] != files["court.xml"]
        or report["control_dt_s"] != DT
        or report["court"] != "original"
    ):
        raise ValueError("Wrong deployment in solver audit")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    nominal = list(sub.sample(0, 0, False))
    if [r["trial"] for r in rows] != nominal or [r["index"] for r in rows] != list(
        range(len(nominal))
    ):
        raise ValueError("Expected each standard pose exactly once")
    results = {
        str(k): dict(dt_s=DT / k, **sub.summarize([r["factors"][str(k)] for r in rows]))
        for k in sub.FACTORS
    }
    if report["factors"] != results:
        raise ValueError("Incorrect substep summary")
    return results


def paired(folder, base):
    report = read(folder / "run.json")
    verified(folder / "baseline.json", report["before"]["sha256"])
    verified(base / "validation/run.json", report["after"]["sha256"])
    a = read(folder / "baseline.json")
    b = read(base / "validation/run.json")
    total = report["total"]
    if (
        report["kind"] != "g1-contact-pairs"
        or report["split"] != "validation"
        or report["dt"] != DT
        or a["groups"] != b["groups"]
        or a["policy"] != read(base / "calibration.json")["base_policy"]
        or a["policy"] != report["before"]["policy"]
        or b["policy"] != report["after"]["policy"]
        or not a["total"]["shots"] == b["total"]["shots"] == total["shots"]
        or total["fixed"] + total["failed_both"] != a["total"]["any_failure"]
        or total["regressed"] + total["failed_both"] != b["total"]["any_failure"]
        or total["shots"] - len(report["cases"]) != total["passed_both"]
        or any(
            sum(v[k] for v in report["groups"].values()) != count
            for k, count in total.items()
        )
    ):
        raise ValueError("Incorrect pairing of the two throw policies")
    return total
