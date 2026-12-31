"""Train the missing ends of the *same* 150 ms pickup on all three clocks.

The anchor supplies motor ticks, the replay supplies measured forces. Exclude
the entire challenge profiles before looking for failures or weak margins.
Keep earlier training cases by default. With --only-aligned, still check
all warm-start profiles for leakage, then fit only the anchored slots.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_grip_clock import FACTORS, SPAN, summarize
from g1_grip_challenge import profile, reserved
from g1_lift_storage import verify_samples
from g1_prepared_support import KIND, WINDOW
from mine_g1_prepared import measurements, merge, read

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def training_cases(
    previous, groups, data, blocked, keep, *, probes=(), only_aligned=False
):
    """For each reset train against one start at every integration rate."""
    if (
        type(keep) is not int
        or keep < 0
        or data.shape != (len(groups), 28)
        or any(profile(case) in blocked for case in previous)
        or len(set(map(profile, groups))) != len(groups)
    ):
        raise ValueError("Invalid training groups or reserved profile in warm start")
    allowed = np.array([profile(g) not in blocked for g in groups])
    allowed = np.broadcast_to(allowed[:, None], data.shape)
    candidates = np.flatnonzero(allowed)
    if not len(candidates):
        raise ValueError("No eligible training profiles")
    failed = (data["fixed_n"] <= THRESHOLD_N) & allowed
    chosen = failed.copy()
    # Keep the original weak set even when an exploratory update fixes it.
    # A probe may uncover different regressions on the same anchored clock.
    for sample in (data, *probes):
        if sample.shape != data.shape or not np.array_equal(
            sample["start_tick"], data["start_tick"]
        ):
            raise ValueError("Probe used a different reference start")
        chosen |= (sample["fixed_n"] <= THRESHOLD_N) & allowed
        for f in FACTORS:
            score = sample[f"fixed_n_{f}"].ravel()[candidates]
            weakest = np.argsort(score, kind="stable")[:keep]
            chosen.flat[candidates[weakest]] = True
    extra, clocks = [], {}
    for i, group in enumerate(groups):
        slots = np.flatnonzero(chosen[i]).tolist()
        if not slots:
            continue
        for j in slots:
            tick = int(data["start_tick"][i, j])
            if not WINDOW.start <= tick <= grip.LIFT.start - SPAN:
                raise ValueError("Reference clock exceeds the adjustable support")
            clocks[(*profile(group), j)] = tick
        extra.extend(dict(group, slots=slots, substeps=f) for f in FACTORS)
    if not extra:
        raise ValueError("No failed or additional pickup timings")
    cases = merge([] if only_aligned else previous, extra)
    count = 0
    for item in cases:
        ticks = [clocks.get((*profile(item), j)) for j in item["slots"]]
        valid = sum(t is not None for t in ticks)
        if valid:
            item["clock_ticks"] = ticks
            count += valid
    if count != len(clocks) * len(FACTORS):
        raise ValueError("Ambiguous profile, nominal flag or matched clock")
    return cases, dict(
        failed=int(failed.sum()),
        resets=len(clocks),
        aligned=count,
        excluded_profiles=int(sum(profile(g) in blocked for g in groups)),
    )


def read_clock(clock, anchor, identity):
    tag = file_sha256(clock / "run.json")
    run = read(clock)
    if (
        run["kind"] != "g1-grip-clock"
        or run["population"] != "training"
        or any(run[k] != v for k, v in identity.items())
        or run["mujoco"] != mj.__version__
        or run["steps"] != SPAN
        or run["dt_s"] != DT
        or run["threshold_n"] != THRESHOLD_N
        or run["tips"] != [f"{s}_{t}" for s in SIDES for t in SUPPORT]
    ):
        raise ValueError("Expected a matching three-clock grip audit")
    base = dict(
        identity, update_sha256=run.get("reference_sha256", run["update_sha256"])
    )
    ref, digest, original, groups, _ = measurements(anchor, base, through_rise=True)
    if (
        ref["kind"] != "g1-rise-screen"
        or ref["factor"] != 1
        or run["anchor_sha256"] != digest
        or groups != run["groups"]
        or run.get("supplement_sha256") != ref.get("supplement_sha256")
    ):
        raise ValueError("Different reference pickup clock or training profile")
    path = clock / "metrics.npy"
    verify_samples(path, run["metrics_sha256"])
    data = np.load(path, allow_pickle=False)
    if (
        data.shape != original.shape
        or not np.array_equal(original["share_tick"], data["start_tick"])
        or any(run[k] != v for k, v in summarize(data).items())
        or not np.array_equal(
            np.minimum.reduce([data[f"fixed_n_{f}"] for f in FACTORS]), data["fixed_n"]
        )
        or any(
            not np.isfinite(data[f"fixed_n_{f}"]).all()
            or np.any(data[f"fixed_n_{f}"] < 0)
            or np.any(data[f"best_n_{f}"] < data[f"fixed_n_{f}"])
            or not np.array_equal(
                data[f"interrupted_ms_{f}"] > 0, data[f"fixed_n_{f}"] <= THRESHOLD_N
            )
            for f in FACTORS
        )
    ):
        raise ValueError("Inconsistent tip force or shifted 150 ms clock")
    verify_samples(clock / "run.json", tag)
    return groups, data, tag, digest


def mine(
    study, clock, anchor, output, *, reserve, keep=16, probe=(), only_aligned=False
):
    update, support = study / "updates", study / "support"
    fit, training = read(update), read(support)
    if (
        fit["kind"] != KIND
        or "tail" in fit
        or fit["gain"] != 1
        or fit["support_run_sha256"] != file_sha256(support / "run.json")
        or training["kind"] != "g1-early-support"
        or training["pairs_sha256"] != fit["pairs_sha256"]
    ):
        raise ValueError("Need an unscaled early pickup with its training history")
    identity = dict(
        court_sha256=fit["court_sha256"],
        pairs_sha256=fit["pairs_sha256"],
        update_sha256=file_sha256(update / "run.json"),
    )
    blocked, reserved_digest = reserved(reserve, identity)
    groups, data, digest, original = read_clock(clock, anchor, identity)
    batches, sources = [], []
    for folder, report in probe:
        pulse = folder / "updates"
        fit_probe, history = read(pulse), read(folder / "support")
        if (
            any(
                fit_probe.get(k) != fit[k]
                for k in (
                    "kind",
                    "pairs_sha256",
                    "court_sha256",
                    "rise_run_sha256",
                    "gain",
                )
            )
            or "tail" in fit_probe
            or fit_probe["support_run_sha256"]
            != file_sha256(folder / "support/run.json")
            or history.get("warm_start_sha256") != fit["support_run_sha256"]
            or history.get("initial_gain") != 1
            or any(profile(c) in blocked for c in history["cases"])
        ):
            raise ValueError(
                "Need a probe from the same warm start without reserved cases"
            )
        trial = dict(identity, update_sha256=file_sha256(pulse / "run.json"))
        pg, sample, tag, ref = read_clock(report, anchor, trial)
        if pg != groups or ref != original:
            raise ValueError("Probe used different profiles or timing")
        batches.append(sample)
        sources.append(dict(clock_sha256=tag, update_sha256=trial["update_sha256"]))
    cases, counts = training_cases(
        training["cases"],
        groups,
        data,
        blocked,
        keep,
        probes=batches,
        only_aligned=only_aligned,
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", cases)
    write_json(
        output / "run.json",
        dict(
            kind="g1-clock-cases",
            population="training",
            **identity,
            **counts,
            **(dict(probes=sources) if sources else {}),
            **(dict(only_aligned=True) if only_aligned else {}),
            keep=keep,
            clock_sha256=digest,
            reference_screen_sha256=original,
            warm_start_sha256=fit["support_run_sha256"],
            reserved_sha256=reserved_digest,
            reserved_profiles=len(blocked),
            profiles=len(cases),
            shots=sum(len(c["slots"]) for c in cases),
            selection_sha256=file_sha256(output / "selection.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "clock", "anchor", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reserve", type=Path, required=True)
    parser.add_argument("--keep", type=int, default=16)
    parser.add_argument(
        "--only-aligned",
        action="store_true",
        help="Use only resets with a common grip interval at all three rates",
    )
    parser.add_argument(
        "--probe",
        type=Path,
        nargs=2,
        action="append",
        default=[],
        metavar=("STUDY", "CLOCK"),
        help="Include weak resets exposed by a pilot from this same warm start",
    )
    mine(**vars(parser.parse_args()))
