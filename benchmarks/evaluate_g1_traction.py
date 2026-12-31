"""Compare actual launch pulses on every untouched nominal lift in a split.

The reported landing error describes free flight. No hoop or net is present
during this diagnostic. Use separate arena sweeps to measure made shots.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from audit_g1_traction import restore
from fit_g1_traction import load
from g1_ball_trials import verify_samples
from g1_traction import FIELDS, RELEASE_FIELDS, probe, release_cases, summarize

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def revisions(model, initial, pulses, final, calibrated=None):
    record = json.loads((pulses / "run.json").read_bytes())
    first = read_policy(model, initial).requires_grad_(False)
    if first.source_sha256 != record["initial_sha256"]:
        raise ValueError("Expected the same pre-training policy")
    actors, names = [first], ["initial"]
    index = 0
    for stage in record["stages"]:
        index += len(stage["history"])
        actor = deepcopy(first)
        restore(actor, pulses, index, record["pulse_sha256"])
        actors.append(actor)
        names.append(f"step_{index}")
    for a, b in zip(actors[-1].parameters(), final.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if calibrated:
        meta = json.loads((calibrated / "run.json").read_bytes())
        if (
            meta["kind"] != "g1-nominal-inverse"
            or meta["initial_sha256"] != final.source_sha256
            or meta["traction_sha256"] != file_sha256(pulses / "run.json")
            or meta["pairs_sha256"] != record["pairs_sha256"]
        ):
            raise ValueError("The calibrated aim belongs to a different release")
        calibrated_actor = read_policy(model, calibrated).requires_grad_(False)
        if calibrated_actor.source_sha256 != meta["checkpoint_sha256"]:
            raise ValueError("The calibrated checkpoint has changed")
        actors.append(calibrated_actor)
        names.append("recalibrated")
    return names, actors


def paired_changes(values, names, lag):
    """Separate recovered and newly weak launches on exactly matched resets."""
    if (
        values.ndim != 4
        or not lag.size
        or lag.shape != values.shape[1:3]
        or values.shape[-1] != len(FIELDS)
        or len(names) != len(values)
        or len(set(names)) != len(names)
        or len(values) < 2
        or not np.isfinite(values).all()
        or not np.isin(lag, np.arange(11)).all()
    ):
        raise ValueError("Invalid matched launch measurements")
    travel = FIELDS.index("push_mm")

    def change(a, b):
        def deficits(limit):
            before = (a[:, :2] <= limit).any(1)
            after = (b[:, :2] <= limit).any(1)
            return dict(
                resolved=int((before & ~after).sum()),
                introduced=int((~before & after).sum()),
                persistent=int((before & after).sum()),
                index=int((b[:, 0] <= limit).sum()),
                middle=int((b[:, 1] <= limit).sum()),
            )

        delta = b[:, travel] - a[:, travel]
        return dict(
            launches=len(delta),
            weak=deficits(THRESHOLD_N),
            half=deficits(0.5),
            travel_delta_mm=dict(
                mean=float(delta.mean()),
                min=float(delta.min()),
                max=float(delta.max()),
                reduced=int((delta < 0).sum()),
            ),
        )

    first = values[0]
    return {
        key: dict(
            overall=change(
                first.reshape(-1, len(FIELDS)), cur.reshape(-1, len(FIELDS))
            ),
            by_delay_ms={
                str(int(round(1000 * DT * t))): change(first[lag == t], cur[lag == t])
                for t in np.unique(lag)
            },
        )
        for key, cur in zip(names[1:], values[1:], strict=True)
    }


def events(values, first):
    """Keep the largest initial and final pressure deficits and a typical case."""
    pre, post = values[0], values[-1]
    index, middle = 0, 1
    travel = FIELDS.index("push_mm")
    nearest = abs(post[..., travel] - np.median(post[..., travel]))
    changes = post[..., travel] - pre[..., travel]
    cases = (
        ("initial_index", pre[..., index]),
        ("initial_middle", pre[..., middle]),
        ("median_path", nearest),
        ("increased_sliding", -changes),
        ("final_pressure", post[..., :2].min(2)),
    )
    out = {}
    for name, signal in cases:
        i, j = np.unravel_index(signal.argmin(), signal.shape)
        out[name] = dict(profile=int(i) + first, slot=int(j))
    return out


def validated_release(folder, info, values):
    """Rejoin extra guide and compression fields, verifying their policy order."""
    file = folder / "release.npy"
    fields = RELEASE_FIELDS[len(FIELDS) :]
    if (
        info.get("release_fields") != list(fields)
        or not file.is_file()
        or info.get("release_sha256") != file_sha256(file)
    ):
        raise ValueError("Missing or changed capsule release measurements")
    extra = np.load(file, allow_pickle=False)
    if extra.shape != (*values.shape[:-1], len(fields)) or not np.isfinite(extra).all():
        raise ValueError("Expected complete capsule release measurements")
    combined = np.concatenate((values, extra), axis=-1)
    expected = {
        name: summarize(a) for name, a in zip(info["order"], combined, strict=True)
    }
    if info.get("release_summary") != expected:
        raise ValueError("Capsule release summaries disagree with the measurements")
    return combined


def validated_launches(
    folder, *, order, shape, first, paired, initial, fit, aim=None, lag=None
):
    """Verify previous matched replays before appending a new aim or filming."""
    info = json.loads((folder / "run.json").read_bytes())
    values = folder / "launches.npy"
    if (
        info["kind"] != "g1-traction-validation"
        or info["traction_sha256"] != fit
        or info["paired_sha256"] != paired
        or info["launches_sha256"] != file_sha256(values)
        or info["initial_sha256"] != initial
        or info["calibrated_sha256"] != aim
        or info["first_profile"] != first
        or info["fields"] != list(FIELDS)
        or info["order"] != order
    ):
        raise ValueError("Unexpected validation launches or checkpoint order")
    results = np.load(values, allow_pickle=False)
    if (
        results.shape != (len(order), *shape, len(FIELDS))
        or not np.isfinite(results).all()
        or info["examples"] != events(results, first)
        or (
            "changes" in info
            and (lag is None or info["changes"] != paired_changes(results, order, lag))
        )
        or info["stats"]
        != {k: summarize(v) for k, v in zip(order, results, strict=True)}
    ):
        raise ValueError("Expected matched and complete validation launches")
    return results, info


@torch.no_grad()
def evaluate(
    source, initial, trials, pulses, output, workers=1, calibrated=None, previous=None
):
    torch.set_num_threads(1)
    model, final, data, meta = load(source, pulses, trials, tuned=True)
    first = meta["training_profiles"]
    names, actors = revisions(model, initial, pulses, final, calibrated)
    if output.exists():
        raise FileExistsError(output)
    lag = data["lag"][first:].copy()
    release = "transfer_run_sha256" in meta
    if release and previous:
        raise ValueError("Capsule validation requires all guide-force measurements")
    tested = actors
    if previous:
        if not calibrated:
            raise ValueError("Specify a new calibrated aim when reusing validation")
        prior, _ = validated_launches(
            previous,
            order=names[:-1],
            shape=(len(data) - first, data.shape[1]),
            first=first,
            paired=meta["pairs_sha256"],
            initial=actors[0].source_sha256,
            fit=file_sha256(pulses / "run.json"),
            lag=lag,
        )
        tested = actors[-1:]
    records = []
    for start in range(first, len(data), 64):
        stop = min(start + 64, len(data))
        rows = probe(source, tested, data, range(start, stop), workers, release=release)
        records.append(rows)
        print("validation", stop - first, len(data) - first, flush=True)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    values = np.concatenate(records, axis=1)
    if previous:
        values = np.concatenate((prior, values), axis=0)
    output.mkdir(parents=True, exist_ok=False)
    guide = {}
    if release:
        extra = output / "release.npy"
        np.save(extra, values[..., len(FIELDS) :], allow_pickle=False)
        guide = dict(
            release_examples=release_cases(values, first) if calibrated else None,
            release_sha256=file_sha256(extra),
            release_fields=RELEASE_FIELDS[len(FIELDS) :],
            release_summary={
                k: summarize(v) for k, v in zip(names, values, strict=True)
            },
        )
        values = values[..., : len(FIELDS)]
    path = output / "launches.npy"
    np.save(path, values, allow_pickle=False)
    stats = {name: summarize(a) for name, a in zip(names, values, strict=True)}
    write_json(
        output / "run.json",
        dict(
            kind="g1-traction-validation",
            paired_sha256=meta["pairs_sha256"],
            initial_sha256=actors[0].source_sha256,
            traction_sha256=file_sha256(pulses / "run.json"),
            calibrated_sha256=actors[-1].source_sha256 if calibrated else None,
            launches_sha256=file_sha256(path),
            first_profile=first,
            fields=FIELDS,
            **guide,
            order=names,
            stats=stats,
            changes=paired_changes(values, names, lag),
            examples=events(values, first),
        ),
    )
    for name, result in stats.items():
        print(name, result["weak_count"], result["values"]["push_mm"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "initial", "trials", "pulses", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--calibrated", type=Path)
    parser.add_argument(
        "--previous", type=Path, help="Verified pre-calibration evaluation to extend"
    )
    parser.add_argument("--workers", type=int, default=1)
    evaluate(**vars(parser.parse_args()))
