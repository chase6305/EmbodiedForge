"""Compare native fingertip force peaks, time averages and scalar integrals.

Use the four training clocks in the two frozen, unperturbed arena archives.
The positive normal load is a scalar at each contact, not a world-space
force component. Zero-load periods stay in each fixed-duration window.
"""

import argparse
import json
from pathlib import Path

import audit_g1_fine_arena as arena
import numpy as np

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIDES = tuple(arena.court.SIDES)
TIPS = tuple(arena.court.TIPS)
CLOCKS = ("q0_s4", "q3_s4", "q0_s2", "q3_s2")
NAMES = [f"{side}_{tip}" for side in SIDES for tip in TIPS]


def loads(points, step_ms, length):
    """Reconstruct a dense clock without joining disjoint contact intervals."""
    if step_ms not in (0.5, 1.0) or length < 30 / step_ms:
        raise ValueError("Expected a fine clock of at least 30 ms")
    arena.contact_gaps(points, {})
    ticks = points[:, 0] / step_ms
    if (ticks != np.floor(ticks)).any() or ticks.min() < 0 or ticks.max() >= length:
        raise ValueError("Contact outside the requested clock")
    ids = (ticks.astype(int), points[:, 1].astype(int), points[:, 2].astype(int))
    values = np.zeros((length, len(SIDES), len(TIPS)))
    values[ids] = points[:, 3]
    if np.count_nonzero(values) != len(points):
        raise ValueError("Repeated contact on the same fingertip and tick")
    return values.reshape(length, -1)


def measures(values, step_ms):
    prefix = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    results = dict(
        peak_n=values.max(axis=0),
        active_ms=np.count_nonzero(values, axis=0) * step_ms,
        normal_integral_ns=prefix[-1] * step_ms / 1000,
    )
    for ms in (10, 30):
        width = round(ms / step_ms)
        results[f"max_{ms}ms_n"] = (prefix[width:] - prefix[:-width]).max(
            axis=0
        ) / width
    return {
        name: {key: float(series[i]) for key, series in results.items()}
        for i, name in enumerate(NAMES)
    }


def compare(pairs):
    summary = {}
    for tip in NAMES:
        per_tip = {}
        for key in pairs[0]["before"][tip]:
            pre, post = np.array(
                [
                    [s[version][tip][key] for s in pairs]
                    for version in ("before", "after")
                ]
            )
            per_tip[key] = dict(
                mean=[float(pre.mean()), float(post.mean())],
                peak=[float(pre.max()), float(post.max())],
                increased=int((post > pre).sum()),
                decreased=int((post < pre).sum()),
            )
        summary[tip] = per_tip
    return summary


def evaluate(before, after):
    data = {}
    sources = {}
    for tag, folder in (("before", before), ("after", after)):
        path = folder / "run.json"
        report = json.loads(path.read_bytes())
        arena.fingerprints(report)
        data[tag] = report
        sources[tag] = dict(frozen=report["frozen"], recording=file_sha256(path))
    if data["before"]["source"]["court.xml"] != data["after"]["source"]["court.xml"]:
        raise ValueError("Changed court between controllers")
    pairs = []
    for key in CLOCKS:
        a, b = (data[tag]["records"][key] for tag in ("before", "after"))
        for root, entry in ((before, a), (after, b)):
            arena.verify_patches(root, entry)
        step = a["integration_us"] / 1000
        length = round(arena.STEPS * arena.DT * 1000 / step)
        with (
            np.load(before / a["patches"]["file"], allow_pickle=False) as x,
            np.load(after / b["patches"]["file"], allow_pickle=False) as y,
        ):
            for i, (old, new) in enumerate(zip(a["shots"], b["shots"], strict=True)):
                if old["trial"] != new["trial"]:
                    raise ValueError("Changed initial conditions between versions")
                pair = dict(clock=key, spot=old["trial"]["spot"]["name"])
                for tag, archive, item in (("before", x, old), ("after", y, new)):
                    values = loads(archive[str(i)], step, length)
                    if values.max() > item["shot"]["peak_digit_n"] + 1e-9:
                        raise ValueError("Finger peak below its distal load")
                    pair[tag] = measures(values, step)
                pairs.append(pair)
    for tag, root in (("before", before), ("after", after)):
        if file_sha256(root / "run.json") != sources[tag]["recording"]:
            raise ValueError("Arena changed during comparison")
    return dict(
        kind="g1-fingertip-normal-load",
        simulation_only=True,
        sources=sources,
        threshold_n=arena.court.EPS_N,
        pairs=pairs,
        summary=compare(pairs),
    )


def run(before, after, output):
    report = evaluate(before, after)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
