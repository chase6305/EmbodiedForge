"""Build a self-contained local player for the G1 wrist clearance experiment.

The video and the cross-sections are sibling files. No server, network or
training packages are required to open the review. A held image represents
one physics step regardless of its presentation time.
"""

import argparse
import json
import math
from pathlib import Path

from embodiedforge.runtime.hashing import file_sha256

GROUPS = {
    "lift": (1, 2, 3),
    "wrist": (4, 5),
    "shoot": (6, 7),
    "guide": (8, 9),
    "rim": (11, 12),
}


def read(p):
    return json.loads(p.read_bytes())


def chapters(movie):
    if movie["fps"] != 50 or len(movie["chapters"]) != 14:
        raise ValueError("Unexpected pressure film")
    start = 0
    result = []
    for j, item in enumerate(movie["chapters"], 1):
        if (
            item["first"] != start
            or item["number"] != j
            or not item["frames"]
            or item["step"] <= 0
            or item["dt_ms"] != 0.5
        ):
            raise ValueError("Missing native recording frames")
        rows = []
        previous = None
        hold = None
        for i, n in item["frames"]:
            if (
                type(n) is not int
                or n <= 0
                or type(i) is not int
                or i < 0
                or (previous is not None and i - previous != item["step"])
            ):
                raise ValueError("Invalid frame clock")
            rows.append((start, i))
            if n > 1:
                if hold is not None:
                    raise ValueError("Unexpected second freeze")
                hold = (start + n // 2, i)
            previous = i
            start += n
        if (
            item["stop"] != start
            or (hold is None) != (item["view"] == "wide")
            or item["focus"] != (hold[0] if hold else item["first"])
        ):
            raise ValueError("Incorrect chapter duration or marker")
        tick = hold[1] if hold else rows[0][1]
        cut = item.get("section")
        if item["view"] not in ("rim", "wide"):
            if cut is None or cut["tick"] != tick or cut["path"] != f"cut-{j:02d}.png":
                raise ValueError("Section is not at the indicated solver step")
        elif cut is not None:
            raise ValueError("Unexpected section")
        result.append(
            dict(
                start=item["first"],
                stop=start,
                title=item["title"],
                name=item["name"],
                label=item["label"],
                view=item["view"],
                update=item["update"],
                initial=item["start_ms"],
                dt=item["dt_ms"],
                focus=item["focus"],
                samples=rows,
                focus_ms=item["start_ms"] + tick * item["dt_ms"],
                cut=cut,
            )
        )
    if start != movie["count"]:
        raise ValueError("Missing part of the film")
    for name, group in GROUPS.items():
        first = movie["chapters"][group[0]]
        for i in group:
            item = movie["chapters"][i]
            if item["view"] != name or any(
                item[k] != first[k] for k in ("frames", "name", "start_ms", "dt_ms")
            ):
                raise ValueError("The physics steps in this pair are not aligned")
    return result


def filmed(folder, movie, lock):
    import numpy as np

    path = folder / "recording"
    meta = read(path / "run.json")
    if (
        file_sha256(path / "run.json") != movie["recording"]
        or meta["frozen"] != movie["frozen"]
        or meta["clips"] != movie["cases"]
    ):
        raise ValueError("Film does not match the native recording")
    steps = chapters(movie)
    for ch in steps:
        name = ch["name"]
        index = ch["update"]
        row = meta["clips"][name][index]
        file = path / f"{name}-{index}.npz"
        if (
            file_sha256(file) != row["sha256"]
            or row["factor"] * ch["dt"] != 2
            or row["start_ms"] != ch["initial"]
            or row["trial"] != meta["clips"][name][0]["trial"]
        ):
            raise ValueError("Misaligned reset or controller clock")
        cut = ch["cut"]
        if cut is not None:
            if file_sha256(folder / "learning" / cut["path"]) != cut["sha256"]:
                raise ValueError("Changed cross-section")
            if cut["part"] != "plate_guard":
                side = meta["sides"].index(cut["side"])
                digit = meta["parts"].index(cut["part"])
                with np.load(file, allow_pickle=False) as data:
                    if data["load"][cut["tick"], side, digit] != cut["tip_n"]:
                        raise ValueError(
                            "Section force differs from the contact record"
                        )
        ch["distance"] = row["trial"]["spot"]["distance"]
        ch["delay_ms"] = 2 * row["trial"]["delay"]
    rel = "carry/history.json"
    history = folder / "history" / rel
    if file_sha256(history) != lock["history"][rel]:
        raise ValueError("The training history has changed")
    training = []
    for step, (row, item) in enumerate(
        zip(read(history)["history"], meta["clips"]["carry"], strict=True)
    ):
        info = item["summary"]
        if (
            info["update"] != step
            or row["weak"] != info["weak"]
            or not math.isclose(row["loss"], info["loss"], rel_tol=1.0e-12)
        ):
            raise ValueError("Inconsistent training statistics")
        training.append(
            dict(
                step=step,
                weak=row["weak"],
                demand=row["max_effort"],
                count=info["size"],
                sat=row["sat"],
                longest=info["six_longest_ms"],
                force=info["six_n"],
            )
        )
    return steps, training


def exceptions(folder, frozen):
    """Read the independent court replays, checking each side on both revisions."""
    import numpy as np

    root = folder / "exceptions"
    report = read(root / "run.json")
    paired = read(folder / "pressure/paired/run.json")
    cfg = read(folder / "frozen.json")
    if (
        report["kind"] != "g1-grip-exceptions"
        or report["simulation_only"] is not True
        or report["frozen"] != frozen
        or report["parent"] != cfg["parent"]
        or report["source"] != paired["scores"][1]
        or report["sides"] != ["left", "right"]
        or report["proposal_max_ticks"] != 4
    ):
        raise ValueError("Unmatched validation replays")
    flags = paired["changes"]["any_failure"]
    expected = sorted(flags["new"] + flags["both"])
    if expected != [[r["index"], r["slot"]] for r in report["records"]]:
        raise ValueError("Incomplete validation replays")
    tables = [
        np.load(
            folder / "pressure" / label / "values.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        for label in ("balance", "validation")
    ]
    rows = []
    for r in report["records"]:
        i, j = r["index"], r["slot"]
        f = r["case"][-1]
        dt = 2 / f
        if (
            f not in (2, 4)
            or r["data"] != f"pair-{i:03d}-{j:02d}.npz"
            or file_sha256(root / r["data"]) != r["sha256"]
        ):
            raise ValueError("Changed contact curve")
        center = round(r["after"]["at_ms"] / dt)
        time = slice(center - 30 * f, center + 30 * f + 1)
        items = []
        with np.load(root / r["data"], allow_pickle=False) as data:
            for n, label in enumerate(("before", "after", "shorter")):
                x = r[label]
                gap = data[label + "_gap_mm"].min(axis=1)
                guard = data[label + "_guard_n"].max(axis=1)
                delay = r["trial"]["delay"]
                if (
                    x["delay"] != (min(4, delay) if n == 2 else delay)
                    or gap.shape != guard.shape
                    or len(gap) != (report["end_motor_tick"] + x["delay"]) * f
                    or time.start < 0
                    or time.stop > len(gap)
                ):
                    raise ValueError("Different queue or sampling interval")
                values = [
                    gap.min(),
                    guard.max(),
                    dt * gap.argmin(),
                    dt * (gap < 0).sum(),
                    dt * (guard > 1.0e-6).sum(),
                ]
                np.testing.assert_array_equal(
                    values,
                    [
                        x["min_mm"],
                        x["peak_n"],
                        x["at_ms"],
                        x["overlap"]["duration_ms"],
                        x["load"]["duration_ms"],
                    ],
                )
                if n < 2:
                    v = tables[n][i, j]
                    np.testing.assert_allclose(
                        [
                            gap.min(),
                            guard.max(),
                            x["shot"]["hold"]["six_n"],
                            x["shot"]["hold"]["pair_n"],
                            x["shot"]["free_radial_cm"] * 10,
                        ],
                        [
                            v["shell_mm"],
                            v["guard_n"],
                            v["six_n"],
                            v["pair_n"],
                            v["error_mm"],
                        ],
                        rtol=0,
                        atol=1.0e-5,
                    )
                items.append(
                    dict(
                        delay=x["delay"] * 2,
                        gap=gap[time].round(6).tolist(),
                        force=guard[time].round(5).tolist(),
                        metrics=values,
                        side=x["side"],
                        made=x["shot"]["made"],
                        swish=x["shot"]["swish"],
                        six=x["shot"]["hold"]["six_n"],
                        pair=x["shot"]["hold"]["pair_n"],
                        limit=x["shot"]["saturated_ms"],
                        guide=x["shot"]["guide_recontacts"],
                    )
                )
        rows.append(
            dict(
                index=i,
                slot=j,
                issues=r["flags"],
                dt=dt,
                items=items,
                start=time.start * dt,
            )
        )
    return sorted(rows, key=lambda r: r["items"][1]["metrics"][0])


def summaries(folder, frozen):
    arena = read(folder / "paired/run.json")
    audit = read(folder / "pressure/paired/run.json")
    visible = [
        read(folder / f"surface/{name}/run.json")
        for name in ("nominal", "development", "validation")
    ]
    if (
        any(s["frozen"] != frozen for s in (arena, audit, *visible))
        or set(arena["series"]) != {"comparison", "fresh", "independent", "blind"}
        or audit["scores"]
        != [
            file_sha256(folder / "pressure" / p / "values.npy")
            for p in ("balance", "validation")
        ]
    ):
        raise ValueError("Mixed simulation results")

    def project(pair):
        result = []
        for stage in ("before", "after"):
            s = pair[stage]
            result.append(
                dict(
                    shots=s["shots"],
                    swishes=s["swishes"],
                    settled=s["settled"],
                    hand=s["hand_returns"],
                    feet=s["unloaded_full"],
                    weak_six=s["hold"]["weak_six"],
                    weak_pair=s["hold"]["weak_pair"],
                    saturation=s["saturated_shots"],
                    error=s["mean_radial_mm"],
                )
            )
        return result

    court = {
        k: {f: project(t) for f, t in series.items()}
        for k, series in arena["series"].items()
    }
    validation = {}
    for factor in ("2", "4"):
        validation[factor] = [
            dict(**s["failures"], shots=s["shots"], any_failure=s["any_failure"])
            for s in (audit[x]["validation-" + factor] for x in ("before", "after"))
        ]
    return dict(
        court=court,
        validation=validation,
        resets=audit["unique_resets"],
        visible=[s["summary"] for s in visible],
        incidents=exceptions(folder, frozen),
        before_resets=audit["before_clocks"]["either"],
        after_resets=audit["after_clocks"]["either"],
    )


def generate(folder, output):
    frozen = file_sha256(folder / "frozen.json")
    cfg = read(folder / "frozen.json")
    movie = read(folder / "learning/film.json")
    if (
        cfg["kind"] != "g1-fine-grip"
        or cfg.get("simulation_only") is not True
        or movie["kind"] != "g1-fine-grip-training"
        or movie["frozen"] != frozen
        or movie["sha256"] != file_sha256(folder / "learning/replay.mp4")
    ):
        raise ValueError("Wrong experiment or changed video")
    clips, training = filmed(folder, movie, cfg)
    data = dict(
        fps=movie["fps"], chapters=clips, training=training, **summaries(folder, frozen)
    )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if template.count("/*STUDY*/") != 1:
        raise ValueError("Missing replay template")
    with output.open("x", encoding="utf8") as stream:
        stream.write(template.replace("/*STUDY*/", payload))
    return file_sha256(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    print(generate(**vars(parser.parse_args())))
