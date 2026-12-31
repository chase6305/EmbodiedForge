"""Build an offline G1 video review with measurements on the solver clock.

The HTML file lives next to the learning directory. No web server or
external scripts are needed. A pause in the movie repeats a single pose.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from record_g1_fine_margin import load

from embodiedforge.runtime.hashing import file_sha256


def read(path):
    return json.loads(path.read_bytes())


def verify(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Unexpected recording or measurements in {path.name}")


def sample_times(ch, first, n):
    """Map each displayed sample to its native tick and first movie frame."""
    if ch["first"] != first or type(ch["stride"]) is not int or ch["stride"] <= 0:
        raise ValueError("Unexpected start or stride")
    previous = None
    points = []
    hold = None
    for tick, count in ch["frames"]:
        if (
            type(tick) is not int
            or not 0 <= tick < n
            or type(count) is not int
            or count < 1
            or previous is not None
            and previous + ch["stride"] != tick
        ):
            raise ValueError("Invalid sample clock")
        if count > 1:
            if hold is not None or ch["focus"] != first:
                raise ValueError("Invalid hold frame")
            hold = tick
        previous = tick
        points.append([first, tick])
        first += count
    if (
        not points
        or first != ch["stop"]
        or hold != ch["hold"]
        or (hold is None) != (ch["mode"] == "wide")
        or ch["focus"] not in [x[0] for x in points]
    ):
        raise ValueError("Incomplete chapter")
    return points


def chapters(folder, movie, doc, arrays):
    if (
        movie["kind"] != "g1-margin-training"
        or movie["simulation_only"] is not True
        or movie["fps"] != 50
        or movie["size"] != [1920, 1080]
        or len(movie["chapters"]) != 9
    ):
        raise ValueError("Unexpected synchronized film")
    first = 0
    chapters = []
    for num, ch in enumerate(movie["chapters"], 1):
        key = ch["name"]
        info = doc["pairs"][key]
        data = arrays[key]
        if (
            ch["number"] != num
            or info["start_ms"] != ch["start_ms"]
            or ch["mode"] not in ("wide", "hand", "ring")
        ):
            raise ValueError("Unexpected clip or offset")
        points = sample_times(ch, first, data["signal"].shape[1])
        cuts = ch.get("sections", [])
        need = ch["mode"] == "hand" and key != "training"
        if len(cuts) != (2 if need else 0):
            raise ValueError("Missing paired section")
        for side, section in enumerate(cuts):
            if (
                section["path"] != f"cut-{num:02d}-{side}.png"
                or section["tick"] != ch["hold"]
            ):
                raise ValueError("Incorrect cross-section time")
            verify(folder / "learning" / section["path"], section["sha256"])
        first = ch["stop"]
        f = ch["focus"]
        focus = next(i for i, (x, tick) in enumerate(points) if x == f)
        ticks = [t for x, t in points]
        titles = ["球面到篮圈", "球心高度", "mm", "m"]
        if key == "training":
            titles = ["右腕偏航需求", "六指最小力", "%", "N"]
        elif key == "support":
            titles = ["六指最小力", "六指法向力之和", "N", "N"]
        elif ch["mode"] == "hand":
            titles = ["腕壳间距", "护罩受力", "mm", "N"]
        if ch["mode"] == "wide":
            titles = ["球心高度", "球面到篮圈", "m", "mm"]
        names = ["extra", "signal"] if ch["mode"] == "wide" else ["signal", "extra"]
        chapters.append(
            dict(
                title=ch["title"],
                note=ch["note"],
                start=ch["first"],
                stop=first,
                key=key,
                mode=ch["mode"],
                focus=focus,
                points=points,
                number=num,
                start_ms=ch["start_ms"],
                titles=titles,
                delay=2 * info["trial"]["delay"],
                case=[info["index"], info["slot"]],
                values=[np.round(data[x][:, ticks], 6).tolist() for x in names],
                cuts=cuts,
            )
        )
    if first != movie["count"]:
        raise ValueError("Missing end of movie")
    return chapters


def summary(folder, old, doc):
    table = []
    for study in ("validation", "fresh"):
        pair = read(folder / f"pressure/paired/{study}/run.json")
        if (
            pair["frozen"] != doc["frozen"]
            or pair["parent"] != doc["parent"]
            or pair["study"] != study
            or pair["independent"] != (study == "fresh")
        ):
            raise ValueError("Incorrect evaluation cohort")
        for j, (p, name, side) in enumerate(
            ((old, "主版", "before"), (folder, "提前避让", "after"))
        ):
            path = p / f"latency/{study}"
            cap = read(path / "run.json")
            before = (
                path / "before.npy"
                if p == old and study == "fresh"
                else p / f"pressure/{study}/values.npy"
            )
            verify(before, pair["scores"][j])
            verify(path / "after.npy", cap["scores"][1])
            if (
                cap["scores"][0] != pair["scores"][j]
                or cap["before"] != pair[side]
                or cap["frozen"] != file_sha256(p / "frozen.json")
                or cap["max_queue_ticks"] != 4
                or cap.get("fixed_ticks") is not None
            ):
                raise ValueError("Unmatched queue trials")
            for label, stat in zip(
                ("原始", "上限 8 ms"), (cap["before"], cap["after"]), strict=True
            ):
                a = stat["all"]
                hits = a["failures"]
                table.append(
                    [
                        study == "fresh",
                        name,
                        label,
                        a["shots"],
                        hits["shell_touch"],
                        hits["guard_load"],
                        hits["weak_six"],
                        hits["free_arc_risk"],
                        hits["saturation"],
                        a["any_failure"],
                    ]
                )
    return table


def generate(folder, output):
    old = folder.parent / "clearance"
    movie = read(folder / "learning/film.json")
    rec = folder / "recording"
    doc, arrays = load(rec)
    for key, p in [("parent", old), ("frozen", folder)]:
        verify(p / "frozen.json", doc[key])
        if doc[key] != movie[key]:
            raise ValueError("Different model in the film")
    verify(folder / "learning/replay.mp4", movie["sha256"])
    verify(rec / "run.json", movie["recording"])
    data = dict(
        chapters=chapters(folder, movie, doc, arrays),
        count=movie["count"],
        fps=movie["fps"],
        table=summary(folder, old, doc),
        digest=movie["sha256"],
    )
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    content = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    if page.count("__EXPERIMENT__") != 1 or output.parent.resolve() != folder.resolve():
        raise ValueError("Write the local player alongside its movie folder")
    with output.open("x", encoding="utf-8") as f:
        f.write(page.replace("__EXPERIMENT__", content))
    return file_sha256(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    print(generate(**vars(cli.parse_args())))
