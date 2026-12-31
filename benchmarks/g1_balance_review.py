"""Assemble a local training replay with frame-accurate shot comparisons."""

import argparse
import json
from pathlib import Path

from embodiedforge.runtime.hashing import file_sha256


def read(p):
    return json.loads(p.read_bytes())


def chapters(film):
    start = 0
    details = []
    for j, info in enumerate(film["chapters"], 1):
        if info["number"] != j or info["first"] != start or not info["frames"]:
            raise ValueError("Missing replay frames")
        marked = []
        for index, repeats in info["frames"]:
            if type(repeats) is not int or repeats < 1:
                raise ValueError("Invalid frame count")
            if repeats > 1:
                marked.append([index, start + repeats // 2])
            start += repeats
        if info["stop"] != start:
            raise ValueError("Unexpected chapter duration")
        details.append(
            dict(
                start=info["first"],
                stop=start,
                title=info["title"],
                label=info["label"],
                marks=marked,
            )
        )
    if start != film["count"] or len(details) != 10 or film["fps"] <= 0:
        raise ValueError("Incomplete film")
    for first, last in [(1, 3), (4, 5), (7, 8)]:
        sample = details[first]
        for item in details[first + 1 : last + 1]:
            if (
                sample["stop"] - sample["start"] != item["stop"] - item["start"]
                or not sample["marks"]
                or [(i, f - sample["start"]) for i, f in sample["marks"]]
                != [(i, f - item["start"]) for i, f in item["marks"]]
            ):
                raise ValueError("Before and after frames are not aligned")
    return details


def generate(folder, output):
    frozen = file_sha256(folder / "frozen.json")
    lock = read(folder / "frozen.json")
    film = read(folder / "learning/film.json")
    report = read(folder / "paired/run.json")
    if (
        film["frozen"] != frozen
        or report["frozen"] != frozen
        or film["sha256"] != file_sha256(folder / "learning/replay.mp4")
    ):
        raise ValueError("Mixed training assets")
    data = dict(fps=film["fps"], chapters=chapters(film))
    fits = []
    for name in ("first", "second"):
        rel = f"{name}/history.json"
        path = folder / "history" / rel
        if file_sha256(path) != lock["history"][rel]:
            raise ValueError("Training history differs from the frozen update")
        rows = read(path)["history"]
        if rows:
            rows[0].setdefault("update", 0)
        if [r["update"] for r in rows] != list(range(9)):
            raise ValueError("Partial training history")
        fits.append(
            [
                {
                    k: r[k]
                    for k in (
                        "update",
                        "saturated",
                        "shots",
                        "max_demand",
                        "mean_change_mm",
                    )
                }
                for r in rows
            ]
        )
    data["fits"] = fits
    fields = (
        "shots",
        "swishes",
        "settled",
        "saturated_shots",
        "unloaded_full",
        "mean_radial_mm",
    )
    data["series"] = {
        name: {
            factor: [
                {k: pair[stage][k] for k in fields} for stage in ("before", "after")
            ]
            for factor, pair in series.items()
        }
        for name, series in report["series"].items()
    }
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if template.count("/*STUDY*/") != 1:
        raise ValueError("Invalid template")
    with output.open("x", encoding="utf8") as stream:
        stream.write(template.replace("/*STUDY*/", text))
    return file_sha256(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    print(generate(**vars(p.parse_args())))
