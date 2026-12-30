"""Read time-aligned APG recordings for a fixed G1 hand.

The two recordings use different teachers at the instant control starts.
Never derive a training force from the nominal arena or a later checkpoint.
"""

import json

import numpy as np

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.hashing import file_sha256


def read(path):
    return json.loads(path.read_bytes())


def verified(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"Changed training input {path.name}")


def chapter_grid(movie, *, guide):
    """Ensure time and parameter indexing point to the displayed rollout."""
    rows = movie["history"]
    start, stop = movie["start"], movie["stop"]
    updates = "fit" if guide else "weights"
    modes = (
        ("guide", "fit", "section")
        if guide
        else ("compare", "weights", "palm", "thumb", "hands")
    )
    plan = movie["timeline"]
    if (
        len(rows) < 2
        or [r["step"] for r in rows] != list(range(len(rows)))
        or movie["dt"] != DT
        or movie["delay"] != 0
        or not 0 <= start <= movie["focus_tick"] < stop
        or tuple(dict.fromkeys(a["mode"] for a in plan)) != modes
        or [r["version"] for r in plan if r["mode"] == updates]
        != list(range(len(rows)))
        or any(
            type(r["tick"]) is not int
            or not start <= r["tick"] < stop
            or type(r["version"]) is not int
            or (r["mode"] != updates and r["version"] != len(rows) - 1)
            for r in plan
        )
    ):
        raise ValueError("Wrong APG checkpoint or motor time")
    for mode in modes:
        ticks = [r["tick"] for r in plan if r["mode"] == mode]
        if mode == updates:
            if not guide and any(t != movie["focus_tick"] for t in ticks):
                raise ValueError("Different pickup comparison times")
        elif mode == "section":
            if movie["focus_tick"] not in ticks or ticks != list(
                range(ticks[0], ticks[-1] + 1)
            ):
                raise ValueError("Missing guide contact section")
        elif ticks != list(range(start, stop)):
            raise ValueError("Missing a training time sample")


def recordings(folder, movie, shapes, *, guide):
    chapter_grid(movie, guide=guide)
    path = folder / "learning/trace.npz"
    verified(path, movie["trace_sha256"])
    verified(folder / "history/run.json", movie["source_sha256"])
    fit = read(folder / "history/run.json")
    n = len(movie["history"])
    if len(fit["history"]) != n:
        raise ValueError("A checkpoint is missing from the film")
    verified(
        folder / "history/weights.npz", fit["sha256" if guide else "weights_sha256"]
    )
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(shapes):
            raise ValueError("Incomplete training recording")
        samples = {k: data[k] for k in shapes}
    for k, v in samples.items():
        if (
            v.shape != (n, movie["stop"] - movie["start"], *shapes[k])
            or not np.isfinite(v).all()
        ):
            raise ValueError(f"Invalid training trace for {k}")
    return fit, samples


def pickup(root, film):
    view, _ = film(root / "learning")
    fit, values = recordings(
        root,
        view,
        dict(
            poses=(43,),
            loads=(2, 3),
            speed=(2, 3),
            distances=(2, 2),
            guards=(),
            demand=(),
        ),
        guide=False,
    )
    if (
        view["kind"] != "g1-palm-learning"
        or fit["kind"] != "g1-palm-pickup"
        or view["release_evaluated"] is not False
        or fit["release_evaluated"] is not False
        or view["profile"] != 0
        or view["profile"] not in fit["profiles"]
        or view["regions"] != ["palm", "thumb"]
        or view["hands"] != list(SIDES)
        or view["fingers"] != list(SUPPORT)
        or np.any(values["loads"] <= THRESHOLD_N)
        or np.any(values["speed"] < 0)
        or any(
            not recorded.items() <= shown.items()
            for recorded, shown in zip(fit["history"], view["history"], strict=True)
        )
    ):
        raise ValueError("Palm training teacher and replay disagree")
    # The screen compares the right hand, with its two swept surfaces.
    view["profiles"] = len(fit["profiles"])
    view["readings"] = np.dstack(
        (
            values["distances"][:, :, 1, :],
            values["speed"][:, :, 1, :].mean(-1),
            values["loads"][:, :, 1, :].min(-1),
        )
    ).tolist()
    return fit, view


def withdrawal(root, film, teacher):
    view, _ = film(root / "learning")
    fit, values = recordings(
        root,
        view,
        dict(
            mesh_mm=(),
            collider_mm=(),
            left_n=(),
            little_n=(),
            right_n=(len(REGIONS),),
            demand=(),
            qpos=(43,),
        ),
        guide=True,
    )
    saved = read(root / "samples/samples.json")
    verified(root / "samples/launch.npz", saved["sha256"])
    if (
        view["kind"] != "g1-guide-learning"
        or fit["kind"] != "g1-guide-withdrawal-fit"
        or not view["samples_sha256"] == saved["sha256"] == fit["samples"]
        or saved["split"] != "train"
        or view["sample"] not in saved["cases"]
        or not saved["entries"] == fit["entries"] == len(saved["cases"])
        or not fit["teacher"] == saved["teacher"] == teacher["checkpoint_sha256"]
        or saved["court"] != teacher["court_sha256"]
        or view["right_regions"] != list(REGIONS)
        or not view["start"] <= view["unload_tick"] < view["focus_tick"] < view["stop"]
        or np.any(values["little_n"] > values["left_n"] + 1.0e-7)
        or np.any((values["little_n"] > 1.0e-6) & (values["collider_mm"] > 1.0e-6))
        or np.any((values["little_n"] > 1.0e-6) & (values["mesh_mm"] > 1.0e-4))
    ):
        raise ValueError("Guide release data or training split changed")
    for row, source in zip(view["history"], fit["history"], strict=True):
        if (
            row["entries"] != fit["entries"]
            or row["step"] != source["step"]
            or not 0 <= row["returns"] <= row["entries"]
        ):
            raise ValueError("Wrong guide return count or update")
        np.testing.assert_allclose(
            [row["min_pair_n"], row["max_demand"]],
            [source["min_pair"], source["max_demand"]],
            rtol=1.0e-6,
            atol=5.0e-6,
        )
    off, tick = (view[k] - view["start"] for k in ("unload_tick", "focus_tick"))
    left = values["left_n"][0]
    if not (
        off > 0
        and left[off - 1] > 1.0e-6
        and left[off] <= 1.0e-6
        and left[tick] > 1.0e-6
        and tick == off + left[off:].argmax()
    ):
        raise ValueError("Guide return outside its recorded frame")
    view["readings"] = np.dstack(
        (
            values["mesh_mm"],
            values["collider_mm"],
            values["little_n"],
            values["right_n"][:, :, REGIONS.index("index")],
            values["left_n"],
        )
    ).tolist()
    return view


def checkpoints(root, film):
    fit, palm = pickup(root, film)
    guide = withdrawal(root / "withdrawal", film, fit)
    return dict(learning=palm, withdrawal=guide)
