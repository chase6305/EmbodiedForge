"""Replay early APG iterates and exported controllers on one identical court."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import audit_g1_fine_arena as arena
import audit_g1_substeps as court
import g1_fine_film as film
import numpy as np
from fit_g1_shot_styles import BASIS
from PIL import Image
from render_g1_shot_styles import TITLES

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot
from embodiedforge.runtime.hashing import file_sha256

STAGES = ("标准动作", "第 4 次更新", "首轮训练结束", "最终校正")
COLORS = (film.FADED, film.BLUE, film.APRICOT, film.MINT)
TICKS = (*range(0, 38, 2), *range(38, 68), *range(68, 190, 2))


def record(actor, table):
    trial = next(court.sample(0, 0, False))
    trial["spot"].update(name="center", distance=2.6, angle=0)
    shot, tr = court.shoot(
        StyledShot(actor, table), trial, 4, record=True, court="arena"
    )
    pose, net = arena.capture(tr, 4)
    return SimpleNamespace(
        states=pose[None],
        net=net[None],
        run={"court": "arena"},
        metrics=dict(
            apex=shot["apex_m"],
            spin=shot["backspin_rad_s"],
            angle=shot["free_entry_deg"],
            error=10 * shot["free_radial_cm"],
            foot=shot["min_foot_load_n"],
            demand=shot["peak_demand_fraction"],
            swish=shot["swish"],
            made=shot["made"],
        ),
    )


def training(bundle, first, models):
    actor = Deployment(bundle)
    ref = record(actor, None)
    for style in ("direct", "high", "spin"):
        path = first / f"{style}-260.npz"
        model = models / f"{style}.npz"
        with np.load(path, allow_pickle=False) as z:
            if z["distance_cm"] != 260 or z["style"].item() != style:
                raise ValueError("Wrong style or range")
            params = z["parameters"]
            np.testing.assert_allclose(BASIS @ params[-1], z["wave"], atol=1e-12)
            data = [ref]
            for step in (4, -1):
                # The camera trial targets exactly 2.60 m. Interpolation is
                # disabled by copying its one training pulse to both endpoints.
                wave = BASIS @ params[step]
                data.append(record(actor, ReleaseTable([2, 3.2], [wave, wave])))
        data.append(record(actor, ReleaseTable.load(model, bundle)))
        yield (
            style,
            data,
            dict(
                initial=file_sha256(path),
                final=file_sha256(model),
                updates=len(params) - 1,
                metrics=[x.metrics for x in data],
            ),
        )


def panel(view, style, data, stage, t):
    slow = 38 <= t < 68
    im, d = film.top(
        "EMBODIEDFORGE     /     APG",
        TITLES[style] + "    ·    " + STAGES[stage],
        "同一站位    /    2.60 m    /    右手    /    无延迟",
        "训练回放",
    )
    current = data[stage]
    frame = view.frame(current, t, [0], camera=(82, -8, 7.5, [-1.23, 0, 1.84]))
    im.paste(Image.fromarray(frame), (52, 150))
    # Draw only recorded ball centres, in the same perspective as the camera.
    for index in [0, stage] if stage else [0]:
        points = []
        for xyz in data[index].states[0, 54 : min(t - 3, 149), 36:39]:
            x, y = view.project(xyz)
            points.append((52 + x, 150 + y))
        if len(points) > 1:
            if index == 0 and stage:
                for point in points[::3]:
                    d.ellipse(
                        (point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3),
                        fill=film.FADED,
                    )
            else:
                d.line(points, fill=COLORS[index], width=4)
    if stage:
        film.text(d, 78, 184, "灰点为标准球路", 23, film.FADED)
    m = current.metrics
    for i in range(4):
        y = 188 + i * 101
        color = COLORS[i] if i == stage else film.FADED
        if i == stage:
            d.rounded_rectangle((1348, y - 29, 1868, y + 56), 12, fill=film.CARD)
            d.rectangle((1348, y - 24, 1353, y + 50), fill=color)
        film.text(d, 1373, y, STAGES[i], 24, color)
        stat = data[i].metrics
        film.number(
            d,
            1373,
            y + 35,
            f"{stat['apex']:.3f} m     {stat['spin']:.2f} rad/s",
            23,
            color,
        )
    film.text(d, 1364, 147, "最高点与后旋", 22, film.FADED)
    for j, (title, value) in enumerate(
        [
            ("自由入筐角", f"{m['angle']:.2f}°"),
            ("过圈平面误差", f"{m['error']:.1f} mm"),
            ("最小单脚支撑", f"{m['foot']:.1f} N"),
            ("峰值力矩需求", f"{100 * m['demand']:.1f}%"),
        ]
    ):
        y = 632 + 64 * j
        film.text(d, 1364, y, title, 25, film.FADED)
        film.number(d, 1852, y, value, 27, film.WHITE, "rm")
    d.line((52, 915, 1332, 915), fill=film.RULE, width=5)
    d.line((52, 915, 52 + int(1280 * t / 190), 915), fill=COLORS[stage], width=5)
    film.number(d, 1364, 916, f"{t / 100:.2f} s", 26)
    film.text(d, 1852, 916, "出手半速" if slow else "实速", 26, film.MINT, anchor="rm")
    film.bottom(
        d,
        "同一初态独立重放，右侧为每次完整投篮的测量结果。",
        "MuJoCo    /    0.5 ms    /    50 fps",
    )
    return im


def render(bundle, first, models, output, g1, interval, preview):
    output.mkdir(parents=True, exist_ok=False)
    reports = {}

    def frames():
        with film.camera(g1, 1280, 720) as view:
            for name, data, report in training(bundle, first, models):
                reports[name] = report
                for i in range(4):
                    print(name, i, data[i].metrics, flush=True)
                    if preview:
                        panel(view, name, data, i, 83).save(
                            output / f"{name}-{i}.jpg", quality=93
                        )
                        continue
                    for t in TICKS:
                        start = time.monotonic()
                        yield panel(view, name, data, i, t)
                        time.sleep(max(0, interval + start - time.monotonic()))

    if preview:
        list(frames())
    else:
        film.encode(
            output,
            frames(),
            "ffmpeg",
            dict(
                parent=file_sha256(bundle / "manifest.json"),
                ticks=TICKS,
                stages=STAGES,
                reports=reports,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "first", "models", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--interval", type=float, default=0.2)
    p.add_argument("--preview", action="store_true")
    render(**vars(p.parse_args()))
