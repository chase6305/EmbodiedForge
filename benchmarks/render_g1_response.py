"""Film a held-out G1 shot across real inverse training checkpoints and ONNX.

Show the entire batch of measured ball centres at the rim plane, with a
fixed scale throughout. No training labels drive the recorded controllers.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from record_g1_response import launch, metrics, policies, summarize
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball.motion import STEPS, Spot
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, MIDDLE_CAPSULE_SHA256, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = (1920, 1080)
VIDEO = (1230, 796)
BLUE = "#7bcdff"
TOP = 144


def recording(shot):
    return Recording(
        dict(form="adaptive", court="arena"),
        [shot.metrics],
        shot.states[None],
        shot.commands[None],
        shot.net[None],
        shot.hand_region_loads_n[None],
    )


def verify(root, history):
    report = json.loads((history / "run.json").read_bytes())
    deployed, actors = policies(root)
    index = report["selected"]
    trials = report["trials"]
    rows = report["history"]
    if (
        report["training_sha256"] != file_sha256(root / "train/run.json")
        or report["policy_sha256"] != deployed.manifest["policy_sha256"]
        or report["court_sha256"] != deployed.manifest["court_sha256"]
        or [row["epoch"] for row in rows] != [*actors, None]
        or index
        != max(
            range(len(trials)),
            key=lambda j: rows[0]["shots"][j]["free_radial_cm"] or 0.0,
        )
    ):
        raise ValueError("Mismatched training replay or selected trial")
    trial = trials[index]
    records = []
    for row in rows:
        epoch = row["epoch"]
        if len(row["shots"]) != len(trials) or row["summary"] != summarize(
            row["shots"]
        ):
            raise ValueError("Invalid trial aggregate")
        controller = deployed if epoch is None else actors[epoch].act
        shot = launch(deployed, controller, trial, net=True)
        if metrics(shot, trial) != row["shots"][index]:
            raise ValueError("Measured replay does not match the displayed epoch")
        records.append(recording(shot))
    report["foot_load"] = "foot_load" in json.loads(
        (root / "train/run.json").read_bytes()
    )
    return report, records


def outcome(shot):
    if not shot["valid"]:
        return "动作越界", RED
    if shot["swish"]:
        return "空心", MINT
    if shot["made"]:
        return "碰筐命中" if shot["rim_contact"] else "命中", AMBER
    return "未中", RED


def scatter(draw, report, step, limit):
    rows = report["history"][step]["shots"]
    selected = report["selected"]
    x, y, scale = 1580, 403, 191 / limit
    draw.rounded_rectangle((1296, 135, 1883, 674), 19, fill="#0d2031")
    text(draw, (1321, 177), "本轮过筐位置", 28)
    text(draw, (1858, 178), f"每格 {limit / 4:g} mm", 21, SOFT, anchor="rm")
    for i in range(-4, 5):
        z = round(i * limit * scale / 4)
        color = "#476780" if i == 0 else SLATE
        draw.line((x + z, y - 191, x + z, y + 191), fill=color, width=2)
        draw.line((x - 191, y + z, x + 191, y + z), fill=color, width=2)
    text(draw, (x, y - 181), "远", 20, SOFT, anchor="mm")
    text(draw, (x, y + 181), "近", 20, SOFT, anchor="mm")
    text(draw, (x - 222, y), "左", 20, SOFT, anchor="mm")
    text(draw, (x + 222, y), "右", 20, SOFT, anchor="mm")
    for shot in rows:
        if shot["landing_mm"] is None:
            continue
        forward, left = shot["landing_mm"]
        xx, yy = x - round(left * scale), y - round(forward * scale)
        draw.ellipse((xx - 5, yy - 5, xx + 5, yy + 5), fill=outcome(shot)[1])
    pt = rows[selected]["landing_mm"]
    if pt is not None:
        xx, yy = x - round(pt[1] * scale), y - round(pt[0] * scale)
        draw.ellipse((xx - 13, yy - 13, xx + 13, yy + 13), outline=PALE, width=3)
    for x, color, label in (
        (1324, MINT, "空心"),
        (1454, AMBER, "非空心"),
        (1584, RED, "未中或越界"),
        (1772, PALE, "本球"),
    ):
        draw.ellipse(
            (x, 631, x + 14, 645),
            outline=color,
            fill=None if label == "本球" else color,
            width=2,
        )
        text(draw, (x + 23, 638), label, 20, SOFT)


def curve(draw, rows, step, count):
    summary = rows[step]["summary"]
    text(draw, (1311, 724), "合规空心", 25, SOFT)
    text(
        draw,
        (1873, 724),
        f"{summary['valid_swishes']} / {count}",
        34,
        MINT,
        "mono",
        "rm",
    )
    text(draw, (1311, 780), "平均过筐偏差", 25, SOFT)
    text(draw, (1873, 780), f"{summary['mean_mm']:.2f} mm", 32, BLUE, "mono", "rm")
    scores = [row["summary"]["mean_mm"] for row in rows]
    high = max(1, max(scores))

    def xy(i):
        return 1326 + round(526 * i / (len(scores) - 1)), 907 - round(
            85 * scores[i] / high
        )

    draw.line((1326, 907, 1854, 907), fill="#344956", width=2)
    for i in range(len(scores)):
        x, y = xy(i)
        text(
            draw,
            (x, 944),
            str(rows[i]["epoch"] or "ONNX"),
            18,
            PALE if i == step else SOFT,
            "mono",
            "mm",
        )
        if i > step:
            continue
        if i:
            draw.line((xy(i - 1), xy(i)), fill=BLUE, width=3)
        r = 7 if i == step else 4
        draw.ellipse((x - r, y - r, x + r, y + r), fill=PALE if i == step else BLUE)


def camera(record, spot, k, style):
    side = -1 if spot.angle > 0 else 1
    if style == "hand":
        center = record.states[0, k, 36:39].copy()
        center[2] -= 0.05
        return spot.angle + 60, -12, 0.84, center
    if style == "net":
        return side * 61, -22, 2.2, [0, 0, 3.02]
    return (spot.angle + side * 82, -7, 6.78, [*(spot.origin * 0.43), 1.82])


def schedule(record, epoch):
    path = record.states[0, :, 38] - RIM_HEIGHT
    crossings = np.flatnonzero((path[:-1] > 0) & (path[1:] <= 0))
    crossing = int(crossings[0]) if len(crossings) else STEPS - 150
    if epoch is None:
        yield "wide", range(0, 160, 5), 0
        yield "hand", range(160, 284), 0
        yield "wide", range(284, STEPS, 5), 16
    else:
        yield "wide", range(0, STEPS, 10), 22
    if epoch in (1, None):
        yield "net", range(max(0, crossing - 96), min(STEPS, crossing + 116), 2), 25


def frame(view, report, records, step, k, style, limit, stride):
    trial = report["trials"][report["selected"]]
    spot = Spot(**trial["spot"])
    record = records[step]
    entry = report["history"][step]
    shot = entry["shots"][report["selected"]]
    epoch = entry["epoch"]
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image, "RGBA")
    text(draw, (36, 50), "投篮训练", 43)
    heading = f"瞄准校准    第 {epoch} 轮" if epoch is not None else "ONNX    部署回放"
    if epoch is None and report.get("foot_load"):
        heading = "ONNX    离手后承重校正"
    text(draw, (276, 52), heading, 32, MINT)
    count = len(report["trials"])
    text(
        draw,
        (1884, 54),
        f"{count} 组固定条件    /    变径球与驱动延迟",
        28,
        SOFT,
        anchor="rm",
    )
    text(draw, (36, 111), "回放第一轮出手时预计落点最偏的一球", 23, SOFT)
    text(
        draw,
        (1266, 111),
        f"{spot.distance:.1f} m     半径 {1000 * trial['radius']:.2f} mm     "
        f"{1000 * trial['mass']:.0f} g     延迟 {trial['delay'] * 2} ms",
        23,
        PALE,
        anchor="rm",
    )
    rgb = view.frame(
        record, k, [0], camera=camera(record, spot, k, style), traces=style == "wide"
    )
    image.paste(Image.fromarray(rgb), (36, TOP))
    draw.rectangle((36, TOP - 5, 1265, TOP - 1), fill=MINT)
    draw.rounded_rectangle((54, TOP + 19, 347, TOP + 76), 10, fill=(5, 14, 24, 224))
    label = dict(hand="右手特写", net="篮圈特写", wide="投篮全景")[style]
    text(draw, (74, TOP + 47), label, 24)
    text(draw, (323, TOP + 47), f"{stride * FPS * DT:g}×", 25, BLUE, anchor="rm")
    if style == "hand":
        left, right = record.hand_region_loads_n[0, k].sum(-1)
        draw.rounded_rectangle((58, 853, 508, 915), 9, fill=(5, 14, 24, 224))
        text(draw, (79, 884), f"左手  {left:.1f} N      右手  {right:.1f} N", 27)
    if k > 820 or (style == "net" and record.states[0, k, 38] < 2.86):
        label, color = outcome(shot)
        draw.rounded_rectangle(
            (1006, TOP + 19, 1246, TOP + 76), 10, fill=(5, 14, 24, 224)
        )
        text(draw, (1126, TOP + 47), label, 29, color, anchor="mm")
        if shot["radial_cm"] is not None:
            draw.rounded_rectangle((885, 854, 1246, 915), 9, fill=(5, 14, 24, 224))
            text(
                draw,
                (1221, 884),
                f"本球过筐偏差   {10 * shot['radial_cm']:.2f} mm",
                26,
                PALE,
                anchor="rm",
            )
    scatter(draw, report, step, limit)
    curve(draw, report["history"], step, count)
    text(draw, (36, 1006), f"{2 * k:04d} ms", 28, PALE, "mono")
    draw.rectangle((222, 1003, 1264, 1009), fill=SLATE)
    draw.rectangle((222, 1003, 222 + round(1042 * k / STEPS), 1009), fill=MINT)
    text(draw, (1311, 1004), "同一试验组    /    篮筐高度实测球心", 22, SOFT)
    return image


def render(root, history, output, *, g1=None, preview=False):
    report, records = verify(root, history)
    trial = report["trials"][report["selected"]]
    radius = trial["radius"]
    extreme = max(
        abs(coordinate)
        for step in report["history"]
        for shot in step["shots"]
        for coordinate in (shot["landing_mm"] or (0.0, 0.0))
    )
    extent = max(20, 20 * int(np.ceil(extreme / 20)))
    output.mkdir(exist_ok=False, parents=True)
    chapters = []
    with closing(
        View(
            g1,
            *VIDEO,
            form="adaptive",
            broadcast=True,
            inscribed=True,
            middle_capsule=report["court_sha256"] == MIDDLE_CAPSULE_SHA256,
            ball_radius=radius,
        )
    ) as view:

        def frames():
            cursor = 0
            for step, entry in enumerate(report["history"]):
                epoch = entry["epoch"]
                print("epoch", epoch, flush=True)
                for style, ticks, hold in schedule(records[step], epoch):
                    chapters.append(
                        dict(
                            epoch=epoch,
                            view=style,
                            start_frame=cursor,
                            first=ticks.start,
                            last=ticks[-1],
                            stride=ticks.step,
                            hold=hold,
                        )
                    )
                    if preview:
                        k = ticks[len(ticks) // 2]
                        if style == "hand":
                            k = 214
                        elif style == "net":
                            k = ticks[len(ticks) // 2 + 10]
                        shot = frame(
                            view, report, records, step, k, style, extent, ticks.step
                        )
                        shot.save(output / f"{step}-{style}-{k}.jpg", quality=95)
                        continue
                    for k in ticks:
                        shot = frame(
                            view, report, records, step, k, style, extent, ticks.step
                        )
                        if epoch is None and k == 214:
                            shot.save(output / "poster.jpg", quality=95)
                        cursor += 1
                        yield shot
                    for _ in range(hold):
                        cursor += 1
                        yield shot

        if preview:
            list(frames())
        else:
            encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-response-film",
            foot_load=report["foot_load"],
            fps=FPS,
            ball_radius_m=radius,
            chapters=[] if preview else chapters,
            frames=0
            if preview
            else sum(
                (c["last"] - c["first"]) // c["stride"] + 1 + c["hold"]
                for c in chapters
            ),
            selected=report["selected"],
            policy_sha256=report["policy_sha256"],
            history_sha256=file_sha256(history / "run.json"),
            video_sha256=None if preview else file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "history", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
