"""Make a silent G1 training film from the recorded pressure and wrist clearance experiment."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from record_g1_fine_grip import load
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, camera, text

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import _ring_gap
from embodiedforge.basketball.scene import RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = 1920, 1080
PHOTO = 1280, 720
PANEL = "#0f2333"
BLUE = "#82caff"
MUTED = "#7496ae"

# Clip, update, camera, caption. A chapter is sampled on the incoming
# physics clock. Variants of one case share every camera and time offset.
CHAPTERS = [
    ("nominal", 0, "wide", "完整投篮", "新策略"),
    ("carry", 0, "lift", "六指托球", "初始动作"),
    ("carry", 1, "lift", "六指托球", "第 1 次更新"),
    ("carry", 4, "lift", "六指托球", "第 4 次更新"),
    ("wrist", 0, "wrist", "避开腕壳", "调整前"),
    ("wrist", 1, "wrist", "避开腕壳", "调整后"),
    ("shoot", 0, "shoot", "右手推球", "调整前"),
    ("shoot", 1, "shoot", "右手推球", "调整后"),
    ("guide", 0, "guide", "左手撤离", "调整前"),
    ("guide", 1, "guide", "左手撤离", "调整后"),
    ("nominal", 0, "grip", "右手特写", "新策略"),
    ("rim", 0, "rim", "入筐轨迹", "调整前"),
    ("rim", 1, "rim", "入筐轨迹", "调整后"),
    ("rim", 1, "wide", "完整投篮", "调整后"),
]
# First solver index, end (exclusive), stride, common freeze index.
CUTS = {
    "wide": (0, 3800, 40, None),
    "lift": (3, 424, 4, 267),
    "wrist": (176, 652, 4, 464),
    "shoot": (840, 930, 1, 889),
    "guide": (929, 1010, 1, 967),
    "grip": (127, 1110, 6, 397),
    "rim": (2645, 3211, 5, 2795),
}


def timeline(clips):
    sections = []
    k = 0
    for number, (name, index, view, title, label) in enumerate(CHAPTERS, 1):
        c = clips[name][index]
        start, stop, stride, hold = CUTS[view]
        ticks = range(start, stop, stride)
        if (
            c.factor != 4
            or stop > len(c.load)
            or (hold is not None and hold not in ticks)
        ):
            raise ValueError("Cannot align this clip to the measured time grid")
        items = [(t, 75 if t == hold else 1) for t in ticks]
        count = sum(n for _, n in items)
        section = dict(
            number=number,
            name=name,
            update=index,
            view=view,
            title=title,
            label=label,
            first=k,
            stop=k + count,
            start_ms=c.start_ms,
            dt_ms=c.ms,
            step=stride,
            frames=items,
            focus=k + ticks.index(hold) + 37 if hold is not None else k,
        )
        sections.append((section, c))
        k += count
    return sections, k


def frame_camera(c, i, mode):
    if mode == "wide":
        return camera(c.spot)
    if mode == "rim":
        return (c.spot.angle + 58, -26, 1.20, [0.0, 0.0, RIM_HEIGHT])
    last = c.summary.get("release", len(c.poses) - 1)
    goal = c.poses[min(i, last), 36:39].copy()
    if mode == "grip":
        u = min(i / last, 1.0)
        spec = 72 - 43 * u, -9, 0.65, -0.064
    else:
        spec = {
            "lift": (33, -10, 0.49, -0.073),
            "shoot": (34, -6, 0.465, -0.12),
            "guide": (-143, -6, 0.462, +0.015),
            "wrist": (-120, -6, 0.48, -0.101),
        }[mode]
    angle, elevation, distance, dz = spec
    goal[2] += dz
    return c.spot.angle + angle, elevation, distance, goal


def signal(c, mode):
    if mode == "wide":
        return "球心高度", "m", c.poses[:, 38], (0.0, 4.0), RIM_HEIGHT
    if mode == "rim":
        return (
            "球面到篮圈的间距",
            "mm",
            1000 * _ring_gap(c.poses[:, 36:39], c.radius),
            (-20.0, 500.0),
            0.0,
        )
    if mode == "wrist":
        return "左腕外壳到球面的间距", "mm", c.details["left_shell"], (-1.0, 5.0), 0.0
    if mode == "guide":
        return "左手小指尖法向力", "N", c.load[:, 0, 3], (0.0, 18.0), None
    limit = {"lift": 2.6, "grip": 32.0, "shoot": 25.0}[mode]
    return "右手食指指尖法向力", "N", c.load[:, 1, 1], (0.0, limit), THRESHOLD_N


# A second, linear scale makes a sub-newton interruption visible on pause.
DETAIL = {
    "lift": (245, 289, (0.0, 0.56)),
    "shoot": (875, 891, (0.0, 0.7)),
    "guide": (964, 975, (0.0, 0.22)),
    "rim": (2775, 2815, (-4.0, 30.0)),
}


def panel(draw, c, ch, i, *, cut=False):
    mode = ch["view"]
    name, unit, values, span, reference = signal(c, mode)
    a = ch["frames"][0][0]
    b = ch["frames"][-1][0]
    detail = mode in DETAIL and i == CUTS[mode][-1]
    if detail:
        a, b, span = DETAIL[mode]
    curve = values[a : b + 1]
    v = values[i]
    bad = (
        (mode in {"wrist", "rim"} and v < 0)
        or ((mode == "shoot" or (detail and mode == "lift")) and v <= THRESHOLD_N)
        or (detail and mode == "guide" and v > 1.0e-6)
    )
    tint = RED if bad else MINT
    text(draw, (1390, 193), name, 26, SOFT)
    text(draw, (1390, 256), f"{v:.3f} {unit}", 56, tint, "bold")
    if not np.isfinite(curve).all() or min(curve) < span[0] or max(curve) > span[1]:
        raise ValueError(f"Check y axis {name}: {min(curve)}, {max(curve)}")
    ymax = span[1]
    text(draw, (1390, 319), f"{ymax:g} {unit}", 20, MUTED, "mono")
    if detail:
        text(draw, (1595, 319), "局部放大", 20, AMBER, "cn", "mm")
    if reference is not None:
        text(draw, (1844, 319), f"虚线    {reference:g} {unit}", 20, SOFT, "cn", "rm")
    chart(draw, curve, i - a, span, reference, tint)
    for t, x, align in [(a, 1390, "lm"), (b, 1844, "rm")]:
        text(draw, (x, 537), f"{c.time(t):.1f} ms", 20, SOFT, "mono", align)
    draw.line((1390, 567, 1844, 567), fill=SLATE, width=2)
    if cut:
        return
    if mode in {"rim", "wide"}:
        shot = c.summary["shot"]
        values = [
            ("离手速度", f"{shot['release_speed_m_s']:.2f} m/s"),
            ("出手高度", f"{shot['release_height_m']:.2f} m"),
            ("篮圈间距下界", f"{shot['clearance_lower_mm']:.2f} mm"),
            (
                "投篮结果",
                "空心命中" if shot["swish"] else "碰圈命中" if shot["made"] else "未中",
            ),
        ]
        for j, (label, val) in enumerate(values):
            y = 612 + 65 * j
            text(draw, (1390, y), label, 24, SOFT)
            color = AMBER if j >= 2 and not shot["swish"] else MINT if j == 3 else PALE
            text(draw, (1844, y), val, 27, color, "cn" if j == 3 else "mono", "rm")
    else:
        forces = c.load[i]
        text(draw, (1390, 611), "指尖法向力   /   N", 23, SOFT)
        for x, t, clr in [(1690, "左手", BLUE), (1844, "右手", AMBER)]:
            text(draw, (x, 611), t, 23, clr, "cn", "rm")
        for j, (idx, key) in enumerate(
            [(1, "食指"), (0, "中指"), (2, "无名指"), (3, "小指")][: forces.shape[1]]
        ):
            y = 662 + 49 * j
            text(draw, (1390, y), key, 24, PALE)
            for s, x, tint in [(0, 1690, BLUE), (1, 1844, AMBER)]:
                value = forces[s, idx]
                text(
                    draw,
                    (x, y),
                    f"{value:.3f}",
                    25,
                    tint if value > 1e-6 else MUTED,
                    "mono",
                    "rm",
                )


def chart(draw, curve, at, span, ref, tint):
    lo, hi = span

    def y(v):
        return 496 - 149 * (v - lo) / (hi - lo)

    xx = np.linspace(1392, 1842, len(curve))
    path = list(zip(xx.tolist(), y(curve).tolist(), strict=True))
    for x in (1392, 1542, 1692, 1842):
        draw.line((x, 347, x, 496), fill=SLATE, width=2)
    draw.line((1392, 496, 1842, 496), fill=SLATE, width=2)
    if ref is not None:
        for x in range(1392, 1841, 13):
            draw.line((x, y(ref), x + 6, y(ref)), fill=RED, width=2)
    draw.line(path, fill=MUTED, width=3)
    if at:
        draw.line(path[: at + 1], fill=tint, width=4, joint="curve")
    x, z = path[at]
    draw.line((x, 347, x, 496), fill=PALE, width=1)
    draw.ellipse((x - 7, z - 7, x + 7, z + 7), fill=tint, outline=INK, width=2)


def contact_cut(view, c, ch, i, output):
    """Cut the true STL and patch on the current view's collision normal."""
    from audit_g1_hands import Surface
    from render_g1_contact_section import outline, section

    from embodiedforge.basketball.hand_geometry import TIPS, contact_name

    mode = ch["view"]
    housing = mode == "wrist"
    side = "left" if mode in {"guide", "wrist"} else "right"
    part = "plate_guard" if housing else "little" if mode == "guide" else "index"
    m = view.model
    np.testing.assert_allclose(view.data.qpos, c.poses[i], atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(view.ball_radius, c.radius, atol=1.0e-12, rtol=0.0)
    surface = Surface(m, side, housing=housing)
    cut = section(
        m,
        view.data,
        surface,
        m.geom(contact_name(side, part)).id,
        ball_radius=c.radius,
        housing=housing,
    )
    force = None
    if not housing:
        s = int(side == "right")
        digit = list(TIPS).index(part)
        force = float(c.load[i, s, digit])
        if mode != "lift" and force > 1.0e-6:
            np.testing.assert_allclose(
                c.details["points"][i, s, digit],
                [cut.gap, cut.collider_gap],
                rtol=0.0,
                atol=1.0e-8,
            )
    picture = outline(cut, 92, -0.16, size=(896, 344))
    item = output / f"cut-{ch['number']:02d}.png"
    picture.save(item)
    ch["section"] = dict(
        side=side,
        part=part,
        tick=i,
        mesh_mm=cut.gap,
        patch_mm=cut.collider_gap,
        tip_n=force,
        path=item.name,
        sha256=file_sha256(item),
    )
    return picture


def frozen_panel(result, draw, ch, picture):
    data = ch["section"]
    text(
        draw,
        (1390, 596),
        "腕壳剖面" if data["part"] == "plate_guard" else "指尖剖面",
        22,
        SOFT,
    )
    for x, word, color in [
        (1550, "球面", AMBER),
        (1648, "外观", PALE),
        (1744, "碰撞体", BLUE),
    ]:
        draw.line((x, 596, x + 16, 596), fill=color, width=5)
        text(draw, (x + 24, 596), word, 20, color)
    result.paste(picture.resize((448, 172), Image.Resampling.LANCZOS), (1393, 619))
    for x, title, key, tint in [
        (1390, "外观", "mesh_mm", PALE),
        (1623, "碰撞体", "patch_mm", BLUE),
    ]:
        text(draw, (x, 826), title, 20, tint)
        text(draw, (x + 218, 826), f"{data[key]:+.3f} mm", 21, tint, "mono", "rm")


def frame(view, c, ch, i, paused, output):
    mode = ch["view"]
    result = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(result)
    t = c.time(i)
    training = mode == "lift"
    text(
        draw,
        (38, 43),
        "G1    /    " + ("APG" if training else "ONNX   ·   SIM"),
        25,
        MINT,
        "bold",
    )
    text(draw, (36, 97), ch["title"], 44)
    tlabel = "训练窗口" if training else "球场仿真"
    text(draw, (303, 98), tlabel + "    /    " + ch["label"], 30, SOFT)
    text(draw, (1276, 87), f"{t:.1f} ms", 36, PALE, "mono", "rm")
    badge = (
        "定格"
        if paused
        else (
            "原速" if mode == "wide" else f"{0.001 * c.ms * ch['step'] * FPS:.3f} 倍速"
        )
    )
    text(draw, (1388, 86), badge, 28, AMBER if paused else MINT)
    text(
        draw,
        (1882, 86),
        f"{ch['number']:02d}  /  {len(CHAPTERS):02d}",
        27,
        SOFT,
        "mono",
        "rm",
    )
    record = SimpleNamespace(states=c.poses[None])
    image = view.frame(record, i, [0], camera=frame_camera(c, i, mode), draw_net=False)
    result.paste(Image.fromarray(image), (36, 145))
    draw.rounded_rectangle((1348, 145, 1884, 865), 18, fill=PANEL)
    cut = paused and mode != "rim"
    panel(draw, c, ch, i, cut=cut)
    if cut:
        picture = contact_cut(view, c, ch, i, output)
        frozen_panel(result, draw, ch, picture)
    draw.line((35, 864, 1315, 864), fill=SLATE, width=4)
    first = ch["frames"][0][0]
    end = ch["frames"][-1][0]
    x = int(1279 * (i - first) / (end - first))
    draw.line((35, 864, 35 + x, 864), fill=MINT, width=4)
    text(draw, (38, 919), f"{c.spot.distance:.2f} m", 33, PALE, "bold")
    text(draw, (225, 919), f"物理步长  {c.ms:g} ms     /     电机  500 Hz", 25, SOFT)

    data = c.summary
    shot = data.get("shot", {})
    if training:
        count = data["weak"]
        text(
            draw,
            (1279, 919),
            f"组内承力不足    {count}  /  {data['size']} 球",
            26,
            AMBER if count else MINT,
            "cn",
            "rm",
        )
        info = [
            ("连续六指托球", f"{data['six_longest_ms']:.1f} ms"),
            ("最佳 150 ms 内最小力", f"{data['six_n']:.3f} N"),
        ]
        note = "左右手各取食指、中指和无名指。六个指尖同时超过 0.10 N，才累计连续托球时间。"
    else:
        text(
            draw,
            (1279, 919),
            f"电机延迟    {2 * c.trial['delay']} ms",
            26,
            SOFT,
            "cn",
            "rm",
        )
        if mode == "wrist":
            note = "曲线按左腕外壳的可见三角面测量。负值表示球面与外壳重叠，护罩碰撞力另计。"
            info = [
                ("双腕最小间距", f"{min(data['shell_mm'].values()):.3f} mm"),
                ("护罩峰值受力", f"{shot['peak_guard_n']:.2f} N"),
            ]
        elif mode == "shoot":
            note = "看右手食指卸力时，中指是否仍在托球。统计从抬手到推球结束，两指各自的法向力。"
            info = [
                ("两指中最低承力", f"{shot['hold']['pair_n']:.3f} N"),
                ("低于或等于 0.10 N", f"{shot['hold']['pair_missing_ms']:.1f} ms"),
            ]
        elif mode == "guide":
            note = "观察左手小指。辅助手完全卸力后，再次碰到球才计为回碰。"
            info = [
                ("左手回碰次数", str(shot["guide_recontacts"])),
                ("左手当前总力", f"{c.details['regions'][i, 0].sum():.3f} N"),
            ]
        elif mode == "grip":
            note = "固定橡胶手指靠指尖承力，掌心和拇指仍有间隙。右侧读数取可见表面到球面的距离。"
            info = [
                (
                    title,
                    f"{c.details[key][i]:.2f} mm" if i < data["release"] else "已离手",
                )
                for title, key in [
                    ("右掌心间距", "right_palm"),
                    ("右拇指间距", "right_thumb"),
                ]
            ]
        else:
            note = (
                "曲线显示各物理步的瞬时间距。篮圈间距下界还计入两个采样点之间的运动。"
                if mode == "rim"
                else "从初始姿态连续仿真。篮圈和篮板参与碰撞，未安装柔性篮网。"
            )
            info = [
                ("离手时刻", f"{shot['release_ms']:.1f} ms"),
                ("电机峰值需求", f"{100 * shot['peak_demand_fraction']:.2f}%"),
            ]
    warn = (
        (mode == "wrist" and min(data["shell_mm"].values()) < 0)
        or (mode == "guide" and shot["guide_recontacts"])
        or (mode == "shoot" and shot["hold"]["pair_n"] <= THRESHOLD_N)
        or (training and data["six_longest_ms"] < 150)
    )
    for j, (title, val) in enumerate(info):
        y = 921 + 69 * j
        text(draw, (1391, y), title, 22, SOFT)
        text(
            draw,
            (1844, y),
            val,
            26,
            (RED if warn else MINT) if j == 0 else PALE,
            "cn" if val == "已离手" else "mono",
            "rm",
        )
    if cut:
        note = (
            "左腕曲线取外壳最近点。剖面沿护罩法线测量同一时刻的局部间距，负号表示重叠。"
            if mode == "wrist"
            else "剖面沿指尖碰撞体法线切开。负号表示球面压入，正号表示有间隙，接触力看右上角。"
        )
    text(draw, (38, 1004), note, 25, SOFT)
    return result


def render(recording, output, *, g1=None, preview=False, ffmpeg="ffmpeg"):
    clips, doc = load(recording)
    sections, n = timeline(clips)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        active = None
        renderer = None
        try:
            for section, c in sections:
                if active != c.radius:
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    renderer = View(
                        g1,
                        *PHOTO,
                        form="adaptive",
                        inscribed=True,
                        middle_capsule=True,
                        distal_capsules=HandFit.RUBBER,
                        ball_radius=c.radius,
                    )
                    active = c.radius
                print(
                    section["number"],
                    section["view"],
                    section["first"],
                    section["stop"],
                    flush=True,
                )
                items = section["frames"]
                selected = {q for q, (_, count) in enumerate(items) if count > 1}
                if not selected:
                    selected.add(len(items) // 2)
                for seq, (i, repeat) in enumerate(items):
                    if preview and seq not in selected:
                        continue
                    picture = frame(renderer, c, section, i, repeat > 1, output)
                    if preview:
                        picture.save(
                            output / f"ch{section['number']:02d}-{i}.jpg", quality=94
                        )
                    else:
                        if section["number"] == 4 and repeat > 1:
                            picture.save(output / "poster.jpg", quality=96)
                        for _ in range(repeat):
                            yield picture
        finally:
            if renderer is not None:
                renderer.close()

    if preview:
        list(frames())
        return
    encoder = shutil.which(ffmpeg)
    if encoder is None:
        raise FileNotFoundError(ffmpeg)
    with closing(frames()) as stream:
        encode_frames(output, FPS, encoder, stream, SIZE)
    write_json(
        output / "film.json",
        dict(
            frozen=doc["frozen"],
            recording=file_sha256(recording / "run.json"),
            kind="g1-fine-grip-training",
            simulation_only=True,
            fps=FPS,
            size=SIZE,
            count=n,
            chapters=[s for s, c in sections],
            cases=doc["clips"],
            sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--ffmpeg", default="ffmpeg")
    render(**vars(p.parse_args()))
