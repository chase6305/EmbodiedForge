"""Render synchronized court motion and APG measurements from two G1 policies."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from record_g1_fine_margin import load
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, camera, text

from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = 1920, 1080
PHOTO = 896, 504
PANEL = "#102333"
PROGRAM = [
    (
        "hoop",
        "wide",
        "同一次投篮",
        "先看完整动作。两边从同一状态起步，使用相同的球、噪声和指令延迟。",
    ),
    (
        "training",
        "hand",
        "右腕需求超限",
        "同一个训练窗口，提前避让已开启。用 51 个窗口训练，右腕偏航电机的峰值需求回到限制内。",
    ),
    (
        "separate",
        "hand",
        "右腕留出间距",
        "放慢看抬球。曲线测量球面与可见腕壳的最近距离，负数表示模型发生重叠。",
    ),
    (
        "guard",
        "hand",
        "左腕护罩卸力",
        "提前避让后，左腕护罩已经卸力，外壳仍有少量重叠。下方分别列出间距与护罩受力。",
    ),
    (
        "limit",
        "hand",
        "右腕仍然碰球",
        "这个例子里两版都未能避开篮球。右侧峰值受力降低，最深重叠时的瞬时力反而更高。",
    ),
    (
        "hoop",
        "ring",
        "擦圈变空心",
        "回看开头这次投篮。球面与篮圈的几何间距接近零时，直接核对物理碰撞记录。",
    ),
    (
        "support",
        "hand",
        "六指未持续达标",
        "右手食指承力偏低。六个指尖都要持续超过 0.1 N 达 150 毫秒，六指总力大也可能有单指卸力。",
    ),
    (
        "rim",
        "ring",
        "空心变擦圈",
        "另一条新增预警。两球都命中，提前避让版碰到篮圈。两条新增预警都来自未参与训练的样本。",
    ),
    (
        "rim",
        "wide",
        "复测投篮全景",
        "同一条复测轨迹，按实速播放。手指使用固定姿态和分段碰撞体，尚未在实机验证。",
    ),
]
FOCUS = {
    "training": 88,
    "separate": 418,
    "guard": 364,
    "limit": 287,
    "hoop": 2846,
    "support": 531,
    "rim": 3056,
}


def timeline(doc, arrays):
    chapters = []
    offset = 0
    for number, (name, mode, title, note) in enumerate(PROGRAM, 1):
        info = doc["pairs"][name]
        n = arrays[name]["signal"].shape[1]
        if mode == "wide":
            ticks = range(0, n, 40)
            hold = None
        else:
            hold = FOCUS[name]
            stride = 3 if mode == "ring" else 2 if name == "support" else 1
            ticks = range(hold - 60 * stride, hold + 61 * stride, stride)
        if (
            not len(ticks)
            or ticks[0] < 0
            or ticks[-1] >= n
            or (hold is not None and hold not in ticks)
        ):
            raise ValueError("Frame outside native recording")
        frames = [(i, 100 if i == hold else 1) for i in ticks]
        count = sum(q for _, q in frames)
        focus = offset + (ticks.index(hold) if hold is not None else len(ticks) // 2)
        chapters.append(
            dict(
                number=number,
                name=name,
                mode=mode,
                title=title,
                note=note,
                first=offset,
                stop=offset + count,
                focus=focus,
                frames=frames,
                stride=ticks.step,
                start_ms=info["start_ms"],
                hold=hold,
            )
        )
        offset += count
    return chapters, offset


def specs(name, mode, s, e):
    if mode == "wide":
        return e, "球心高度", "m", RIM_HEIGHT, (0, 4.1)
    if mode == "ring":
        return s, "球面到篮圈", "mm", 0, (-4, 48)
    if name == "training":
        return s, "右腕偏航需求", "%", 100, (30, 106)
    if name == "support":
        return s, "六指最小力", "N", 0.1, (0.075, 0.28)
    return s, ("左" if name == "guard" else "右") + "腕壳间距", "mm", 0, (-0.4, 0.85)


def graph(draw, left, series, i, limits, ref, first, last, color):
    # Keep the same scale on both views. Always display every native
    # sample in the chart, independently of the stride used for the video.
    lo, hi = limits
    width = 820

    def x(j):
        return left + round((j - first) * width / (last - first))

    def y(v):
        return 905 - round((max(lo, min(hi, v)) - lo) * 116 / (hi - lo))

    for v in (lo, ref, hi):
        draw.line(
            (left, y(v), left + width, y(v)), fill=SOFT if v == ref else SLATE, width=2
        )
        if v == ref or abs(y(v) - y(ref)) >= 19:
            text(draw, (left - 10, y(v)), f"{v:g}", 15, SOFT, "mono", "rm")
    draw.line([(x(j), y(series[j])) for j in range(first, last + 1)], color, width=3)
    draw.line((x(i), 783, x(i), 911), PALE, width=2)
    u, v = x(i), y(series[i])
    draw.ellipse((u - 7, v - 7, u + 7, v + 7), fill=PALE, outline=INK, width=1)


def shot_result(shot):
    return "空心" if shot["swish"] else "擦圈命中" if shot["made"] else "未中"


def detail(name, mode, detail, s, e, i):
    if name == "training":
        return f"六指最小力   {e[i]:.3f} N", f"窗口峰值   {max(s):.2f}%"
    if mode in ("ring", "wide"):
        return (
            f"最近间距   {min(s):+.3f} mm"
            if mode == "wide"
            else f"球心高度   {e[i]:.3f} m",
            shot_result(detail["shot"]),
        )
    if name == "support":
        keep = detail["shot"]["hold"]["six_longest_ms"]
        return f"六指法向力之和   {e[i]:.2f} N", f"最长连续承力   {keep:.1f} ms"
    return (
        f"护罩受力   {e[i]:.3f} N",
        f"最近   {min(s):+.3f} mm     峰值   {max(e):.2f} N",
    )


def section_panel(view, ch, info, i, k, image, draw, x, output):
    """Measure along the current physical collider normal, in both scenes."""
    from audit_g1_hands import Surface
    from render_g1_contact_section import BLUE, outline, section

    from embodiedforge.basketball.hand_geometry import TIPS, contact_name
    from embodiedforge.basketball.scene import SIDES

    housing = ch["name"] != "support"
    if housing:
        part = "plate_guard"
        side = info["side"]
        title = "腕壳"
    else:
        side, digit = divmod(info["details"][k]["weakest"][i], 3)
        part = list(TIPS)[digit]
        title = {"middle": "中指", "index": "食指", "ring": "无名指"}[part]
    title = ("右" if side else "左") + title
    model = view.model
    hand = Surface(model, SIDES[side], housing=housing)
    cut = section(
        model,
        view.data,
        hand,
        model.geom(contact_name(SIDES[side], part)).id,
        ball_radius=view.ball_radius,
        housing=housing,
    )
    pic = outline(cut, 136, -0.15, size=(824, 512))
    path = output / f"cut-{ch['number']:02d}-{k}.png"
    pic.save(path)
    ch.setdefault("sections", []).append(
        dict(
            side=SIDES[side],
            part=part,
            tick=i,
            mesh_mm=cut.gap,
            patch_mm=cut.collider_gap,
            path=path.name,
            sha256=file_sha256(path),
        )
    )
    # Crop the frozen native view without reprojecting the robot.
    cropped = image.crop((x + 220, 200, x + 674, 704))
    image.paste(cropped, (x, 200))
    left = x + 465
    draw.rectangle((x + 454, 200, x + 896, 704), fill=INK)
    draw.rounded_rectangle((left, 200, x + 896, 704), 16, fill=PANEL)
    text(draw, (left + 18, 235), title + "剖面", 26, PALE)
    text(draw, (x + 880, 235), "沿碰撞体法线", 20, SOFT, "cn", "rm")
    for delta, color, word in [
        (16, AMBER, "球面"),
        (135, PALE, "外观"),
        (260, BLUE, "碰撞体"),
    ]:
        draw.line((left + delta, 285, left + delta + 21, 285), color, width=5)
        text(draw, (left + delta + 30, 285), word, 20, color)
    image.paste(pic.resize((412, 256), Image.Resampling.LANCZOS), (left + 9, 310))
    for j, (tag, val, color) in enumerate(
        [("外观到球面", cut.gap, PALE), ("碰撞体到球面", cut.collider_gap, BLUE)]
    ):
        y = 605 + 58 * j
        text(draw, (left + 18, y), tag, 22, color)
        text(draw, (x + 878, y), f"{val:+.3f} mm", 24, color, "mono", "rm")


def frame(view, ch, data, info, i, paused, output):
    image = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(image)
    mode = ch["mode"]
    name = ch["name"]
    sample = SimpleNamespace(states=data["poses"])
    spot = Spot(**info["trial"]["spot"])
    if mode == "wide":
        cam = camera(spot)
    elif mode == "ring":
        cam = (spot.angle + 58, -26, 1.2, [0.0, 0.0, RIM_HEIGHT])
    else:
        goal = sample.states[:, i, 36:39].mean(axis=0)
        goal[2] -= 0.085 if name != "guard" else 0.102
        cam = (spot.angle + (-120 if name == "guard" else 40), -6, 0.51, goal)
    label = (
        "训练窗口"
        if name == "training"
        else "独立复测"
        if info["study"] == "fresh"
        else "诊断复测"
    )
    text(
        d,
        (44, 39),
        f"G1   /   {'APG' if name == 'training' else 'ONNX'}   ·   SIM      {ch['number']:02}   /   {len(PROGRAM):02}",
        23,
        MINT,
        "bold",
    )
    text(d, (44, 94), ch["title"], 43)
    text(
        d,
        (454, 96),
        f"{label}     {info['index']} / {info['slot']}     ·     {spot.distance:.2f} m",
        26,
        SOFT,
    )
    speed = (
        "定格"
        if paused
        else "实速"
        if mode == "wide"
        else f"{ch['stride'] / 40:g} 倍速"
    )
    text(d, (1550, 87), speed, 29, AMBER if paused else SOFT, "cn", "rm")
    text(d, (1874, 85), f"{info['start_ms'] + 0.5 * i:.1f} ms", 39, PALE, "mono", "rm")
    text(
        d,
        (1874, 37),
        f"仿真步长  0.5 ms    /    电机  500 Hz    /    队列  {2 * info['trial']['delay']} ms",
        21,
        SOFT,
        "cn",
        "rm",
    )
    for k, (x, color) in enumerate([(44, AMBER), (980, MINT)]):
        s, e = data["signal"][k], data["extra"][k]
        seq, metric, unit, ref, span = specs(name, mode, s, e)
        draw_label = (
            ["更新前", "第 4 次更新"] if name == "training" else ["主版", "提前避让"]
        )[k]
        title = (["APG   00", "APG   04"] if name == "training" else ["D17", "D18"])[k]
        text(d, (x, 164), title, 27, color, "bold")
        text(d, (x + 155, 164), draw_label, 29, PALE)
        text(
            d,
            (x + 896, 164),
            f"{metric}     {seq[i]:.3f} {unit}",
            30,
            RED
            if (
                seq[i] > ref if name == "training" else seq[i] <= ref and mode != "wide"
            )
            else PALE,
            "cn",
            "rm",
        )
        pix = view.frame(sample, i, [k], camera=cam, draw_net=False)
        image.paste(Image.fromarray(pix), (x, 200))
        if paused and mode == "hand" and name != "training":
            np.testing.assert_allclose(
                view.data.qpos, sample.states[k, i], atol=1.0e-12, rtol=0
            )
            section_panel(view, ch, info, i, k, image, d, x, output)
        d.rounded_rectangle((x, 716, x + 896, 937), 16, fill=PANEL)
        a, b = detail(
            name,
            mode,
            info["details"][k if name != "training" else -1 if k else 0],
            s,
            e,
            i,
        )
        text(d, (x + 20, 749), a, 24, PALE)
        text(d, (x + 875, 749), b, 24, color, "cn", "rm")
        start, end = ch["frames"][0][0], ch["frames"][-1][0]
        if paused:
            half = 24 if mode == "ring" else 38
            start, end = i - half, i + half
            span = {
                "training": (75, 103.5),
                "hoop": (-1, 18),
                "rim": (-2.5, 18),
                "support": (0.08, 0.17),
            }.get(name, (-0.34, 0.40))
        graph(d, x + 56, seq, i, span, ref, start, end, color)
    text(d, (44, 979), ch["note"], 27, PALE)
    desc = (
        "剖面测局部间距，负号表示重叠"
        if paused and ch.get("sections")
        else "定格时放大局部曲线"
        if paused
        else "曲线显示当前片段"
    )
    text(
        d,
        (44, 1034),
        f"{desc}，纵轴超出范围时截断显示。白线标出同步时刻，数值保留实测大小。",
        21,
        SOFT,
    )
    text(
        d,
        (1874, 1034),
        f"{info['start_ms'] + 0.5 * start:.1f}   —   {info['start_ms'] + 0.5 * end:.1f} ms",
        22,
        SOFT,
        "mono",
        "rm",
    )
    return image


def render(recording, output, *, g1=None, preview=False, ffmpeg="ffmpeg"):
    doc, arrays = load(recording)
    chapters, count = timeline(doc, arrays)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        for ch in chapters:
            num = ch["number"]
            name = ch["name"]
            info = doc["pairs"][name]
            print(num, name, ch["mode"], ch["first"], ch["stop"], flush=True)
            with closing(
                View(
                    g1,
                    *PHOTO,
                    form="adaptive",
                    inscribed=True,
                    middle_capsule=True,
                    distal_capsules=HandFit.RUBBER,
                    ball_radius=info["trial"]["radius"],
                )
            ) as view:
                for j, (tick, repeat) in enumerate(ch["frames"]):
                    if preview and j not in (len(ch["frames"]) // 2,):
                        continue
                    im = frame(view, ch, arrays[name], info, tick, repeat > 1, output)
                    if preview:
                        im.save(output / f"ch{num}.jpg", quality=94)
                        continue
                    if num == 3 and repeat > 1:
                        im.save(output / "poster.jpg", quality=96)
                    for _ in range(repeat):
                        yield im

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
            kind="g1-margin-training",
            simulation_only=True,
            recording=file_sha256(recording / "run.json"),
            frozen=doc["frozen"],
            parent=doc["parent"],
            fps=FPS,
            count=count,
            size=SIZE,
            chapters=chapters,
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
