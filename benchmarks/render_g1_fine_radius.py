"""Replay diagnostic fingertip-radius errors alongside the frozen G1 controller.

Each frame shows two separately integrated plants at the same physical
instant. The original hand mesh is fixed. The green profile is the collision
shape from that column, with the same scale in both directions.
"""

import argparse
import json
from pathlib import Path

import audit_g1_fine_radius as probe
import audit_g1_substeps as court
import g1_fine_film as film
import g1_finger_section as section
import mujoco as mj
import numpy as np
import render_g1_fine_hands as hands
from audit_g1_grasp_clearance import Region
from g1_fine_film import APRICOT, FADED, MINT, WHITE, number, text
from g1_lift_storage import bundle_identity
from g1_wrist_mesh import from_poses
from PIL import Image, ImageDraw

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import TIPS, contact_name
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.hashing import file_sha256

SIZE = (880, 495)
LABELS = dict(index="食指", middle="中指", ring="无名指", little="小指")
REPEAT = 5
PAUSE = 65


def schedule(study):
    if (
        study["kind"] != "g1-fingertip-radius"
        or study["simulation_only"] is not True
        or study["integration_us"] != 500
        or study["delay_ticks"] != 0
        or study["spots"] != [s.name for s in court.SPOTS]
    ):
        raise ValueError("Expected the complete zero-delay 2 kHz radius study")
    chapters = []
    offset = 0
    for um in (20, 50, 100):
        rows = study["records"][str(um)]["shots"]
        options = [
            (i, s["probe"]["strongest"])
            for i, s in enumerate(rows)
            if s["probe"]["count"]
        ]
        if not options:
            continue
        i, event = max(options, key=lambda q: q[1]["n"])
        tick = int(event["ms"] * 2)
        digit = event["digit"]
        if tick / 2 != event["ms"] or digit not in LABELS or not 12 <= tick < 1264:
            raise ValueError("No tip close-up for the selected separation")
        label = ("左" if event["side"] == "left" else "右") + LABELS[digit]
        frames = [
            (k, REPEAT + PAUSE * (k == tick)) for k in range(tick - 12, tick + 17)
        ]
        count = sum(r for _, r in frames)
        chapters.append(
            dict(
                title=f"+{um / 1000:.2f} mm   {label}",
                label=label,
                spot=i,
                um=um,
                event=event,
                first=offset,
                stop=offset + count,
                focus=offset + 12 * REPEAT,
                frames=frames,
            )
        )
        offset += count
    if not chapters:
        raise ValueError("No confirmed loaded tip gap to illustrate")
    return chapters, offset


def capture(view, actor, group, ch, um):
    event = ch["event"]
    spot = ch["spot"]
    side, digit = event["side"], event["digit"]
    xml = actor.court_xml(court="arena")
    trial = list(court.sample(0, 0, False))[spot]
    models = []

    def compile_model(parent):
        model = probe.shifted(xml, parent, um)
        models.append(model)
        return model

    shot, trace = court.shoot(
        actor,
        trial,
        4,
        record=True,
        court="arena",
        balance=True,
        perturb_plant=compile_model,
    )
    row = group["records"][str(um)]["shots"][spot]
    if any(shot[k] != row[k] for k in shot):
        raise ArithmeticError("The diagnostic film changed the measured throw")
    (physical,) = models
    data = mj.MjData(physical)
    ball = physical.geom("ball").id
    patch = physical.geom(contact_name(side, digit)).id
    nearest = Region(view.model, side, digit)
    points = {}
    times = [t for t, _ in ch["frames"]]
    poses = trace.states[times, :43]
    centers = from_poses(view.model, poses)[:, SIDES.index(side)]
    distance, _ = nearest.nearest(centers)
    gaps = (distance - trial["radius"]) * 1000
    for t, pose, gap in zip(times, poses, gaps, strict=True):
        data.qpos[:43] = pose
        mj.mj_fwdPosition(physical, data)
        pad = 1000 * mj.mj_geomDistance(physical, data, ball, patch, 10, None)
        force = float(trace.distal_n[t, SIDES.index(side), tuple(TIPS).index(digit)])
        if um and t == 2 * event["ms"]:
            np.testing.assert_allclose(
                [pad, gap, force],
                [event["collider_mm"], event["nearest_mm"], event["n"]],
                atol=1e-8,
                rtol=0,
            )
        points[t] = pose, pad, float(gap), force
    return points


def diagram(p, scale, zero, step):
    """Parallel rays in a square metric grid with no vertical exaggeration."""
    w, h = SIZE[0], 170
    base = Image.new("RGB", (w, h), "#041620")
    d = ImageDraw.Draw(base)
    for x in range(-40, 41):
        a = w / 2 + scale * x * step
        d.line((a, 0, a, h), fill=FADED if x == 0 else film.RULE, width=1)
    for i in range(-60, 61):
        y = zero - scale * step * i
        d.line((0, y, w, y), fill=film.RULE, width=1)
    for z, color in ((p.ball, APRICOT), (p.shell, WHITE), (p.tip, MINT)):
        xs, ys = w / 2 + p.x * scale, zero - z * scale
        indices = np.flatnonzero(np.isfinite(ys))
        if not len(indices):
            continue
        for block in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if len(block) < 2:
                continue
            line = list(zip(xs[block], ys[block], strict=True))
            if color == MINT:
                for i in range(0, len(line) - 1, 8):
                    d.line(line[i : i + 6], fill=color, width=3)
            else:
                d.line(line, fill=color, width=3)
        y = ys[len(ys) // 2]
        if np.isfinite(y):
            film.dot(d, (w / 2, y), color, 4)
    return base


def frame(view, ch, t, recordings, paused):
    um = ch["um"]
    side = ch["event"]["side"]
    digit = ch["event"]["digit"]
    digits = ("ring", "little") if digit in ("ring", "little") else ("index", "middle")
    caption = "定格" if paused else "1/200 倍速"
    image, d = film.top(
        f"G1    /    CALIBRATION     {ch['spot'] + 1:02}    {court.SPOTS[ch['spot']].name}",
        f"{ch['label']}    /    指尖碰撞体半径与手模间隙",
        f"{caption}     /     {t / 2:g} ms",
        "半径偏差试验    /    步长 0.5 ms",
    )
    profiles = []
    span_mm = max(2.0, 4 * (0.3 + max(abs(v[t][1]) for v in recordings)))
    for x, shift, measurements in zip((52, 988), (0, um), recordings, strict=True):
        pose, pad, gap, force = measurements[t]
        label = (
            "导出模型" if not shift else f"对照试验    /    半径 +{shift / 1000:.2f} mm"
        )
        text(d, x, 153, label, 27, MINT if not shift else APRICOT)
        text(d, x + 534, 153, "指尖法向力", 23, FADED)
        number(d, x + 880, 153, f"{force:.4f} N", 27, WHITE, "rm")
        rgb, points = hands.hand_view(view, pose, side, digits)
        image.paste(Image.fromarray(rgb), (x, 184))
        u, v = points[digits.index(digit)]
        hands.circle(d, x + u, 184 + v, 12, APRICOT)
        p = section.profile(
            view.model,
            view.data,
            side,
            digit,
            span_mm=span_mm,
            samples=801,
            loaded=force > court.EPS_N,
            radius_offset_mm=shift * 0.001,
        )
        np.testing.assert_allclose(p.collider_mm, pad, rtol=0, atol=1e-7)
        if shift and paused:
            np.testing.assert_allclose(
                p.visible_mm, ch["event"]["radial_mm"], rtol=0, atol=1e-7
            )
        profiles.append(p)
        text(d, x, 708, "球面", 21, APRICOT)
        text(d, x + 84, 708, "可见手模", 21, WHITE)
        text(d, x + 216, 708, "碰撞体", 21, MINT)
        text(d, x, 940, "手模最近距离", 24, WHITE)
        number(
            d,
            x + 417,
            940,
            f"{gap:+.4f} mm",
            26,
            film.RED if force > court.EPS_N and gap > 0 else WHITE,
            "rm",
        )
        text(d, x + 471, 940, "碰撞体间距", 24, MINT)
        number(d, x + 878, 940, f"{pad:+.4f} mm", 26, MINT, "rm")
    bounds = [0.0] + [
        v for p in profiles for v in (p.visible_mm, p.collider_mm) if v is not None
    ]
    span = max(0.38, max(bounds) - min(bounds) + 0.12)
    scale = 150 / span
    step = next(s for s in (0.1, 0.2, 0.5, 1, 2, 5) if s * scale >= 14)
    zero = 85 + scale * (max(bounds) + min(bounds)) / 2
    for x, p in zip((52, 988), profiles, strict=True):
        text(d, x + 878, 708, f"每格 {step:g} mm", 21, FADED, anchor="rm")
        image.paste(diagram(p, scale, zero, step), (x, 729))
    film.bottom(
        d,
        "同一初态分别积分。正间距表示分开，负值表示重叠。剖面穿过碰撞法线，最近点可能在剖面外。",
        "右列仅用于测试标定偏差",
    )
    return image


def render(model, folder, study, output, *, g1=None, preview=False, ffmpeg="ffmpeg"):
    recording = file_sha256(folder / "run.json")
    doc = json.loads((folder / "run.json").read_bytes())
    group = json.loads((study / "run.json").read_bytes())
    if (
        group["recording"] != recording
        or group["frozen"] != doc["frozen"]
        or doc["frozen"] != file_sha256(model / "frozen.json")
        or doc["source"] != bundle_identity(model / "deploy")
    ):
        raise ValueError("Mismatched plant or pose reference")
    chapters, count = schedule(group)
    actor = Deployment(model / "deploy")
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        with film.camera(g1, *SIZE) as view:
            for k, ch in enumerate(chapters):
                recordings = [capture(view, actor, group, ch, v) for v in (0, ch["um"])]
                focus = 2 * ch["event"]["ms"]
                for tick, n in ch["frames"]:
                    pause = n > REPEAT
                    if preview and tick not in (
                        focus,
                        ch["frames"][0][0],
                        ch["frames"][-1][0],
                    ):
                        continue
                    image = frame(view, ch, tick, recordings, pause)
                    if pause or preview:
                        image.save(output / f"{k + 1:02}-{tick}.jpg", quality=94)
                    if not preview:
                        for _ in range(n):
                            yield image
                print(ch["title"], ch["stop"], flush=True)

    if preview:
        list(frames())
        return
    film.encode(
        output,
        frames(),
        ffmpeg,
        dict(
            kind="g1-radius-comparison",
            recording=recording,
            study=file_sha256(study / "run.json"),
            chapters=chapters,
            count=count,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "folder", "study", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--ffmpeg", default="ffmpeg")
    render(**vars(p.parse_args()))
