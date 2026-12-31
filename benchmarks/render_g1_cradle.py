"""Compare three fingers during two G1 lifts on identical video and physics clocks."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from audit_g1_patches import radial_gap
from g1_finger_loads import LIFT, SUPPORT, THRESHOLD_N, lift_loads
from PIL import Image, ImageDraw
from render_g1_contact_shapes import measurements
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS, END = 50, grip_history.START
PANES = (40, 978)
VIDEO = (900, 552)
DIGITS = SUPPORT
LABEL = ("食指", "中指", "无名指")
COLOR = ("#75c7ff", AMBER, MINT)
THRESHOLD = THRESHOLD_N
WINDOW = LIFT
SHOT = next(i for i, s in enumerate(SPOTS) if s.name == "R-Elbow")


def samples(root, index):
    clip = load_recording(root / "arena")
    if (
        not clip.smooth
        or clip.run["court"] != "arena"
        or clip.run["policy_sha256"] != file_sha256(root / "deploy/policy.onnx")
        or clip.run["court_sha256"] != file_sha256(root / "deploy/court.xml")
    ):
        raise ValueError("Expected a verified progressive rubber arena recording")
    contacts = measurements(root, clip, index)[1]
    key = [[contact_name(s, p) for p in DIGITS] for s in SIDES]
    loads = np.array(
        [
            [[contacts.get(t, {}).get(n, 0.0) for n in names] for names in key]
            for t in range(END)
        ]
    )
    return clip, index, loads


class Lift:
    def __init__(self, view, clip, idx, loads):
        self.clip, self.i = clip, idx
        self.loads = loads
        self.gaps = np.empty_like(loads)
        self.world = np.empty((*loads.shape, 3))
        self.ball = clip.states[idx, :END, 36:39]
        model, data = view.model, view.data
        hands = [Surface(model, side) for side in SIDES]
        ids = [[model.geom(contact_name(s, p)).id for p in DIGITS] for s in SIDES]
        for k, ball in enumerate(self.ball):
            data.qpos[:] = clip.states[idx, k, : model.nq]
            mj.mj_fwdPosition(model, data)
            for j, hand in enumerate(hands):
                for f, g in enumerate(ids[j]):
                    center = nearest_cap(model, data, g, ball)
                    self.world[k, j, f] = center
                    self.gaps[k, j, f] = radial_gap(
                        model, data, hand.geom, g, ball, ball_radius=view.ball_radius
                    )
        if (
            not np.isfinite(self.gaps).all()
            or (self.gaps[self.loads > THRESHOLD] > 1e-5).any()
        ):
            raise ValueError("Loaded tip has no visible contact")

    def report(self):
        active = (self.loads[WINDOW] > THRESHOLD).sum(axis=-1)
        return dict(
            policy_sha256=self.clip.run.get("policy_sha256"),
            recording_sha256=self.clip.run.get("recordings", {})
            .get("policy", {})
            .get("sha256"),
            digit_support=lift_loads(self.clip.hand_region_loads_n[self.i]),
            three_tips_ms=(DT * 1000 * (active == 3).sum(0)).tolist(),
            two_or_more_ms=(DT * 1000 * (active >= 2).sum(0)).tolist(),
            peak_tip_n=self.loads.max(0).tolist(),
            peak_hand_n=self.clip.hand_region_loads_n[self.i, :END]
            .sum(-1)
            .max(0)
            .tolist(),
            peak_gap_mm=self.gaps[WINDOW].max(0).tolist(),
            load_n=self.loads.tolist(),
            signed_mesh_mm=self.gaps.tolist(),
        )


def timeline():
    # All ranges are inclusive. Every adjacent step in a moving close-up is 2 ms.
    yield 1, 0, 0, 33
    yield 1, 1, 18, 52
    yield 1, 19, 92, 80
    yield 1, 93, 144, 50
    yield 1, 145, 219, 44
    yield 0, 0, 19, 33
    yield 0, 20, 99, 73
    yield 0, 100, 155, 61
    yield 0, 156, 219, 33


def camera(pair, hand, k, az=None, el=None, distance=0.393):
    # Common moving optical centre, including the same look-at offset for both panels.
    center = np.mean([t.world[k, hand].mean(0) for t in pair], axis=0)
    center[2] -= 0.014
    heading = (46 if hand else 212) if az is None else az
    elevation = (-12 if hand else 5) if el is None else el
    return SPOTS[SHOT].angle + heading, elevation, distance, center


def chart(draw, left, signals, gaps, k, *, threshold=THRESHOLD):
    for i, tint in enumerate(COLOR):
        x0 = left + 147
        x1 = left + 513
        y = 827 + i * 66
        active = signals[k, i] > threshold
        text(draw, (left + 8, y), LABEL[i], 26, PALE)
        draw.ellipse(
            (left + 105, y - 8, left + 121, y + 8),
            fill=tint if active else INK,
            outline=tint,
            width=2,
        )

        pts = [
            (round(x0 + (x1 - x0) * j / (END - 1)), round(y + 19 - f * 1.86))
            for j, f in enumerate(signals[:, i])
        ]
        draw.line((x0, y + 19, x1, y + 19), fill="#294253", width=2)
        draw.line(pts, fill="#506d81", width=3)
        if k:
            draw.line(pts[: k + 1], fill=tint, width=3, joint="curve")
        x, cy = pts[k]
        draw.line((x, y - 25, x, y + 21), fill=PALE, width=1)
        draw.ellipse((x - 5, cy - 5, x + 5, cy + 5), fill=tint)
        text(
            draw,
            (left + 692, y),
            f"{signals[k, i]:5.2f}",
            31,
            tint if active else SOFT,
            "mono",
            "rm",
        )
        text(draw, (left + 885, y), f"{gaps[k, i]:+.2f}", 31, PALE, "mono", "rm")
    text(draw, (left + 8, 762), "指尖", 23, SOFT)
    text(draw, (x0, 762), "起手", 21, SOFT)
    text(draw, (x1, 762), "438 ms", 20, SOFT, "mono", "rm")
    text(draw, (left + 692, 762), "法向力  N", 23, SOFT, anchor="rm")
    text(draw, (left + 885, 762), "表面间隙  mm", 23, SOFT, anchor="rm")


def frame(v, pair, j, k, *, hold=False, cam=None):
    if cam is None:
        cam = camera(pair, j, k)
    panels = []
    for i, lift in enumerate(pair):
        label = "调整前" if i == 0 else "三指托球训练后"
        panels.append((lift, j, cam, label, None))
    return contact_panels(
        v,
        panels,
        k,
        hold,
        "托球接触",
        "右手" if j else "左手",
        "同一机位    /    三指同时承力时长按 60–330 ms 统计",
    )


def contact_panels(v, panels, k, hold, title, phase, caption, *, threshold=THRESHOLD):
    img = Image.new("RGB", (1920, 1080), INK)
    d = ImageDraw.Draw(img)
    text(d, (40, 51), title, 42)
    text(d, (263, 53), phase, 31, MINT)
    text(
        d,
        (958, 53),
        caption,
        24,
        SOFT,
        anchor="mm",
    )
    text(d, (1645, 54), "定格" if hold else "0.1×", 26, SOFT, anchor="rm")
    text(d, (1880, 51), f"{round(k * DT * 1000):03d} ms", 34, PALE, "mono", "rm")
    d.line((40, 94, 1878, 94), SLATE, 2)
    for (lift, j, cam, label, metric), x in zip(panels, PANES, strict=True):
        score = int((lift.loads[k, j] > threshold).sum())
        text(d, (x + 6, 135), label, 30)
        together = round(
            np.all(lift.loads[WINDOW, j] > threshold, axis=-1).sum() * DT * 1000
        )
        text(
            d, (x + 435, 135), metric or f"三指共 {together} ms", 24, SOFT, anchor="mm"
        )
        text(
            d,
            (x + 892, 135),
            f"{score} / 3  指承力",
            26,
            MINT if score == 3 else SOFT,
            anchor="rm",
        )
        photo = Image.fromarray(v.frame(lift.clip, k, [lift.i], camera=cam))
        if hold:
            overlay = ImageDraw.Draw(photo)
            for f, pt in enumerate(lift.world[k, j]):
                tx, ty = v.project(pt)
                color = COLOR[f]
                for r, pen, w in [(11, INK, 7), (11, color, 4)]:
                    overlay.ellipse(
                        (tx - r, ty - r, tx + r, ty + r), outline=pen, width=w
                    )
        img.paste(photo, (x, 175))
        chart(d, x, lift.loads[:, j], lift.gaps[:, j], k, threshold=threshold)
    d.line((40, 1000, 1878, 1000), SLATE, 2)
    text(
        d,
        (40, 1037),
        f"定格圆环标记指尖投影位置。实心点表示法向力大于 {threshold:g} N。",
        22,
        SOFT,
    )
    text(
        d,
        (1877, 1037),
        "正值表示留有间隙，负值表示仿真软接触重叠。",
        22,
        SOFT,
        anchor="rm",
    )
    return img


def render(previous, current, output, *, g1=None, preview=False):
    output.mkdir(exist_ok=False, parents=True)
    chapters = []
    total = 0
    with closing(
        View(g1, *VIDEO, form="adaptive", broadcast=True, inscribed=True)
    ) as view:
        pair = [Lift(view, *samples(r, SHOT)) for r in (previous, current)]
        before, after = (entry.clip for entry in pair)
        if before.cradle or not after.cradle:
            raise ValueError(
                "Expected progressive pickup followed by three-finger pickup"
            )
        np.testing.assert_array_equal(before.states[SHOT, 0], after.states[SHOT, 0])
        np.testing.assert_array_equal(
            before.commands[SHOT, :END, :12], after.commands[SHOT, :END, :12]
        )
        if preview:
            for hand, k in ((1, 18), (1, 92), (1, 144), (0, 99), (0, 155)):
                frame(view, pair, hand, k, hold=True).save(
                    output / f"{hand}-{k}.jpg", quality=96
                )
            return

        def frames():
            nonlocal total
            for hand, start, stop, n in timeline():
                chapter = dict(
                    hand=SIDES[hand],
                    first=start,
                    focus=stop,
                    start_frame=total,
                    hold_frames=n,
                    focus_frame=total + stop - start + 1,
                )
                chapters.append(chapter)
                for tick in range(start, stop + 1):
                    yield frame(view, pair, hand, tick)
                    total += 1
                still = frame(view, pair, hand, stop, hold=True)
                if stop == 92:
                    still.save(output / "poster.jpg", quality=96)
                yield from (still for _ in range(n))
                total += n

        encode_frames(
            output, FPS, shutil.which("ffmpeg") or "ffmpeg", frames(), (1920, 1080)
        )
    write_json(
        output / "run.json",
        dict(
            kind="g1-three-tip-lift",
            hands=list(SIDES),
            digits=list(DIGITS),
            shot=SPOTS[SHOT].name,
            threshold_n=THRESHOLD,
            window_ticks=[WINDOW.start, WINDOW.stop],
            before=pair[0].report(),
            after=pair[1].report(),
            chapters=chapters,
            dt_s=DT,
            fps=FPS,
            frames=total,
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("previous", "current", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
