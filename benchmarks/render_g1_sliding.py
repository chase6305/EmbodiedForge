"""Compare real pickup checkpoints using the ball and pad surface velocities.

The arrows project the instantaneous tangential motion of the ball relative
to the moving fingertip. Paths integrate speed only during loaded samples.
The two panels use the same world, camera, encoder noise and motor queue.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import g1_slide_progress as slide
import numpy as np
import record_g1_support as grid
from PIL import Image, ImageDraw
from render_g1_cradle import COLOR, FPS, LABEL, PANES, SHOT, VIDEO, camera
from render_g1_progress import INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_six_fingers import SIZE, Trial, verify

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N
from embodiedforge.basketball.motion import SPOTS, rotation
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

TITLES = {
    "typical": "典型变化",
    "fastest": "受力滑速最高",
    "shortest": "六指连续最短",
    "stress": "无名指断力复测",
}
# A failure found during development, with different pads, noise and delay.
# Its index belongs to a separate 12,288-shot sweep.
STRESS = 9579
HOLD = 66


class Contact:
    def __init__(self, trial, i, velocity):
        self.lift = trial.lift(i)
        self.i = i
        self.ms = int(trial.summary[i, -1])
        self.force = self.lift.loads[LIFT]
        self.loaded = self.force > THRESHOLD_N
        self.v = velocity.copy()
        self.v[..., :2] = self.v[..., :2] @ rotation(SPOTS[SHOT].yaw).T
        self.speed = np.linalg.norm(self.v, axis=-1) * 1000
        self.path = np.cumsum(self.speed * self.loaded, axis=0) * DT
        self.active = self.loaded.all((1, 2))

    def evidence(self, slot):
        return dict(
            stage=int(self.i),
            longest_ms=self.ms,
            loaded=self.loaded[slot].tolist(),
            normal_n=self.force[slot].tolist(),
            velocity_m_s=self.v[slot].tolist(),
            path_mm=self.path[slot].tolist(),
            final_path_mm=self.path[-1].tolist(),
            visible_gap_mm=self.lift.gaps[slot + LIFT.start].tolist(),
        )


def focus(key, a, b):
    """Choose one physical tick and side before rendering either panel."""
    # Look within the central 150 ms so pickup and unloading do not
    # determine the weakest instant by construction.
    zone = slice(77 - LIFT.start, 152 - LIFT.start)
    if key in ("shortest", "stress"):
        weak = b.force[zone]
        mask = weak <= THRESHOLD_N
        if key == "stress" and mask.any():
            # Show the biggest gain on an actually unloaded fingertip.
            rank = np.where(mask, a.force[zone] - weak, -np.inf)
            s, h, _ = np.unravel_index(np.argmax(rank), rank.shape)
        else:
            s, h, _ = np.unravel_index(np.argmin(weak), weak.shape)
    else:
        # Focus on the largest speed or drop while the same tip remains loaded.
        score = b.speed if key == "fastest" else a.speed - b.speed
        rank = np.where(a.loaded & b.loaded, score, -np.inf)[zone]
        if not np.isfinite(rank).any():
            raise ValueError("No common loaded sample")
        s, h, _ = np.unravel_index(np.argmax(rank), rank.shape)
    return int(s) + zone.start, int(h)


def arrows(photo, view, contact, j, side):
    d = ImageDraw.Draw(photo)
    k = j + LIFT.start
    for f, p in enumerate(contact.lift.world[k, side]):
        loaded = contact.loaded[j, side, f]
        color = COLOR[f] if loaded else SOFT
        point = np.array(view.project(p))
        x, y = map(int, point)
        # Uniform display scale for a tangent vector, not a future trajectory.
        tip = np.array(view.project(p + contact.v[j, side, f] * 0.128))
        vec = tip - point
        length = np.linalg.norm(vec)
        if loaded and length >= 12:
            direction = vec / length
            normal = np.array([-direction[1], direction[0]])
            end = tip - direction * 9
            head = [
                tuple(np.rint(z).astype(int))
                for z in (end + normal * 5, tip, end - normal * 5)
            ]
            for width, tint in ((8, INK), (4, color)):
                d.line([(x, y), tuple(tip)], tint, width)
                d.line(head, tint, width, joint="curve")
        d.ellipse(
            (x - 8, y - 8, x + 8, y + 8),
            fill=color if loaded else INK,
            outline=INK,
            width=2,
        )
        d.ellipse((x - 9, y - 9, x + 9, y + 9), outline=color, width=2)


def readout(d, x, item, side, j, vmax):
    x0, x1 = x + 125, x + 443
    text(d, (x + 4, 759), "指尖", 22, SOFT)
    text(d, (x0, 759), "60 ms", 20, SOFT, "mono")
    text(d, (x1, 759), "328 ms", 20, SOFT, "mono", "rm")
    for pos, label in ((573, "法向力 N"), (724, "滑速 mm/s"), (894, "累计 mm")):
        text(d, (x + pos, 759), label, 22, SOFT, anchor="rm")
    for f, tint in enumerate(COLOR):
        y = 810 + f * 57
        ok = item.loaded[:, side, f]
        speed = item.speed[:, side, f]
        text(d, (x + 4, y), LABEL[f], 25, PALE if ok[j] else SOFT)
        pts = [
            (
                x0 + round((x1 - x0) * i / (len(speed) - 1)),
                y + 18 - round(40 * s / vmax),
            )
            for i, s in enumerate(speed)
        ]
        d.line((x0, y + 18, x1, y + 18), SLATE, 2)
        for i, (p, q) in enumerate(zip(pts[:-1], pts[1:], strict=True)):
            if ok[i] and ok[i + 1]:
                d.line((p, q), tint if i < j else "#4d697c", 3)
        px, py = pts[j]
        d.line((px, y - 23, px, y + 18), PALE, 1)
        if ok[j]:
            d.ellipse((px - 4, py - 4, px + 4, py + 4), fill=tint)
        text(
            d,
            (x + 573, y),
            f"{item.force[j, side, f]:.2f}",
            28,
            PALE if ok[j] else RED,
            "mono",
            "rm",
        )
        text(
            d,
            (x + 724, y),
            f"{speed[j]:.1f}" if ok[j] else "−",
            28,
            tint if ok[j] else SOFT,
            "mono",
            "rm",
        )
        text(d, (x + 893, y), f"{item.path[j, side, f]:.2f}", 29, PALE, "mono", "rm")
    text(d, (x + 4, 974), "六指同时承力", 22, SOFT)
    left = x + 157
    width = x + 889 - left
    for i, on in enumerate(item.active):
        ax = left + int(i * width / len(item.active))
        bx = left + int((i + 1) * width / len(item.active))
        d.rectangle((ax, 969, bx - 1, 980), fill=MINT if on else SLATE)
    px = left + round(width * (j + 0.5) / len(item.active))
    d.line((px, 963, px, 985), PALE, 3)


def frame(view, pair, side, j, event, vmax):
    tick = j + LIFT.start
    image = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(image)
    hand = "右手" if side else "左手"
    opts = event["trial"]
    radius = BALL_RADIUS * 1000 + opts["shift"][0]
    lag = opts["delay"] * round(DT * 1000)
    text(d, (40, 51), "指尖滑动", 42)
    text(d, (262, 53), TITLES[event["case"]], 30, MINT)
    text(
        d,
        (1002, 53),
        f"{hand}     /     样本 {event['index']}     /     球半径 {radius:.1f} mm     /     延迟 {lag} ms",
        24,
        SOFT,
        anchor="mm",
    )
    text(
        d,
        (1650, 53),
        "定格" if tick == event["focus_tick"] else "0.1×",
        25,
        SOFT,
        anchor="rm",
    )
    text(d, (1880, 51), f"{round(tick * 1000 * DT):03d} ms", 34, PALE, "mono", "rm")
    d.line((40, 94, 1878, 94), SLATE, 2)
    cam = camera([p.lift for p in pair], side, tick)
    for x, item in zip(PANES, pair, strict=True):
        label = "初始" if item.i == slide.START else f"第 {item.i - slide.START} 轮"
        text(d, (x + 5, 135), f"减滑训练 · {label}", 29)
        text(d, (x + 500, 135), f"六指连续最长 {item.ms} ms", 24, SOFT, anchor="mm")
        score = int(item.loaded[j, side].sum())
        text(
            d,
            (x + 895, 135),
            f"{score} / 3  指承力",
            25,
            MINT if score == 3 else SOFT,
            anchor="rm",
        )
        photo = Image.fromarray(
            view.frame(item.lift.clip, tick, [item.lift.i], camera=cam)
        )
        arrows(photo, view, item, j, side)
        image.paste(photo, (x, 175))
        readout(d, x, item, side, j, vmax)
    d.line((40, 1001, 1878, 1001), SLATE, 2)
    text(
        d,
        (40, 1039),
        "箭头表示球皮相对指尖滑动的方向与速度投影。曲线显示三维滑速。",
        22,
        SOFT,
    )
    text(
        d,
        (1878, 1039),
        "仅累计法向力大于 0.1 N 时的滑程。空心点表示未过阈值。",
        22,
        SOFT,
        anchor="rm",
    )
    return image


def render(source, fit, carry, calibrated, audit, output, *, g1=None, preview=False):
    report, rows, variants = verify(source, fit, carry, calibrated, audit)
    speeds = slide.verify(audit, report)
    window = grip.support_from_contract(report["support_timing"])
    output.mkdir(exist_ok=False, parents=True)
    chapters = []

    def frames():
        elapsed = 0
        for case in TITLES:
            stress = case == "stress"
            index = STRESS if stress else report["sliding"]["selected"][case]
            opts = grid.settings(index, stress=stress)
            s = opts["slot"]
            shift = opts["shift"][0]
            motion = []

            def observe(n, v, motion=motion, s=s):
                motion.append((n[s].copy(), v[s].copy()))

            values, recs = grid.run(
                source,
                variants,
                opts["profile"],
                shift,
                record=True,
                observer=observe,
                stress=stress,
            )
            if not stress:
                np.testing.assert_allclose(values[s], rows[index], atol=1e-9, rtol=0)
                estimates = np.stack([slide.measures(n, v) for n, v in motion])
                np.testing.assert_allclose(estimates, speeds[index], atol=1e-9, rtol=0)
            with closing(
                View(
                    g1,
                    *VIDEO,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    ball_radius=BALL_RADIUS + 0.001 * shift,
                )
            ) as view:
                trial = Trial(view, opts, recs, values[s], window)

                def contact(i, motion=motion, trial=trial):
                    n, v = motion[i]
                    np.testing.assert_array_equal(n, trial.loads[i, LIFT])
                    return Contact(trial, i, v)

                base = contact(slide.START)
                last = contact(trial.stages)
                j, h = focus(case, base, last)
                comparisons = [(base, last)]
                if case == "typical":
                    comparisons = [
                        (base, contact(i)) for i in range(slide.START + 1, trial.stages)
                    ] + comparisons
                if stress:
                    # Show the intermediate failure before the final refinement.
                    i = slide.START + int(
                        np.argmin(values[s, slide.START : trial.stages, -1])
                    )
                    first = contact(i)
                    comparisons = [(first, last)]
                    j, h = focus(case, last, first)
                ymax = max(
                    np.where(c.loaded, c.speed, 0).max()
                    for pair in comparisons
                    for c in pair
                )
                vmax = max(50, 25 * np.ceil(ymax / 25))
                for pair in comparisons:
                    name = f"{case}-{pair[1].i}"
                    event = dict(
                        case=case,
                        index=index,
                        trial=opts,
                        stress=stress,
                        side=h,
                        start_frame=elapsed,
                        focus_tick=j + LIFT.start,
                        readings=[c.evidence(j) for c in pair],
                    )
                    chapters.append(event)
                    for t in range(len(base.loaded)):
                        if preview and t != j:
                            continue
                        image = frame(view, pair, h, t, event, vmax)
                        if t == j:
                            event["focus_frame"] = elapsed
                            image.save(output / f"{name}.jpg", quality=96)
                            if case == "typical" and pair[1] is last:
                                image.save(output / "poster.jpg", quality=96)
                        count = HOLD if t == j else 1
                        if not preview:
                            for _ in range(count):
                                yield image
                        elapsed += count
                    event["end_frame"] = elapsed
                    print(name, index, h, j + LIFT.start, elapsed, flush=True)

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-sliding-film",
            start_stage=slide.START,
            fps=FPS,
            dt=DT,
            threshold_n=THRESHOLD_N,
            frames=chapters[-1]["end_frame"],
            audit_sha256=file_sha256(audit / "run.json"),
            lift_sha256=report["lift_sha256"],
            court_sha256=report["court_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
            chapters=chapters,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "fit", "carry", "calibrated", "audit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
