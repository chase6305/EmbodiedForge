"""Synchronized native pressure traces from two verified G1 deployments."""

import argparse
import math
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from evaluate_g1_drive_transfer import LABELS, stance_check, verified_pairs
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SOFT, text

from embodiedforge.basketball.hand_geometry import (
    PATCHES,
    REGIONS,
    contact_name,
    region,
)
from embodiedforge.basketball.motion import STEPS, Spot
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, FITTED_COURTS
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H, FPS = 1920, 1080, 50
WIDTH, HEIGHT = 904, 558
LEFT = (38, 978)
BLUE = "#85bcff"


def recording(shot):
    return Recording(
        {"form": "adaptive", "court": "arena"},
        [shot.metrics],
        shot.states[None],
        shot.commands[None],
        shot.net[None],
        shot.hand_region_loads_n[None],
    )


class Detail:
    step = None
    snapshot = None
    training = False

    def __init__(self, case, fingers):
        self.index, trial, runs = case
        self.spot = Spot(**trial["spot"])
        self.fingers = fingers
        self.recordings = [recording(r) for r in runs]
        delay = trial["delay"]
        self.audit = {}
        if fingers:
            order = [REGIONS.index(n) for n in ("middle", "index", "ring")]
            self.values = [r.hand_region_loads_n[:, 1, order] for r in runs]
            self.patches = [r.hand_patch_loads_n[:, 1] for r in runs]
            self.labels = ("中指", "食指", "无名指")
            self.begin, self.end = 192 + delay, 282 + delay
            self.event = int(self.values[0][:, 0].argmax())
        else:
            self.audit = stance_check(*runs, delay)
            self.values = [r.foot_loads_n for r in runs]
            self.labels = ("左脚", "右脚")
            self.begin, self.end = 237 + delay, 353 + delay
            valley = self.values[0].min(axis=1)
            self.event = int(np.argmin(valley))
            zeros = np.flatnonzero(valley == 0)
            if len(zeros):
                self.event = int(zeros[len(zeros) // 2])
        if not self.begin <= self.event <= self.end:
            raise ValueError("The selected event is outside the detail window")
        peak = max(v[self.begin : self.end + 1].max() for v in self.values)
        self.scale = 10 * math.ceil(peak / 10)

    def camera(self, k, close, j):
        s = self.spot
        if close and self.fingers:
            ball = self.recordings[j].states[0, k, 36:39].copy()
            ball[2] -= 0.090
            if k > self.event:
                ball += 0.35 * (self.recordings[j].states[0, self.event, 36:39] - ball)
            return s.angle + 37, -5, 0.57, ball
        if close:
            return s.angle + 57, -9, 1.57, [*(s.origin * 0.983), 0.427]
        if k < self.begin:
            return s.angle + 115, -6, 3.59, [*(s.origin * 0.946), 1.02]
        return s.angle + 85, -8, 6.78, [*(s.origin * 0.45), 1.81]

    def marks(self, view, draw, j, k):
        """Project actual contact locations in the rendered pose, in both views."""
        cameras = view.renderer.scene.camera
        eye = 0.5 * (cameras[0].pos + cameras[1].pos)
        front, up = cameras[0].forward, cameras[0].up
        right = np.cross(front, up)
        scale = HEIGHT / (2 * math.tan(math.radians(view.model.vis.global_.fovy / 2)))
        ball = view.model.geom("ball").id
        positions = {}
        for contact in view.data.contact:
            a, b = contact.geom
            if ball in (a, b):
                positions[b if a == ball else a] = contact.pos.copy()
        for part, load in zip(PATCHES, self.patches[j][k], strict=True):
            index = region(part)
            if index >= 3 or load < 0.1:
                continue
            geom = view.model.geom(contact_name("right", part)).id
            if geom not in positions:
                raise ValueError(f"Missing {part} contact at {k}")
            rel = positions[geom] - eye
            z = rel @ front
            if z <= 0:
                continue
            x = WIDTH / 2 + scale * (rel @ right) / z
            y = HEIGHT / 2 - scale * (rel @ up) / z
            if not (12 < x < WIDTH - 12 and 12 < y < HEIGHT - 12):
                continue
            x += LEFT[j]
            y += 148
            tint = (AMBER, MINT, BLUE)[index]
            draw.ellipse(
                (x - 10, y - 10, x + 10, y + 10), fill=tint, outline=INK, width=2
            )
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=INK)

    def plot(self, draw, j, k):
        x = LEFT[j]
        values = self.values[j]
        first, last = self.begin, self.end

        def px(t):
            return x + 58 + round((WIDTH - 92) * (t - first) / (last - first))

        def py(f):
            return 962 - round(145 * f / self.scale)

        now = min(k, last)
        for f in (0, self.scale // 2, self.scale):
            draw.line((px(first), py(f), px(last), py(f)), fill="#254359", width=1)
            text(draw, (x + 42, py(f)), str(f), 18, SOFT, "mono", "rm")
        for i, (label, color) in enumerate(
            zip(self.labels, (AMBER, MINT, BLUE), strict=False)
        ):
            xx = x + 60 + i * 268
            draw.ellipse((xx, 752, xx + 14, 766), fill=color)
            text(draw, (xx + 25, 758), label, 24, color)
            value = f"{values[k, i]:.1f} N"
            text(draw, (xx + 238, 758), value, 28, PALE, "mono", "rm")
            points = [(px(t), py(values[t, i])) for t in range(first, last + 1)]
            draw.line(points, fill=color + "5a", width=2)
            if k >= first:
                draw.line(points[: now - first + 1], fill=color, width=4)
        for tick in (first, self.event, last):
            text(
                draw,
                (px(tick), 989),
                f"{round(1000 * DT * tick)}",
                19,
                SOFT,
                "mono",
                "mm",
            )
        if first <= k <= last:
            draw.line((px(k), 799, px(k), 971), fill=PALE, width=2)
            for i, color in enumerate((AMBER, MINT, BLUE)[: len(self.labels)]):
                a, b = px(k), py(values[k, i])
                draw.ellipse(
                    (a - 7, b - 7, a + 7, b + 7), fill=color, outline=INK, width=2
                )

    def frame(self, view, k, close):
        canvas = Image.new("RGB", (W, H), INK)
        draw = ImageDraw.Draw(canvas, "RGBA")
        title = "出手时的右手指端" if self.fingers else "出手后的双脚支撑"
        text(draw, (38, 54), title, 43)
        text(
            draw,
            (520, 58),
            f"同一投篮条件   /   {self.spot.distance:.2f} m   /   样本 {self.index:04}",
            26,
            SOFT,
        )
        text(
            draw,
            (1882, 54),
            f"{round(1000 * k * DT):04} ms    {'0.1' if close else '0.5'}×",
            32,
            MINT,
            "mono",
            "rm",
        )
        for j, rec in enumerate(self.recordings):
            x = LEFT[j]
            color = (AMBER, MINT)[j]
            rgb = view.frame(rec, k, [0], camera=self.camera(k, close, j))
            canvas.paste(Image.fromarray(rgb), (x, 148))
            if self.fingers and close:
                self.marks(view, draw, j, k)
            draw.rectangle((x, 144, x + WIDTH - 1, 147), fill=color)
            title = ("优化前", "优化后")[j]
            if self.training:
                if self.step is None:
                    title += "  ·  ONNX"
                else:
                    title = (
                        "APG  ·  初始权重"
                        if j == 0
                        else f"APG  ·  第 {self.step} 次更新"
                    )
            text(draw, (x, 110), title, 27, color)
            values = self.values[j]
            if self.fingers:
                part = values[self.begin : self.end + 1]
                shared = 1000 * DT * np.count_nonzero((part >= 0.1).sum(1) >= 2)
                label = f"图中三指   /   峰值 {part.max():.1f} N    ·    多指承力 {shared:.0f} ms"
                tone = PALE
            else:
                zero = 1000 * DT * np.count_nonzero((values == 0).any(axis=1))
                label = f"双脚最低 {values.min():.1f} N    ·    单脚失载 {zero:.0f} ms"
                tone = RED if zero else PALE
            text(draw, (x + WIDTH, 110), label, 24, tone, anchor="rm")
            self.plot(draw, j, k)
        note = (
            "右手法向力    /    近景圆点标出承力接触位置    /    阈值 0.1 N"
            if self.fingers
            else "双脚地面法向力，出手前的动作与手部受力逐帧一致"
        )
        text(draw, (38, 1041), note, 24, SOFT)
        text(
            draw,
            (1882, 1041),
            "横轴   ms     /     纵轴   N     /     500 Hz 仿真",
            23,
            SOFT,
            anchor="rm",
        )
        return canvas

    def scenes(self):
        if self.step is not None:
            yield True, range(max(self.begin, self.event - 36), self.event + 1), 48
            yield True, range(self.event + 1, min(self.end, self.event + 21) + 1), 0
            return
        yield False, range(0, self.begin, 5), 0
        yield True, range(self.begin, self.event + 1), 60
        yield True, range(self.event + 1, self.end + 1), 0
        yield False, range(self.end + 1, STEPS, 5), 22


def support_training(root, previous, case, exported):
    """Replay each saved policy on one evaluation case without fitting to it."""
    import torch

    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.policy import read_policy
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import ArmDynamics
    from embodiedforge.basketball.snapshots import checkpoints

    torch.set_num_threads(1)
    index, spec, shots = case
    weights = checkpoints(root / "train")
    actor = Deployment(root / "deploy")
    if (
        weights[0].digest != Deployment(previous).manifest["checkpoint_sha256"]
        or weights[-1].digest != actor.manifest["checkpoint_sha256"]
        or any(w.stage != "drive-near-stance" for w in weights[1:])
    ):
        raise ValueError("Expected a near stance fit between these two deployments")
    model = actor.model(mass=spec["mass"], friction=spec["friction"], court="arena")
    ArmDynamics(**spec["dynamics"]).apply(model)
    base = actor.model()
    spot = Spot(**spec["spot"])
    settings = {k: spec[k] for k in ("delay", "encoder_sigma", "noise_seed", "offset")}
    records, clips = [], []
    first = None
    for i, cp in enumerate(weights):
        policy = read_policy(base, cp.file)
        shot = replay(model, spot, policy.act, record_net=True, **settings)
        if first is None:
            first = shot
        if i in (0, len(weights) - 1):
            deploy = shots[0 if i == 0 else 1]
            np.testing.assert_allclose(
                shot.commands, deploy.commands, rtol=0, atol=1e-5
            )
            np.testing.assert_allclose(
                shot.foot_loads_n, deploy.foot_loads_n, rtol=0, atol=0.05
            )
        compare = stance_check(first, shot, spec["delay"])
        loads = shot.foot_loads_n
        records.append(
            dict(
                index=i,
                updates=cp.updates,
                checkpoint_sha256=cp.digest,
                minimum_n=float(loads.min()),
                right_n=float(loads[exported.event, 1]),
                left_n=float(loads[exported.event, 0]),
                sample=index,
                tick=exported.event,
                motion_valid=shot.metrics["motion_valid"],
                **compare,
            )
        )
        if i in (1, 4, 8, 16, 32, len(weights) - 1):
            clip = Detail((index, spec, [first, shot]), False)
            if clip.event != exported.event:
                raise ValueError("The reference foot unload changed during export")
            clip.step = cp.updates
            clip.snapshot = i
            clips.append(clip)
    scale = max(c.scale for c in [exported, *clips])
    for c in [exported, *clips]:
        c.scale = scale
        c.training = True
    return records, clips


def render(
    root,
    previous,
    output,
    indices,
    *,
    g1=None,
    fingers=False,
    preview=False,
    report_name="paired",
    training=False,
):
    if training and (fingers or len(indices) != 1):
        raise ValueError("Choose exactly one foot support case for training replay")
    report, pairs = verified_pairs(
        root, indices, previous=previous, report_name=report_name
    )
    clips = [Detail(case, fingers) for case in pairs]
    if training:
        records, extra = support_training(root, previous, pairs[0], clips[0])
        clips.extend(extra)
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    inscribed = report["current"].get("court_sha256") in FITTED_COURTS
    with closing(
        View(g1, WIDTH, HEIGHT, form="adaptive", broadcast=True, inscribed=inscribed)
    ) as view:
        if preview:
            for clip in clips:
                for k in (130, clip.event, 746):
                    clip.frame(view, k, k == clip.event).save(
                        output / f"{clip.index}-{k}.jpg", quality=96
                    )
            return

        def frames():
            start = 0
            for clip in clips:
                for close, ticks, hold in clip.scenes():
                    chapters.append(
                        dict(
                            index=clip.index,
                            first=ticks.start,
                            last=ticks[-1],
                            step=ticks.step,
                            hold=hold,
                            close=close,
                            start_frame=start,
                            event=clip.event,
                            **(
                                dict(snapshot=clip.snapshot, updates=clip.step)
                                if training
                                else {}
                            ),
                        )
                    )
                    for k in ticks:
                        canvas = clip.frame(view, k, close)
                        if clip is clips[0] and k == clip.event:
                            canvas.save(output / "poster.jpg", quality=96)
                        yield canvas
                    for _ in range(hold):
                        yield canvas
                    start += len(ticks) + hold

        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-contact-comparison",
            fingers=fingers,
            fps=FPS,
            dt=DT,
            frames=sum(len(t) + hold for clip in clips for _, t, hold in clip.scenes()),
            chapters=chapters,
            audits=[c.audit for c in clips],
            **(dict(training=records) if training else {}),
            policies=[report[k]["policy_sha256"] for k in LABELS],
            pairs_sha256=report["pairs_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--fingers", action="store_true")
    parser.add_argument("--report-name", default="paired")
    parser.add_argument(
        "--training", action="store_true", help=support_training.__doc__
    )
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
