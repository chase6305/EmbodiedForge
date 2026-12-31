"""Compare a measured capsule release to its accepted APG and retuned commands.

Both columns start on the same incoming, held-out nominal state. Reconstruct
forces from pre-integration sensors and probe the visible rubber separately.
The controller receives only the requested target and measured joint averages.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from audit_g1_hands import Surface
from audit_g1_patches import radial_gap
from evaluate_g1_traction import validated_release
from g1_ball_trials import verify_samples
from g1_support_sensors import PATCHES, instrumented_profile, patch_forces, tip_motion
from g1_traction import (
    FIELDS,
    RELEASE_FIELDS,
    WINDOW,
    guide_loads,
    observe,
    release_cases,
    transfer_values,
)
from mujoco import rollout
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_traction import load_runs

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = (1920, 1080)
PHOTO = (900, 500)
COLORS = ("#76ceff", "#ffbf74")
FIELDS_EXTRA = RELEASE_FIELDS[len(FIELDS) :]
LABELS = {
    "highest": "原小指峰值最高",
    "typical": "原小指冲量居中",
    "longest": "重校后小指单独受力最久",
    "adverse": "小指冲量变化最不利",
    "longer": "小指单独受力延长最多",
    "rise": "小指峰值增幅最大",
    "return": "重校后仍有回碰",
    "removed": "原左手离球后回碰",
    "deepest": "原推球重叠最深",
    "remaining": "重校后推球重叠最深",
    "weakest": "重校后右手双指最弱",
}
TIPS = (("ring", "little"), ("index", "middle"))
NAMES = (("无名指", "小指"), ("食指", "中指"))


def schedule(cases, weakest):
    """Show one high-load launch at both accepted checkpoints."""
    same = cases["deepest"] == cases["remaining"]
    for name, coord in cases.items():
        if name == "remaining" and same:
            continue
        if name == "deepest":
            yield dict(
                case="weakest", title=LABELS["weakest"], side=1, stage=2, **weakest
            )
        side = int(name in ("deepest", "remaining"))
        label = "前后重叠最深的同一球" if same and name == "deepest" else LABELS[name]
        for stage in (1, 2) if name == "highest" else (2,):
            yield dict(case=name, title=label, side=side, stage=stage, **coord)


class Take:
    def __init__(self, model, actor, row, expected, side):
        controls = actor(observe(row)).numpy()
        state = row["nominal_state"]
        path, sensor = rollout.rollout(model, mj.MjData(model), state, controls)
        incoming = np.concatenate((state[:, None], path[:, :-1]), axis=1)
        self.clip = Recording({}, [{}], incoming[:, :, 1:], controls)
        forces = patch_forces(sensor)
        _, gap = tip_motion(model, sensor)
        extra = transfer_values(forces, gap)[0]
        np.testing.assert_allclose(extra, expected[len(FIELDS) :], atol=1e-6, rtol=0)
        self.values = dict(zip(FIELDS_EXTRA, map(float, extra), strict=True))
        guide, ring, little = guide_loads(forces)
        self.hand = guide[0]
        self.alone = (self.hand - little[0] <= THRESHOLD_N) & (little[0] > THRESHOLD_N)
        self.push = -1000 * gap[0, :, 1, :2]
        self.force = np.stack(
            [forces[0, :, side, tuple(PATCHES).index(p)] for p in TIPS[side]], axis=1
        )
        if not side:
            np.testing.assert_allclose(
                self.force, np.stack((ring[0], little[0]), axis=1), atol=1e-7, rtol=0
            )
        self.xyz = np.empty((*self.force.shape, 3))
        self.mesh = np.full_like(self.force, np.nan)

    def measure(self, view, hand, side):
        model, data = view.model, view.data
        geoms = [
            model.geom(contact_name(("left", "right")[side], p)).id for p in TIPS[side]
        ]
        for t, x in enumerate(self.clip.states[0]):
            data.qpos[:] = x[: model.nq]
            mj.mj_fwdPosition(model, data)
            for j, g in enumerate(geoms):
                self.xyz[t, j] = nearest_cap(model, data, g, x[36:39])
                loaded = self.force[t, j] > 1e-6
                mm = radial_gap(
                    model,
                    data,
                    hand,
                    g,
                    x[36:39],
                    ball_radius=view.ball_radius,
                    allow_occluded=not loaded,
                )
                if mm is not None:
                    self.mesh[t, j] = mm
                if loaded and not (mm is not None and mm <= 0.0001):
                    raise ValueError("Guide film has an unverified fingertip contact")

    def record(self, t):
        return dict(
            fields=self.values,
            load_n=self.force[t].tolist(),
            mesh_mm=[float(v) if np.isfinite(v) else None for v in self.mesh[t]],
            guide_n=float(self.hand[t]),
            depth_mm=self.push[t].tolist(),
        )


def focus(case, a, b):
    if case == "weakest":
        return WINDOW.start + int(b.force[WINDOW].min(1).argmin())
    if case in ("return", "removed"):
        take = a if case == "removed" else b
        touch = take.hand > 1e-6
        return 1 + int(
            np.flatnonzero(np.maximum.accumulate(touch)[:-1] & ~touch[:-1] & touch[1:])[
                0
            ]
        )
    if case == "longer":
        return int(np.flatnonzero(b.alone & ~a.alone)[-1])
    if case == "longest" and b.alone.any():
        return int(np.flatnonzero(b.alone)[-1])
    if case in ("deepest", "remaining"):
        return int((a if case == "deepest" else b).push.max(1).argmax())
    return int((b if case in ("adverse", "rise") else a).force[:, 1].argmax())


def trace(draw, x, y, take, t, side, chapter):
    limit = chapter["limit"]
    n = chapter["ticks"]
    left, right = x + 186, x + 886

    def tick(j):
        return int(round(left + (right - left) * j / (n - 1)))

    def level(v):
        return int(round(y + 126 - 123 * v / limit))

    draw.line((left, y, right, y), SLATE, 2)
    draw.line((left, y + 126, right, y + 126), SLATE, 2)
    text(draw, (left - 10, y), str(limit), 18, SOFT, "mono", "rm")
    for i, anchor in ((0, "lm"), ((n - 1) // 2, "mm"), (n - 1, "rm")):
        ms = round((chapter["first_tick"] + i) * DT * 1000)
        text(draw, (tick(i), y + 150), f"{ms} ms", 17, SOFT, "mono", anchor)
    if side == 0:
        for i in np.flatnonzero(take.alone[: n - 1]):
            draw.line((tick(i), y + 131, tick(i + 1), y + 131), AMBER, 5)
    draw.line((tick(t), y - 4, tick(t), y + 130), PALE, 2)
    for j, c in enumerate(COLORS):
        text(draw, (x, y + 23 + 64 * j), NAMES[side][j], 23, c)
        text(
            draw,
            (x + 153, y + 54 + 64 * j),
            f"{take.force[t, j]:.2f} N",
            24,
            PALE,
            "mono",
            "rm",
        )
        draw.line([(tick(i), level(q)) for i, q in enumerate(take.force[:n, j])], c, 3)
        u, v = tick(t), level(take.force[t, j])
        draw.ellipse((u - 6, v - 6, u + 6, v + 6), c)


def frame(view, pair, chapter, t, freeze):
    side = chapter["side"]
    img = Image.new("RGB", SIZE, INK)
    pen = ImageDraw.Draw(img)
    paths = "trial_id" in chapter
    heading = ("指尖滑程" if paths else "推球重叠") if side else "左手卸力"
    text(pen, (40, 49), heading, 39)
    text(pen, (256, 49), chapter["title"], 28, MINT)
    text(
        pen,
        (944, 49),
        (
            f"诊断 #{chapter['trial_id']}    球径 {chapter['diameter_mm']:.2f} mm"
            if paths
            else f"留出 {chapter['profile']}  /  第 {chapter['slot'] + 1} 球"
        ),
        24,
        SOFT,
        anchor="mm",
    )
    text(pen, (1440, 49), f"延迟 {chapter['lag_ms']} ms", 24, SOFT, anchor="rm")
    text(
        pen,
        (1630, 49),
        "定格" if freeze else "0.1×",
        25,
        AMBER if freeze else SOFT,
        anchor="rm",
    )
    text(
        pen,
        (1880, 48),
        f"{round((grip.START + t) * DT * 1000) + chapter['lag_ms']} ms",
        34,
        PALE,
        "mono",
        "rm",
    )
    pen.line((40, 90, 1880, 90), SLATE, 2)
    aim = np.mean([a.xyz[t].mean(0) for a in pair], axis=0)
    aim[2] -= 0.006
    yaw = chapter.get("yaw_deg", 0)
    camera = (57 + yaw, -7, 0.222, aim) if side else (214 + yaw, 4, 0.238, aim)
    for k, (take, x) in enumerate(zip(pair, (40, 980), strict=True)):
        title = (
            "训练前"
            if k == 0
            else ("压力更新后" if chapter["stage"] == 1 else "重校瞄准后")
        )
        if paths:
            title = (
                "减滑前"
                if not k
                else ("手臂更新后" if chapter["stage"] == 1 else "重校瞄准 · ONNX")
            )
        text(pen, (x, 128), title, 28, SOFT if not k else MINT)
        if not side:
            value = take.values["guide_little_impulse_mns"]
            ms = round(take.values["guide_little_only_ms"])
            text(
                pen, (x + 472, 128), f"小指冲量 {value:.1f} mN·s", 24, PALE, anchor="mm"
            )
            text(pen, (x + 896, 128), f"小指单独 {ms} ms", 24, PALE, anchor="rm")
        elif paths:
            text(
                pen,
                (x + 896, 128),
                f"双指受力滑程合计 {take.travel[-1].sum():.2f} mm",
                25,
                PALE,
                anchor="rm",
            )
        else:
            peak = take.values["max_push_depth_mm"]
            text(
                pen,
                (x + 896, 128),
                f"双指碰撞体最大重叠 {peak:.3f} mm",
                25,
                PALE,
                anchor="rm",
            )
        pic = Image.fromarray(view.frame(take.clip, t, [0], camera=camera))
        marker = ImageDraw.Draw(pic)
        for j, c in enumerate(COLORS):
            u, v = view.project(take.xyz[t, j])
            fill = c if take.force[t, j] > THRESHOLD_N else INK
            marker.ellipse((u - 12, v - 12, u + 12, v + 12), INK, c, 3)
            marker.ellipse((u - 6, v - 6, u + 6, v + 6), fill)
        img.paste(pic, (x, 163))
        text(pen, (x, 704), "手模间隙", 24, SOFT)
        for j, c in enumerate(COLORS):
            g = take.mesh[t, j]
            shown = f"{g:+.3f} mm" if np.isfinite(g) else "—"
            text(pen, (x + 195 + j * 296, 704), f"{NAMES[side][j]}  {shown}", 24, c)
        trace(pen, x, 744, take, t, side, chapter)
        if side and paths:
            a, b = take.travel[t]
            summary = f"推球段累计滑程    食指 {a:.2f} mm     中指 {b:.2f} mm"
        elif side:
            summary = f"碰撞体当前重叠  食指 {max(0, take.push[t, 0]):.3f} mm     中指 {max(0, take.push[t, 1]):.3f} mm"
        else:
            status = (
                "小指单独承力"
                if take.alone[t]
                else "未承力"
                if take.hand[t] <= 1e-6
                else "接触中"
            )
            summary = f"左手合计 {take.hand[t]:.2f} N      {status}      回碰 {int(take.values['guide_recontacts'])} 次"
        text(
            pen, (x, 949), summary, 25, AMBER if (not side and take.alone[t]) else PALE
        )
    pen.line((40, 993, 1880, 993), SLATE, 2)
    text(
        pen,
        (40, 1036),
        "实心点表示法向力超过 0.1 N。负间隙表示原厂手模与球面重叠。",
        22,
        SOFT,
    )
    text(
        pen,
        (1880, 1036),
        (
            "推球段 58 ms 内仅累计受力时的切向滑程"
            if paths
            else "碰撞体重叠与手模间隙分别测量"
        )
        if side
        else "橙色短线标出仅小指承力的时段",
        22,
        SOFT,
        anchor="rm",
    )
    return img


@torch.no_grad()
def render(
    source,
    initial,
    trials,
    pulses,
    validation,
    output,
    *,
    calibrated,
    g1=None,
    preview=False,
):
    torch.set_num_threads(1)
    _, actors, data, rows, fit, info = load_runs(
        source, initial, trials, pulses, validation, calibrated
    )
    if not fit.get("soft_release") or len(actors) != 3:
        raise ValueError("Expected the capsule step and its retuned inverse")
    values = validated_release(validation, info, rows)
    first = info["first_profile"]
    # Earlier films always included the impulse comparison, even on ties.
    cases = release_cases(
        values, first, impulse_only="adverse" in (info.get("release_examples") or {})
    )
    if cases != info.get("release_examples"):
        raise ValueError("The guide release examples do not match the launch data")
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def frames():
        cursor = 0
        with closing(
            View(
                g1,
                *PHOTO,
                form="adaptive",
                broadcast=True,
                inscribed=True,
                middle_capsule=True,
            )
        ) as view:
            hands = [Surface(view.model, side).geom for side in ("left", "right")]
            for c in schedule(cases, info["examples"]["final_pressure"]):
                side = c["side"]
                p, j = c["profile"], c["slot"]
                row = data[p, j : j + 1]
                model = instrumented_profile(
                    source, row["dynamic"][0], 0.0, np.zeros(4), motion=True
                )
                pair = [
                    Take(model, actors[k], row, values[k, p - first, j], side)
                    for k in (0, c["stage"])
                ]
                for take in pair:
                    take.measure(view, hands[side], side)
                t = focus(c["case"], *pair)
                lag = int(row["lag"].item())
                start = 0
                last = max(int(a.values["last_guide_tick"]) for a in pair)
                stop = min(
                    len(pair[0].force), max(t + 12, last + 5, 51 if side else 33)
                )
                if c["case"] == "weakest":
                    stop = min(stop, t + 15)
                hold = 85
                chapter = dict(
                    **c,
                    lag_ms=round(lag * 1000 * DT),
                    first_tick=start + grip.START + lag,
                    ticks=stop - start,
                    start_frame=cursor,
                    focus_tick=t + grip.START + lag,
                    focus_frame=cursor + t - start,
                    end_frame=cursor + stop - start + hold,
                    before=pair[0].record(t),
                    after=pair[1].record(t),
                    limit=max(
                        5, 5 * int(np.ceil(max(a.force.max() for a in pair) / 5))
                    ),
                )
                chapters.append(chapter)
                print(c["case"], p, j, t, c["stage"], flush=True)
                if preview:
                    frame(view, pair, chapter, t, True).save(
                        output / f"{c['case']}-{c['stage']}.jpg", quality=95
                    )
                else:
                    for i in range(start, stop):
                        image = frame(view, pair, chapter, i, i == t)
                        if i == t and c["case"] == "highest" and c["stage"] == 2:
                            image.save(output / "poster.jpg", quality=96)
                        for _ in range(1 + (hold if i == t else 0)):
                            yield image
                cursor = chapter["end_frame"]

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    verify_samples(trials / "pairs.npy", info["paired_sha256"])
    for folder, name in (
        (validation, "validation"),
        (pulses, "fit"),
        (calibrated, "retuned"),
    ):
        shutil.copyfile(folder / "run.json", output / f"{name}.json")
    write_json(
        output / "run.json",
        dict(
            kind="g1-soft-release-film",
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
            validation_sha256=file_sha256(output / "validation.json"),
            retuned_sha256=file_sha256(output / "retuned.json"),
            traction_sha256=info["traction_sha256"],
            initial_sha256=info["initial_sha256"],
            calibrated_sha256=info["calibrated_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
            chapters=chapters,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "initial", "trials", "pulses", "validation", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--calibrated", type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
