"""Replay real G1 pulse updates on matched held-out nominal launches.

The film starts when the first launch command reaches the motor queue.
Time on the display follows the issued command, with motor lag shown
separately. Neither the force sensors nor the visual rays drive the actor.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from audit_g1_hands import Surface
from audit_g1_patches import radial_gap
from audit_g1_traction import restore
from evaluate_g1_traction import events, revisions, validated_launches
from fit_g1_traction import load
from g1_ball_trials import verify_samples
from g1_support_sensors import (
    TIPS,
    instrumented_profile,
    patch_forces,
    tip_velocity,
)
from g1_traction import FIELDS, WINDOW, observe
from mujoco import rollout
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
PHOTO = (900, 460)
FPS = 50
TICKS = 51
COLORS = ("#75ceff", "#ffba6c")
CAPTIONS = {
    "initial_index": "训练前食指最弱",
    "initial_middle": "训练前中指最弱",
    "median_path": "典型滑程",
    "increased_sliding": "滑程增加最多",
    "final_pressure": "训练后双指最弱",
}


class Release:
    def __init__(self, model, actor, row):
        x = row["nominal_state"]
        u = actor(observe(row)).numpy()
        path, sensors = rollout.rollout(model, mj.MjData(model), x, u)
        incoming = np.concatenate((x[:, None], path[:, :-1]), axis=1)
        self.clip = Recording({}, [{}], incoming[:, :, 1:], u)
        self.force = patch_forces(sensors)[0, :TICKS, 1, :][:, TIPS[:2]]
        self.v = tip_velocity(model, sensors)[0, :TICKS, 1, :2]
        self.speed = 1000 * np.linalg.norm(self.v, axis=-1)
        self.loaded = self.force > THRESHOLD_N
        self.together = int(round(1000 * DT * self.loaded[WINDOW].all(1).sum()))
        self.travel = float(DT * (self.speed * self.loaded)[WINDOW].sum())
        self.minimum = float(self.force[WINDOW].min())
        self.xyz = np.empty((TICKS, 2, 3))
        self.mesh_gap = np.full((TICKS, 2), np.nan)

    def verify(self, expected):
        measured = np.r_[self.force[WINDOW].min(axis=0), self.travel]
        np.testing.assert_allclose(
            measured, expected[[0, 1, FIELDS.index("push_mm")]], rtol=0, atol=1e-5
        )

    def measure(self, view, hand):
        model, data = view.model, view.data
        ids = [
            model.geom(contact_name("right", finger)).id
            for finger in ("index", "middle")
        ]
        for i, x in enumerate(self.clip.states[0, :TICKS]):
            data.qpos[:] = x[: model.nq]
            mj.mj_fwdPosition(model, data)
            for j, g in enumerate(ids):
                self.xyz[i, j] = nearest_cap(model, data, g, x[36:39])
                gap = radial_gap(
                    model, data, hand, g, x[36:39], allow_occluded=not self.loaded[i, j]
                )
                if gap is not None:
                    self.mesh_gap[i, j] = gap
        active = self.mesh_gap[self.loaded]
        if not np.isfinite(active).all() or np.any(active > 0.0001):
            raise ValueError("Visible hand did not reach the loaded fingertip")

    def record(self, i):
        return dict(
            min_n=self.minimum,
            dual_ms=self.together,
            push_mm=self.travel,
            force_n=self.force[i].tolist(),
            mesh_mm=[float(v) if np.isfinite(v) else None for v in self.mesh_gap[i]],
            sliding_mm_s=[
                float(v) if on else None
                for v, on in zip(self.speed[i], self.loaded[i], strict=True)
            ],
        )


def load_runs(source, initial, trials, pulses, validation, calibrated):
    model, final, data, meta = load(source, pulses, trials, tuned=True)
    run = json.loads((pulses / "run.json").read_bytes())
    labels, actors = revisions(model, initial, pulses, final, calibrated)
    first = meta["training_profiles"]
    results, info = validated_launches(
        validation,
        order=labels,
        shape=(len(data) - first, data.shape[1]),
        first=first,
        paired=meta["pairs_sha256"],
        initial=actors[0].source_sha256,
        fit=file_sha256(pulses / "run.json"),
        aim=actors[-1].source_sha256 if calibrated else None,
        lag=data["lag"][first:],
    )
    return final, actors, data, results, run, info


def focus(reason, a, b):
    if reason in ("initial_middle", "initial_index"):
        part = int(reason == "initial_middle")
        return int(a.force[WINDOW, part].argmin()) + WINDOW.start
    if reason == "final_pressure":
        return int(b.force[WINDOW].min(1).argmin()) + WINDOW.start
    return int((b.speed[WINDOW] * b.loaded[WINDOW]).max(1).argmax()) + WINDOW.start


def plot(d, left, top, values, visible, bound, unit, active):
    width, height = 682, 90
    x = left + 207

    def u(j):
        return round(x + width * j / (TICKS - 1))

    def v(n):
        return round(top + height * (1 - min(1.0, n / bound)))

    d.rectangle((u(WINDOW.start), top, u(WINDOW.stop), top + height), "#153043")
    for line in (top, top + height):
        d.line((x, line, x + width, line), SLATE, 2)
    text(d, (x - 15, top + 3), f"{bound}", 17, SOFT, "mono", "rm")
    text(d, (x - 15, top + height), "0", 17, SOFT, "mono", "rm")
    d.line((u(active), top, u(active), top + height), PALE, 2)
    text(d, (left + 5, top + 8), unit, 21, SOFT)
    for part, color in enumerate(COLORS):
        y = values[:, part]
        ok = visible[:, part]
        dot = f"{y[active]:.2f}" if bound < 100 else f"{y[active]:.1f}"
        text(d, (left + 4, top + 44 + part * 34), ("食指", "中指")[part], 23, color)
        text(
            d,
            (left + 145, top + 44 + part * 34),
            dot if ok[active] else "—",
            24,
            color,
            "mono",
            "rm",
        )
        for j in range(1, len(y)):
            if ok[j - 1] and ok[j]:
                d.line((u(j - 1), v(y[j - 1]), u(j), v(y[j])), color, 3)
        if ok[active]:
            a, b = u(active), v(y[active])
            d.ellipse((a - 7, b - 7, a + 7, b + 7), fill=color, outline=INK, width=2)


def frame(view, a, b, chapter, i, still):
    image = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(image)
    tick = grip.START + i
    ms = int(round(1000 * DT * tick))
    stage = chapter["update"]
    text(d, (40, 49), "推球减滑训练", 39)
    text(d, (319, 49), chapter["title"], 28, MINT)
    text(
        d,
        (945, 48),
        f"留出组 {chapter['profile']}  /  第 {chapter['slot'] + 1} 球",
        24,
        SOFT,
        anchor="mm",
    )
    text(d, (1468, 48), f"驱动延迟 {chapter['lag_ms']} ms", 24, SOFT, anchor="rm")
    text(
        d,
        (1640, 48),
        "定格" if still else "0.1×",
        24,
        AMBER if still else SOFT,
        anchor="rm",
    )
    text(d, (1879, 47), f"{ms} ms", 34, PALE, "mono", "rm")
    d.line((39, 90, 1879, 90), SLATE, 2)
    target = np.mean([p.xyz[i].mean(0) for p in (a, b)], axis=0)
    target[2] -= 0.007
    camera = (57, -7, 0.207, target)
    for x, take, label, tint in (
        (40, a, "起点", SOFT),
        (980, b, "重校瞄准" if stage is None else f"第 {stage} 次更新", MINT),
    ):
        text(d, (x + 4, 130), label, 29, tint)
        text(
            d,
            (x + 455, 130),
            f"双指承力 {take.together} / 58 ms",
            25,
            PALE if take.together == 58 else AMBER,
            anchor="mm",
        )
        text(d, (x + 894, 130), f"合计滑程 {take.travel:.2f} mm", 25, PALE, anchor="rm")
        photo = Image.fromarray(view.frame(take.clip, i, [0], camera=camera))
        overlay = ImageDraw.Draw(photo)
        for f, color in enumerate(COLORS):
            pt = take.xyz[i, f]
            cx, cy = view.project(pt)
            active = take.loaded[i, f]
            if active:
                end = view.project(pt + 0.09 * take.v[i, f])
                delta = np.subtract(end, (cx, cy))
                if np.linalg.norm(delta) > 15:
                    unit = delta / np.linalg.norm(delta)
                    n = np.array([-unit[1], unit[0]])
                    arrow = [
                        tuple((end - 11 * unit + 5 * s * n).round().astype(int))
                        for s in (-1, 1)
                    ]
                    for pen, width in ((INK, 8), (color, 4)):
                        overlay.line(((cx, cy), end), fill=pen, width=width)
                        overlay.line(
                            (arrow[0], end, arrow[1]),
                            fill=pen,
                            width=width,
                            joint="curve",
                        )
            overlay.ellipse(
                (cx - 10, cy - 10, cx + 10, cy + 10),
                fill=color if active else INK,
                outline=INK,
                width=3,
            )
            overlay.ellipse(
                (cx - 11, cy - 11, cx + 11, cy + 11), outline=color, width=2
            )
        image.paste(photo, (x, 166))
        text(d, (x + 4, 659), "手模间距", 23, SOFT)
        for f, color in enumerate(COLORS):
            v = take.mesh_gap[i, f]
            gap = f"{v:+.3f} mm" if np.isfinite(v) else "—"
            text(
                d, (x + 195 + f * 290, 659), ("食指", "中指")[f] + "  " + gap, 23, color
            )
        text(
            d,
            (x + 894, 659),
            "承力" if take.loaded[i].all() else "未达双指阈值",
            22,
            MINT if take.loaded[i].all() else AMBER,
            anchor="rm",
        )
        plot(
            d,
            x,
            707,
            take.force,
            np.ones_like(take.loaded),
            chapter["force_limit"],
            "法向力  N",
            i,
        )
        plot(
            d, x, 842, take.speed, take.loaded, chapter["speed_limit"], "滑速  mm/s", i
        )
        for k in (0, 11, 25, 40, 50):
            pos = x + 207 + round(682 * k / (TICKS - 1))
            text(
                d,
                (pos, 963),
                str(round((k + grip.START) * 1000 * DT)),
                18,
                SOFT,
                "mono",
                "mm",
            )
    d.line((39, 994, 1879, 994), SLATE, 2)
    text(d, (40, 1035), "蓝底为 462–520 ms 推球窗口。按指令时钟对齐。", 22, SOFT)
    text(
        d,
        (1879, 1035),
        "只有法向力大于 0.1 N 时才累计滑程。箭头显示球面相对指尖的切向速度投影。",
        22,
        SOFT,
        anchor="rm",
    )
    return image


def schedule(steps, calibrated):
    """Watch the weakest initial index update by update, then review all outcomes."""
    for k in range(1, steps + 1):
        yield "initial_index", k
    if calibrated:
        yield "before_aim", steps
        yield "before_aim", None
    for key in list(CAPTIONS)[0 if calibrated else 1 :]:
        yield key, None if calibrated else steps


@torch.no_grad()
def render(
    source,
    initial,
    trials,
    pulses,
    validation,
    output,
    *,
    calibrated=None,
    g1=None,
    preview=False,
):
    torch.set_num_threads(1)
    final, actors, data, results, run, info = load_runs(
        source, initial, trials, pulses, validation, calibrated
    )
    steps = len(run["pulse_sha256"]) - 1
    marks = np.cumsum([len(stage["history"]) for stage in run["stages"]]).tolist()
    before_aim = events(results[:-1], info["first_profile"]) if calibrated else None
    chapters = []
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        cursor = 0
        with closing(
            View(
                g1,
                *PHOTO,
                form="adaptive",
                broadcast=True,
                inscribed=True,
                middle_capsule=run.get("soft_release", False),
            )
        ) as view:
            hand = Surface(view.model, "right").geom
            cached = {}
            for key, k in schedule(steps, calibrated):
                pre = key == "before_aim"
                example = before_aim["final_pressure"] if pre else info["examples"][key]
                p, j = example["profile"], example["slot"]
                row = data[p, j : j + 1]
                if (p, j) not in cached:
                    world = instrumented_profile(
                        source, row["dynamic"][0], 0.0, np.zeros(4), motion=True
                    )
                    a = Release(world, actors[0], row)
                    a.measure(view, hand)
                    a.verify(results[0, p - info["first_profile"], j])
                    cached[p, j] = world, a
                world, a = cached[p, j]
                if k is not None:
                    restore(final, pulses, k, run["pulse_sha256"])
                b = Release(world, final if k is not None else actors[-1], row)
                b.measure(view, hand)
                if k is None or k in marks:
                    rank = -1 if k is None else 1 + marks.index(k)
                    b.verify(results[rank, p - info["first_profile"], j])
                q = focus("final_pressure" if pre else key, a, b)
                title = "重校前双指最弱" if pre else CAPTIONS[key]
                if pre and k is None:
                    title = "重校后同球复测"
                if key == "increased_sliding" and b.travel <= a.travel:
                    title = "滑程改善最少"
                hold = 24 if key == "initial_index" and k not in (steps, None) else 77
                chapter = dict(
                    case=key,
                    title=title,
                    update=k,
                    **example,
                    lag_ms=round(row["lag"].item() * 1000 * DT),
                    start_frame=cursor,
                    focus_frame=cursor + q,
                    focus_tick=q + grip.START,
                    end_frame=cursor + TICKS + hold,
                    before=a.record(q),
                    after=b.record(q),
                    force_limit=5 * int(np.ceil(max(a.force.max(), b.force.max()) / 5)),
                    speed_limit=50
                    * int(
                        np.ceil(max((p.speed * p.loaded).max() for p in (a, b)) / 50)
                    ),
                )
                chapters.append(chapter)
                print(
                    key,
                    k,
                    p,
                    j,
                    chapter["before"]["dual_ms"],
                    chapter["after"]["dual_ms"],
                    flush=True,
                )
                if preview:
                    if k in (1, steps, None):
                        frame(view, a, b, chapter, q, True).save(
                            output / f"{key}-{k}.jpg", quality=95
                        )
                else:
                    for t in range(TICKS):
                        image = frame(view, a, b, chapter, t, t == q)
                        if key == "initial_index" and k == steps and t == q:
                            image.save(output / "poster.jpg", quality=96)
                        for _ in range(1 + (hold if t == q else 0)):
                            yield image
                cursor = chapter["end_frame"]

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    verify_samples(trials / "pairs.npy", info["paired_sha256"])
    shutil.copyfile(validation / "run.json", output / "validation.json")
    shutil.copyfile(pulses / "run.json", output / "fit.json")
    if calibrated:
        shutil.copyfile(calibrated / "run.json", output / "retuned.json")
    write_json(
        output / "run.json",
        dict(
            kind="g1-traction-film",
            dt=DT,
            fps=FPS,
            frames=chapters[-1]["end_frame"],
            validation_sha256=file_sha256(output / "validation.json"),
            retuned_sha256=file_sha256(output / "retuned.json") if calibrated else None,
            before_aim=before_aim["final_pressure"] if calibrated else None,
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
    parser.add_argument("--calibrated", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
