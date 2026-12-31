"""G1 training film using real checkpoints and a verified ONNX arena run.

The coordinated wide shots draw independent courts in a shared view with
a static net. Only single-shot views use the corresponding dynamic net.
No interpolation between weights, poses, release states or ball paths.
"""

import argparse
import json
import shutil
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from record_g1_training import load
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SOFT, STAGES, result, text

from embodiedforge.basketball.film import _font, _offset
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H, FPS = 1920, 1080, 50
FOCUS = next(i for i, s in enumerate(SPOTS) if s.name == "R-Elbow")
GUIDE = next(i for i, s in enumerate(SPOTS) if s.name == "Top-Key-R")
LONG = max(range(len(SPOTS)), key=lambda i: SPOTS[i].distance)
ALL = tuple(range(len(SPOTS)))


@dataclass(frozen=True)
class Clip:
    name: str
    first: int
    stop: int
    step: int
    hold: int = 0
    snapshot: int | None = None

    @property
    def ticks(self):
        return range(self.first, self.stop, self.step)


def sequence(
    clean, hand_checkpoints=None, guide_checkpoints=None, *, paired_hands=False
):
    if paired_hands and not clean:
        raise ValueError("Synchronized hands require a clean arena replay")
    if guide_checkpoints:
        if hand_checkpoints or clean:
            raise ValueError("Choose one training film format")
        for i in guide_checkpoints:
            yield Clip("guide_load", 183, 242, 1, 45, i)
            yield Clip("guide_exit", 242, 271, 1, 5, i)
            yield Clip("training", 0, STEPS, 10, 18, i)
        yield Clip("guide_load", 183, 242, 1, 45)
        yield Clip("guide_exit", 242, 271, 1, 5)
        yield Clip("normal", 0, STEPS, 10)
        yield Clip("finale", 0, STEPS, 4)
        return
    if hand_checkpoints:
        if clean:
            raise ValueError("Choose an annotated training film or a clean replay")
        for i in hand_checkpoints:
            yield Clip("push", 197, 281, 1, 14, i)
            yield Clip("training", 0, STEPS, 10, 22, i)
        yield Clip("release", 180, 307, 1)
        yield Clip("normal", 0, STEPS, 10)
        yield Clip("finale", 0, STEPS, 4)
        return
    yield Clip("opening", 0, STEPS, 5)
    if not clean:
        for i in (0, 1, 2, 3, 5):
            yield Clip("training", 0, STEPS, 10, 20, i)
    yield Clip("formation", 0, STEPS, 5)
    if paired_hands:
        # One incoming pose per frame from reset through the end of the push.
        yield Clip("hands", 0, 281, 1)
    yield Clip("guide", 0, 246, 1)
    yield Clip("release", 180, 307, 1)
    yield Clip("follow", 124, 425, 2)
    yield Clip("flight", 252, 662, 2)
    yield Clip("net", 662, 860, 1)
    yield Clip("normal", 0, STEPS, 10)
    yield Clip("finale", 0, STEPS, 4)


def method(entry):
    return {
        "initial": "G1",
        "drive-feedback": "逆拟合",
        "finger-share": "GN",
        "finger-transition": "GN",
        "finger-reach": "GN",
        "finger-support": "GN",
        "finger-balance": "GN",
        "finger-spacing": "GN",
        "finger-ease": "GN",
        "finger-taper": "GN",
        "finger-entry": "GN",
        "drive-residual": "MLP",
        "adaptive-feedback": "逆拟合",
    }.get(entry["stage"], "APG")


def impact_points(record):
    """Locate the scored ball centres in the horizontal rim plane, in mm."""
    points = []
    for shot, poses in zip(record.shots, record.states, strict=True):
        path = poses[:, 36:39]
        z = path[:, 2] - RIM_HEIGHT
        for k in np.flatnonzero((z[:-1] > 0) & (z[1:] <= 0)):
            u = z[k] / (z[k] - z[k + 1])
            xy = 1000 * (path[k, :2] + u * (path[k + 1, :2] - path[k, :2]))
            if np.isclose(
                np.linalg.norm(xy), 10 * shot["radial_cm"], rtol=0, atol=1e-6
            ):
                points.append(xy)
                break
        else:
            raise ValueError("Scored crossing does not match the recorded ball")
    return points


def smooth(u):
    return u * u * (3 - 2 * u)


def badge(draw, x, y, line, color=MINT):
    draw.rounded_rectangle((x, y, x + 10, y + 32), 4, fill=color)
    text(draw, (x + 26, y + 15), line, 25, color)


def paired_cameras(path, angle, tick, release):
    """Opposing views of the same ball, following the last contact late in the shot."""
    center = path[tick].copy()
    if tick > release:
        center += 0.43 * (path[release] - center)
    # Camera motion is smooth. Robot, ball and net are sampled at integer ticks.
    turn = smooth(np.clip((tick - 142) / 116, 0.0, 1.0))
    retreat = smooth(np.clip((tick - release + 16) / 29, 0.0, 1.0))
    center[2] -= 0.041 + 0.003 * turn
    distance = 0.654 + 0.145 * turn + 0.135 * retreat
    return (
        (angle + 231 - 66 * turn, -14 + 2 * turn, distance, center),
        (angle + 43 + 27 * turn, -14 + 9 * turn, distance, center),
    )


def paired_frame(view, recording, tick, release):
    """Place the left and right hand cameras side by side at the same scale."""
    spot = SPOTS[FOCUS]
    path = recording.states[FOCUS, :, 36:39]
    canvas = Image.new("RGB", (W, H), "#07131f")
    half = W // 2
    for column, camera in enumerate(paired_cameras(path, spot.angle, tick, release)):
        image = view.frame(recording, tick, [FOCUS], camera=camera)
        canvas.paste(Image.fromarray(image[:, W // 4 : 3 * W // 4]), (column * half, 0))
    ImageDraw.Draw(canvas).rectangle((half - 2, 0, half + 1, H - 1), fill="#07131f")
    return canvas


def clean_fit(history):
    """Check the exact final checkpoint used by the recorded deployment."""
    info = json.loads((history / "run.json").read_bytes())
    if info.get("kind") not in (
        "g1-ball-response-inverse",
        "g1-near-reach",
        "g1-shallow-entry",
        "g1-distal-entry",
    ) or info["checkpoint_sha256"] != file_sha256(history / "checkpoint.json"):
        raise ValueError("Expected a matching inverse or release calibration")
    if info["kind"] == "g1-distal-entry":
        from fit_g1_distal_policy import TRAIN
        from g1_distal_entry import verify

        verify(history, info, TRAIN)
    if "wrist_reserve" in info:
        from g1_near_wrist import verify_fit

        verify_fit(history, info)
    return info


class Film:
    def __init__(self, view, folder, history, clean, recording=None):
        self.view, self.clean = view, clean
        self.history = history
        self.progress = history / "progress.json"
        if clean and not self.progress.is_file():
            # For a clean replay trained with paired balls only the final
            # checkpoint is needed. Its inverse snapshots have their own film.
            self.progress = history / "run.json"
            self.entries = [clean_fit(history)]
        else:
            self.entries = json.loads(self.progress.read_bytes())["snapshots"]
        self.camera_data = recording or load_recording(folder / "arena")
        run = self.camera_data.run
        self.summary = run["summaries"]["policy"]
        self.policy = run["policy_sha256"]
        manifest = json.loads((folder / "deploy/manifest.json").read_bytes())
        if (
            run["court"] != "arena"
            or run["form"] != "adaptive"
            or run["court_sha256"] != manifest["court_sha256"]
            or self.policy != manifest["policy_sha256"]
            or self.policy != file_sha256(folder / "deploy/policy.onnx")
            or manifest["checkpoint_sha256"] != self.entries[-1]["checkpoint_sha256"]
            or self.camera_data.hand_region_loads_n is None
        ):
            raise ValueError(
                "Expected the final policy and its matching adaptive court replay"
            )
        self.hand = self.camera_data.shots[FOCUS]["hands"]
        self.path = self.camera_data.states[FOCUS, :, 36:39]
        self.release = round(self.hand["right"]["last_load_s"] / DT)
        self.guide = round(self.hand["left"]["last_load_s"] / DT)
        self.loads = self.camera_data.hand_region_loads_n[FOCUS]
        self.active = None
        self.surface = None

    def start(self, clip):
        self.active = (
            load(self.history, clip.snapshot)
            if clip.snapshot is not None
            else self.camera_data
        )
        if self.camera_data.inscribed and clip.name == "training":
            self.points = impact_points(self.active)
        if self.surface is None and clip.name == "guide_load":
            from audit_g1_hands import Surface

            self.surface = Surface(self.view.model, "left")

    def scene(self, clip, k, u):
        s = SPOTS[FOCUS]
        name = clip.name
        f = smooth(u)
        if name in ("opening", "normal"):
            j = LONG if name == "opening" else 7
            p = SPOTS[j]
            angle = 67 + 17 * f if j == LONG else 93
            return (
                [j],
                (p.angle + angle, -8, 7.62 - 0.38 * f, [*(p.origin * 0.46), 1.82]),
                False,
            )
        if name == "training":
            return ALL, (5, -22, 9.52, [-1.38, 0, 1.76]), True
        if name in ("guide_load", "guide_exit"):
            pos = self.active.states[GUIDE, k, 36:39].copy()
            pos[2] -= 0.050
            lens = (SPOTS[GUIDE].angle + 231, -10, 0.67, pos)
            return [GUIDE], _offset(lens, 0.112), False
        if name == "push":
            path = self.active.states[FOCUS, :, 36:39]
            pos = path[k].copy()
            pos[2] -= 0.072
            release = round(self.active.shots[FOCUS]["release_s"] / DT)
            if k > release:
                pos += 0.4 * (path[release] - pos)
            lens = (s.angle + 42 - 9 * f, -6, 0.71, pos)
            return [FOCUS], _offset(lens, 0.113), False
        if name == "formation":
            return ALL, (43 - 24 * f, -28, 10.28, [-1.33, 0, 1.75]), True
        if name == "finale":
            return ALL, (-20 + 33 * f, -14 - 7 * f, 9.28, [-1.36, 0, 1.74]), True
        if name in ("guide", "release"):
            # Follow the ball. After release keep both the fingertips and
            # the departing ball in view, even at the end of the slow shot.
            pos = self.path[k].copy()
            if name == "guide":
                pos[2] -= 0.035
                camera = (s.angle + 229 + 26 * f, -9 - 3 * f, 0.87 + 0.055 * f, pos)
            else:
                pos[2] -= 0.026 + 0.038 * f
                if k > self.release:
                    pos += 0.36 * (self.path[self.release] - pos)
                camera = (s.angle + 83 - 14 * f, -7 + 7 * f, 0.97 + 0.41 * f, pos)
            return (
                [FOCUS],
                _offset(camera, 0.0 if self.clean else camera[2] * 0.095),
                False,
            )
        if name == "follow":
            center = [*(s.origin * 0.90), 1.12 + min(0.23, 0.6 * f)]
            return [FOCUS], (s.angle + 211 - 29 * f, -6, 2.79 + 0.46 * f, center), False
        if name == "flight":
            center = self.path[k].copy()
            center[2] -= 0.19
            camera = (s.angle + 90 - 42 * f, -8 - 7 * f, 3.92 - 1.20 * f, center)
            return [FOCUS], camera, not self.clean
        if name == "net":
            return (
                [FOCUS],
                (32 + 23 * f, -15 + 11 * f, 2.55, [0.0, 0.0, 3.02 - 0.16 * f]),
                False,
            )
        raise ValueError("Unknown shot")

    def training(self, draw, clip):
        entry = self.entries[clip.snapshot]
        row = entry["summary"]
        draw.rounded_rectangle((46, 44, 418, 454), 18, fill=(5, 17, 30, 225))
        badge(draw, 78, 76, method(entry) + "     /     " + STAGES[entry["stage"]])
        text(
            draw,
            (76, 160),
            f"{clip.snapshot:02} / {len(self.entries) - 1:02}",
            49,
            PALE,
            "mono",
        )
        text(draw, (76, 217), "权重快照", 23, SOFT)
        draw.line((78, 251, 381, 251), fill="#315063", width=2)
        for n, (label, key, shade) in enumerate(
            (
                ("进球", "made", PALE),
                ("合规空心", "valid_swishes", MINT),
                ("碰筐", "rim_contacts", AMBER),
            )
        ):
            y = 291 + n * 58
            text(draw, (77, y), label, 27, SOFT)
            text(draw, (381, y), str(row[key]), 36, shade, "mono", "rm")
        if self.camera_data.inscribed:
            self.scatter(draw, row)
            return
        draw.rounded_rectangle((1538, 44, 1874, 460), 18, fill=(5, 17, 30, 219))
        text(draw, (1570, 91), "本轮 16 球", 27)
        for i, shot in enumerate(self.active.shots):
            x = 1570 + i % 4 * 70
            y = 132 + i // 4 * 65
            color = result(shot)[1]
            draw.rounded_rectangle((x, y, x + 60, y + 55), 7, fill=color)
            text(draw, (x + 30, y + 27), f"{i + 1:02}", 23, INK, "mono", "mm")
        for j, (word, color) in enumerate(
            (("空心", MINT), ("命中", AMBER), ("未中", RED))
        ):
            x = 1570 + 94 * j
            draw.ellipse((x, 408, x + 14, 422), fill=color)
            text(draw, (x + 21, 414), word, 20, color)
        self.bottom(
            draw,
            "独立轨迹叠加    /    静态球网",
            f"平均外推偏心距    {row['mean_free_radial_cm']:.2f} cm",
        )

    def scatter(self, draw, row):
        """The scale stays fixed across checkpoints, even for a tight cluster."""
        draw.rounded_rectangle((1504, 44, 1874, 508), 18, fill=(5, 17, 30, 226))
        text(draw, (1533, 90), "16 球过圈位置", 28)
        text(draw, (1533, 133), "俯视   /   每圈 10 mm", 22, SOFT)
        cx, cy = 1689, 322
        scale = 145 / max(
            30, 10 * np.ceil(max(e["summary"]["max_radial_cm"] for e in self.entries))
        )
        outer = round(30 * scale)
        for j in (1, 2, 3):
            r = round(10 * j * scale)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline="#496379", width=2)
        draw.line((cx - outer, cy, cx + outer, cy), fill="#43607a")
        draw.line((cx, cy - outer, cx, cy + outer), fill="#43607a")
        for (x, y), shot in zip(self.points, self.active.shots, strict=True):
            a, b = round(cx + scale * x), round(cy - scale * y)
            draw.ellipse(
                (a - 5, b - 5, a + 5, b + 5), fill=result(shot)[1], outline=INK, width=1
            )
        self.bottom(
            draw,
            "独立轨迹叠加    /    静态球网",
            f"平均偏差   {10 * row['mean_radial_cm']:.2f} mm    /    最大   {10 * row['max_radial_cm']:.2f} mm",
        )

    def bottom(self, draw, left, right):
        face = _font(25, "cn")
        front = round(draw.textlength(left, font=face))
        end = round(draw.textlength(right, font=face))
        draw.rounded_rectangle((44, 965, 92 + front, 1035), 12, fill=(4, 15, 26, 215))
        text(draw, (68, 998), left, 25)
        draw.rounded_rectangle((1816 - end, 965, 1876, 1035), 12, fill=(4, 15, 26, 215))
        text(draw, (1846, 998), right, 25, MINT, anchor="rm")

    def fingers(self, draw, clip, k):
        on_left = clip.name == "guide"
        color = AMBER if on_left else MINT
        draw.rounded_rectangle((44, 44, 433, 820), 20, fill=(4, 15, 26, 225))
        badge(draw, 74, 78, "左手视角" if on_left else "右手视角", color)
        if k < self.guide:
            title = "双手托球" if k < 165 else "抬球"
        elif k < self.release:
            title = "左手离球"
        else:
            title = "右手出球"
        text(draw, (73, 166), title, 46)
        text(draw, (74, 233), f"{1000 * k * DT:03.0f} ms", 32, PALE, "mono")
        text(draw, (398, 233), "0.1×", 26, SOFT, "mono", "rm")
        draw.line((74, 278, 402, 278), fill="#2e475a", width=2)
        text(draw, (74, 324), "手部法向力", 26)
        text(draw, (401, 324), "N", 24, SOFT, "mono", "rm")
        labels = ("拇指", "食指", "中指", "无名指", "小指", "掌面")
        keys = ("thumb", "index", "middle", "ring", "little", "palm")
        loads = self.loads[k]
        for n, (label, key) in enumerate(zip(labels, keys, strict=True)):
            y = 466 + 48 * n
            text(draw, (238, y), label, 21, SOFT, anchor="mm")
            for j, tint in enumerate((AMBER, MINT)):
                val = loads[j, REGIONS.index(key)]
                x = 167 + 142 * j
                text(
                    draw,
                    (x, y),
                    f"{val:.2f}",
                    21,
                    tint if val >= 0.1 else "#8097a8",
                    "mono",
                    "rm" if j == 0 else "lm",
                )
        for i, (x, tint) in enumerate(((126, AMBER), (350, MINT))):
            text(draw, (x, 389), f"{loads[i].sum():.1f}", 39, tint, "mono", "mm")
            text(draw, (x, 428), ("左手", "右手")[i], 19, tint, anchor="mm")
        draw.line((74, 738, 402, 738), fill="#2e475a", width=2)
        text(draw, (74, 778), "刚性手模     /     500 Hz", 23, SOFT)
        lead = self.hand["guide_lead_ms"]
        subtitle = (
            "右侧肘区    /    2.20 m" if on_left else f"左手提前 {lead:.0f} ms 离球"
        )
        timing = f"离球    左手 {self.guide * 1000 * DT:.0f} ms    右手 {self.release * 1000 * DT:.0f} ms"
        self.bottom(draw, subtitle, "指端、指节与掌面接触力" if on_left else timing)

    def push(self, draw, clip, k):
        entry = self.entries[clip.snapshot]
        loads = self.active.hand_region_loads_n[FOCUS, :, 1]
        draw.rounded_rectangle((46, 44, 593, 881), 20, fill=(4, 15, 26, 229))
        badge(
            draw,
            79,
            85,
            f"{method(entry)}     /     权重快照  {clip.snapshot:02}  /  {len(self.entries) - 1:02}",
        )
        stage = STAGES[entry["stage"]] if clip.snapshot else "训练前"
        text(draw, (76, 176), stage, 48)
        label = (
            "起始策略" if not clip.snapshot else f"阶段内更新  {entry['updates']}  步"
        )
        text(draw, (78, 242), label, 25, SOFT)
        draw.line((78, 289, 556, 289), fill="#254359", width=2)
        text(draw, (78, 340), "右手法向力", 28)
        text(draw, (554, 340), "N", 25, SOFT, "mono", "rm")
        for j, (key, name, tint) in enumerate(
            (
                ("middle", "中指", AMBER),
                ("index", "食指", MINT),
                ("ring", "无名指", "#85bcff"),
            )
        ):
            value = loads[k, REGIONS.index(key)]
            y = 419 + 104 * j
            text(draw, (78, y), name, 27, tint)
            text(draw, (554, y), f"{value:.1f}", 41, PALE, "mono", "rm")
            draw.rounded_rectangle((78, y + 35, 554, y + 46), 5, fill="#20374b")
            if value >= 0.1:
                draw.rounded_rectangle(
                    (78, y + 35, 78 + round(476 * min(value / 65, 1)), y + 46),
                    5,
                    fill=tint,
                )
        draw.line((78, 710, 556, 710), fill="#254359", width=2)
        text(draw, (78, 760), "16 球右手单指峰值", 24, SOFT)
        peak = entry["digits"]["right_peak_digit_n"]["max"]
        text(draw, (555, 760), f"{peak:.1f} N", 31, PALE, "mono", "rm")
        calibrated = self.camera_data.inscribed
        label = "16 球平均过圈偏差" if calibrated else "16 球合规空心"
        text(draw, (78, 826), label, 24, SOFT)
        text(
            draw,
            (555, 826),
            f"{10 * entry['summary']['mean_radial_cm']:.2f} mm"
            if calibrated
            else f"{entry['summary']['valid_swishes']} / 16",
            31,
            MINT,
            "mono",
            "rm",
        )
        self.bottom(
            draw,
            f"右侧肘区   /   2.20 m   /   {k * 1000 * DT:.0f} ms   /   0.1×",
            "刚性手模    /    500 Hz 仿真",
        )

    def guide_detail(self, draw, clip, k):
        """Report the distance to the actual rendered triangles in this frame."""
        data = self.view.data
        ball = data.geom_xpos[self.view.model.geom("ball").id]
        center = self.surface.local(data, ball)
        gap = float(self.surface.distance(center[None])[0] - BALL_RADIUS) * 1000
        loads = self.active.hand_region_loads_n[GUIDE, k]
        little = loads[0, REGIONS.index("little")]
        left, right = loads.sum(axis=1)
        if clip.snapshot is None:
            title, step = "ONNX 回放", "部署策略"
        else:
            entry = self.entries[clip.snapshot]
            title = STAGES[entry["stage"]] if clip.snapshot else "校准前"
            step = f"快照  {clip.snapshot:02}  /  {len(self.entries) - 1:02}"
            if clip.snapshot:
                step += f"    ·    阶段内第 {entry['updates']} 步"
        draw.rounded_rectangle((46, 44, 592, 857), 20, fill=(4, 15, 26, 228))
        badge(draw, 78, 83, "G1     /     辅助手撤离")
        text(draw, (76, 172), title, 48)
        text(draw, (78, 237), step, 24, SOFT)
        draw.line((78, 284, 555, 284), fill="#254359", width=2)
        highlight = AMBER if gap > 0 and left > 1e-6 else MINT
        text(draw, (78, 332), "左手外观与篮球的间隙", 26)
        text(draw, (78, 417), f"{gap:+.3f}", 57, highlight, "mono")
        text(draw, (553, 421), "mm", 29, SOFT, "mono", "rm")
        text(draw, (78, 492), "负值为重叠，正值为分离", 24, SOFT)
        draw.line((78, 542, 555, 542), fill="#254359", width=2)
        for n, (label, value, tint) in enumerate(
            (
                ("左小指", little, AMBER),
                ("左手合计", left, PALE),
                ("右手合计", right, MINT),
            )
        ):
            y = 604 + n * 88
            text(draw, (78, y), label, 26, tint)
            text(draw, (555, y), f"{value:.2f} N", 32, tint, "mono", "rm")
        self.bottom(
            draw,
            f"弧顶右侧   /   {SPOTS[GUIDE].distance:.2f} m   /   {1000 * k * DT:.0f} ms",
            "482 ms 定格" if k == 241 else "手模距离与法向力    /    0.1×",
        )
        return dict(
            tick=k,
            gap_mm=gap,
            left_n=float(left),
            right_n=float(right),
            little_n=float(little),
        )

    def overlay(self, draw, clip, k):
        name = clip.name
        if name in ("guide_load", "guide_exit"):
            self.measurement = self.guide_detail(draw, clip, k)
            return
        if name == "push":
            self.push(draw, clip, k)
            return
        if name == "training":
            self.training(draw, clip)
            return
        if name in ("guide", "release"):
            self.fingers(draw, clip, k)
            return
        if name == "opening":
            draw.rounded_rectangle((46, 44, 596, 279), 18, fill=(4, 15, 26, 216))
            badge(draw, 81, 79, "EMBODIEDFORGE    /    APG")
            text(draw, (75, 163), "G1 投篮训练", 60)
            text(draw, (79, 232), "可微仿真    ·    策略部署回放", 27, SOFT)
            self.bottom(draw, "弧顶远投    /    3.20 m", "ONNX    /    0.5×")
            return
        shot = self.active.shots[FOCUS]
        if name in ("formation", "finale"):
            draw.rounded_rectangle((46, 44, 456, 305), 18, fill=(4, 15, 26, 219))
            badge(draw, 76, 78, "ONNX    /    训练完成")
            text(
                draw,
                (76, 163),
                f"{self.summary['valid_swishes']} / {len(ALL)}",
                55,
                PALE,
                "mono",
            )
            text(draw, (76, 240), "固定站位合规空心", 27, SOFT)
            self.bottom(
                draw,
                "16 条独立轨迹叠加    /    静态球网",
                f"平均过筐偏心距    {self.summary['mean_radial_cm'] * 10:.2f} mm",
            )
            return
        if name == "follow":
            self.bottom(
                draw,
                "出手与随挥    /    0.2×",
                f"出手时刻    {shot['release_s'] * 1000:.0f} ms",
            )
        elif name == "flight":
            velocity = shot["release_speed_m_s"]
            self.bottom(
                draw,
                f"离手速度    {velocity:.2f} m/s",
                f"最高点    {shot['apex_m']:.2f} m    /    0.2×",
            )
        elif name == "net":
            event = shot["net"]["first_contact_s"]
            label = (
                "首次触网" if event is not None and k * DT >= event else "篮球与篮网"
            )
            if event is not None and k * DT >= event:
                label += f"    {1000 * event:.0f} ms"
            self.bottom(
                draw,
                label,
                f"过筐偏心距    {10 * shot['radial_cm']:.2f} mm    /    0.1×",
            )
        else:
            self.bottom(draw, "右侧底角    /    2.25 m", "正常速度    /    1×")

    def frame(self, clip, k):
        if clip.name == "hands":
            return paired_frame(self.view, self.camera_data, k, self.release)
        u = (k - clip.first) / (clip.ticks[-1] - clip.first)
        ids, camera, traces = self.scene(clip, k, u)
        rgb = self.view.frame(self.active, k, ids, camera=camera, traces=traces)
        canvas = Image.fromarray(rgb)
        if not self.clean:
            self.overlay(ImageDraw.Draw(canvas, "RGBA"), clip, k)
        return canvas


def render(
    folder,
    history,
    output,
    *,
    g1=None,
    preview=False,
    clean=False,
    hand_checkpoints=None,
    guide_checkpoints=None,
    paired_hands=False,
):
    clean = clean or paired_hands
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    recording = load_recording(folder / "arena")
    with closing(
        View(
            g1,
            W,
            H,
            form="adaptive",
            broadcast=True,
            inscribed=recording.inscribed,
            middle_capsule=recording.middle_capsule,
            distal_capsules=recording.distal_capsules,
        )
    ) as view:
        film = Film(view, folder, history, clean, recording)
        clips = list(
            sequence(
                clean, hand_checkpoints, guide_checkpoints, paired_hands=paired_hands
            )
        )
        if preview:
            for i, clip in enumerate(clips):
                film.start(clip)
                for f in (0, 0.54, 1 if clip.name == "guide_load" else 0.91):
                    k = clip.ticks[round(f * (len(clip.ticks) - 1))]
                    film.frame(clip, k).save(
                        output / f"{i:02}-{clip.name}-{k}.jpg", quality=95
                    )
            return

        def frames():
            start = 0
            for clip in clips:
                film.start(clip)
                info = asdict(clip)
                if clip.name == "hands":
                    info["spot"] = SPOTS[FOCUS].name
                if clip.snapshot is not None:
                    info["checkpoint_sha256"] = film.entries[clip.snapshot][
                        "checkpoint_sha256"
                    ]
                chapters.append(dict(**info, start_frame=start))
                print("Scene", start, clip.name, clip.snapshot, flush=True)
                for k in clip.ticks:
                    image = film.frame(clip, k)
                    if clip.name == "guide_load" and k == 241:
                        chapters[-1]["measurement"] = film.measurement
                        if clip.snapshot is None:
                            image.save(output / "poster.jpg", quality=97)
                    if clip.name == "formation" and k == 500:
                        image.save(output / "poster.jpg", quality=97)
                    if clip.name == "guide" and k == 104:
                        image.save(output / "grip.jpg", quality=97)
                    if (
                        clip.name == "push"
                        and clip.snapshot == hand_checkpoints[-1]
                        and k == 250
                    ):
                        image.save(output / "poster.jpg", quality=97)
                    yield image
                for _ in range(clip.hold):
                    yield image
                start += len(clip.ticks) + clip.hold

        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-training-film",
            fps=FPS,
            dt=DT,
            clean=clean,
            chapters=chapters,
            frames=sum(len(c.ticks) + c.hold for c in clips),
            policy_sha256=film.policy,
            progress_sha256=file_sha256(film.progress),
            evaluation_sha256=file_sha256(folder / "arena/run.json"),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--clean", action="store_true")
    p.add_argument(
        "--paired-hands",
        action="store_true",
        help="Show synchronized left and right views of one throw. Includes --clean.",
    )
    p.add_argument(
        "--guide-checkpoints",
        nargs="+",
        type=int,
        help="Show the guide-hand separation and individual loads at each saved step",
    )
    p.add_argument(
        "--hand-checkpoints",
        nargs="+",
        type=int,
        help="Alternate finger close-ups and all sixteen trajectories",
    )
    render(**vars(p.parse_args()))
