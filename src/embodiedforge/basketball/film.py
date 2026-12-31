"""Silent, instrumented replay of a verified G1 evaluation."""

import numpy as np
from PIL import Image, ImageDraw

from .encoders import APPLY, OBSERVE
from .fonts import _font
from .motion import DECISION, LATE_SAMPLES, SENSE, SPOTS, STEPS, correction_timing
from .scene import DT, RIM_HEIGHT
from .view import shot_net

WHITE = "#f5fafb"
CYAN = "#68f1df"
GOLD = "#ffbc57"
MUTED = "#c4d9e2"
INK = "#051525"
# Each chapter is measured in seconds of video, independent of the physics clock.
CHAPTERS = (
    ("overview", 5),
    ("comparison", 6),
    ("release", 5),
    ("flight", 5),
    ("rim", 4),
    ("summary", 5),
)


def _shade(w, h, side):
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    mask = np.maximum(
        0.88 * np.clip(1 - y / 0.15, 0, 1), 0.9 * np.clip((y - 0.74) / 0.26, 0, 1)
    )
    if side:
        mask = np.maximum(mask, 0.97 * np.clip(1.37 - x / 0.29, 0, 1))
    shadow = Image.new("RGBA", (w, h), INK)
    shadow.putalpha(
        Image.fromarray(np.broadcast_to(mask * 255, (h, w)).astype(np.uint8))
    )
    return shadow


def _offset(camera, amount):
    """Move the view horizontally in camera space, leaving room for readouts."""
    az, el, distance, center = camera
    a = np.deg2rad(az)
    return (
        az,
        el,
        distance,
        np.array(center) - amount * np.array([np.sin(a), -np.cos(a), 0.0]),
    )


def _cm(value):
    if value is None:
        return "—"
    return f"{10 * value:.2f} mm" if value < 1 else f"{value:.2f} cm"


class Film:
    """All values, colors and paths are driven by recorded samples or scores."""

    def __init__(self, view, data, prior, size, focus, language):
        self.view, self.data, self.prior = view, data, prior
        self.w, self.h = size
        self.scale = self.w / 1600
        self.shadows = [_shade(*size, side) for side in (False, True)]
        self.cn = language != "en" and _font(20, "cn") is not None
        self.index = focus
        self.spot = SPOTS[focus]
        self.row = data.shots[focus]
        self.path = data.states[focus, :, 36:39]
        self.net = shot_net(data, focus)
        self.long = max(range(len(SPOTS)), key=lambda i: SPOTS[i].distance)
        self.net_long = [shot_net(r, self.long) for r in (prior, data)]
        self.stats = data.run["summaries"]
        self.overhead = data.run.get("form") == "overhead"
        self.encoder_only = data.run.get("encoders_sha256") is not None
        self.late = data.run["correction_sha256"] is not None or self.encoder_only

    def tr(self, cn, en):
        return cn if self.cn else en

    def text(self, x, y, text, size, color=WHITE, *, anchor="lm", font="bold"):
        if self.cn and any(ord(c) > 0x3000 for c in text):
            font = "cn"
        self.draw.text(
            (x * self.scale, y * self.scale),
            text,
            font=_font(round(size * self.scale), font),
            fill=color,
            anchor=anchor,
        )

    def line(self, x0, y0, x1, y1, color, width=2):
        self.draw.line(
            tuple(v * self.scale for v in (x0, y0, x1, y1)),
            color,
            max(1, round(width * self.scale)),
        )

    def canvas(self, pixels, side=True):
        self.image = Image.fromarray(pixels)
        self.image.paste(self.shadows[side], mask=self.shadows[side].getchannel("A"))
        self.draw = ImageDraw.Draw(self.image)
        for i in range(3):
            x = 68 + 10 * i
            self.line(x, 66, x + 9, 44, CYAN if i < 2 else WHITE, 5)
        self.text(116, 54, "EmbodiedForge", 28)
        self.text(372, 55, "G1   /   MUJOCO", 19, MUTED, font="mono")

    def section(self, chapter, title):
        self.text(1536, 54, f"{chapter:02d}   /   {title}", 23, anchor="rm")

    def number(self, y, value, label, tint=WHITE):
        self.text(68, y, str(value), 47, tint)
        self.text(70, y + 48, label, 23, MUTED)

    def footer(self, tick):
        self.text(
            68,
            836,
            f"{self.spot.name}    /    {self.spot.distance:.2f} m    /    {self.spot.angle:+.0f}°",
            26,
        )
        self.text(
            1536, 836, f"t   {tick * DT:05.3f} s", 24, CYAN, anchor="rm", font="mono"
        )

    def formation(self, tick, az, zoom):
        camera = _offset((az, -27, zoom, [-1.34, 0, 1.58]), 1.64)
        self.canvas(
            self.view.frame(
                self.data, tick, range(len(SPOTS)), camera=camera, traces=True
            )
        )

    def overview(self, f):
        self.formation(round(25 + 465 * f), 25 - 20 * f, 11.3 - 0.95 * f)
        self.section(1, self.tr("16 次独立仿真叠加", "16 independent trials"))
        title = (
            self.tr("G1 右手投篮", "G1 right-hand shot")
            if self.overhead
            else self.tr("G1 原地投篮", "G1 set shot")
        )
        self.text(68, 214, title, 66)
        self.text(
            70,
            292,
            self.tr("可微接触仿真  ×  APG", "Contact adjoints  ×  APG"),
            30,
            CYAN,
        )
        self.line(70, 356, 406, 356, "#4a6979")
        stats = self.stats["policy"]
        self.text(63, 451, f"{stats['swishes']} / {stats['shots']}", 89, WHITE)
        self.text(70, 536, self.tr("空心命中", "Swishes"), 27, MUTED)
        self.number(
            652,
            _cm(stats["mean_radial_cm"]),
            self.tr("平均过筐偏差", "Mean radial error"),
            CYAN,
        )
        for x, color, label in (
            (68, GOLD, "2.00 – 2.40 m"),
            (340, CYAN, "2.75 – 3.20 m"),
        ):
            self.line(x, 834, x + 39, 834, color, 5)
            self.text(x + 57, 832, label, 23)
        self.text(
            1536,
            832,
            self.tr("站位方位角  ±62°", "Court bearings  ±62°"),
            24,
            anchor="rm",
        )

    def comparison(self, f):
        idx = self.long
        tick = round(min(f / 0.93, 1.0) * 802)
        spot = SPOTS[idx]
        camera = (spot.angle + 65, -10, 8.68, [*(spot.origin * 0.46), 1.72])
        out = np.empty((self.h, self.w, 3), np.uint8)
        for i, recording in enumerate([self.prior, self.data]):
            raw = self.view.frame(
                recording, tick, [idx], camera=camera, net=self.net_long[i], traces=True
            )
            out[:, i * self.w // 2 : (i + 1) * self.w // 2] = raw[
                :, self.w // 4 : 3 * self.w // 4
            ]
        self.canvas(out, False)
        self.line(800, 0, 800, 900, INK, 5)
        self.section(2, self.tr("同一站位   /   3.20 m", "Same shot   /   3.20 m"))
        for i, recording in enumerate([self.prior, self.data]):
            stats = self.stats[("reference", "policy")[i]]
            row = recording.shots[idx]
            x = 66 + 800 * i
            label = (
                self.tr("固定参考动作", "Fixed reference")
                if i == 0
                else self.tr("APG 策略", "APG policy")
            )
            color = GOLD if i == 0 else CYAN
            self.text(x, 130, label, 38, color)
            title = self.tr("本球过筐偏差", "This shot's radial error")
            self.text(x, 770, title, 22, MUTED)
            self.text(x, 830, _cm(row["radial_cm"]), 39)
            self.text(x + 390, 770, self.tr("16 个站位", "All 16 spots"), 22, MUTED)
            scores = self.tr(
                f"投中 {stats['made']}    空心 {stats['swishes']}",
                f"{stats['made']} made    {stats['swishes']} clean",
            )
            self.text(x + 390, 830, scores, 30, color)

    def release(self, f):
        tick = round(21 + 196 * f)
        start = self.spot.origin
        towards = -start / self.spot.distance
        lift = np.clip((tick - 122) / 110, 0, 1)
        camera = _offset(
            (
                self.spot.angle + 98 + 9 * f,
                -6,
                1.88,
                [*(start + 0.17 * towards), 1.05 + 0.43 * lift],
            ),
            0.31,
        )
        self.canvas(self.view.frame(self.data, tick, [self.index], camera=camera))
        self.section(3, self.tr("出手慢放   /   500 Hz", "Release   /   500 Hz"))
        grip_update = self.encoder_only and not self.overhead
        first = OBSERVE if grip_update else SENSE.stop - 1
        windows, _ = correction_timing(self.data.run.get("form", "two-hand"))
        second = (LATE_SAMPLES if grip_update else windows)[-1]
        release = round(self.row["release_s"] / DT)
        phases = [
            (
                first,
                self.tr("关节读数", "Joint sensing")
                if self.encoder_only
                else self.tr("持球测量", "Observation"),
            )
        ]
        if self.late:
            phases.append((second, self.tr("出手前复测", "Late sensing")))
        guide = self.row.get("hands", {}).get("left", {}).get("last_load_s")
        if self.overhead and guide is not None:
            phases.append(
                (round(guide / DT), self.tr("左手停止托球", "Guide hand off"))
            )
            phases.append((release, self.tr("右手出球", "Right hand release")))
        else:
            phases.append((release, self.tr("篮球离手", "Release")))
        for i, (t, label) in enumerate(phases):
            y = 223 + 102 * i if len(phases) == 4 else 266 + 116 * i
            color = CYAN if tick >= t else MUTED
            self.line(70, y - 28, 70, y + 35, color, 5)
            self.text(94, y - 20, f"{1000 * t * DT:.0f} ms", 22, color, font="mono")
            self.text(94, y + 21, label, 30)
        if self.overhead and guide is not None and tick >= round(guide / DT):
            self.text(68, 648, self.tr("左手提前离球", "Guide hand lead"), 24, MUTED)
            self.text(
                68, 707, f"{(self.row['release_s'] - guide) * 1000:.0f} ms", 36, GOLD
            )
        elif tick >= second and self.late:
            amount = self.row["max_correction_rad"] * 1000
            label = self.tr("后段关节修正", "Late joint change")
            self.text(68, 648, label, 24, MUTED)
            value = (
                f"{amount:.2f} mrad" if amount else self.tr("无需修正", "No adjustment")
            )
            self.text(68, 707, value, 36, GOLD)
        elif tick >= first:
            step = APPLY if grip_update else DECISION
            label = (
                self.tr("持球修正", "Grip change")
                if grip_update
                else self.tr("开始执行策略", "First action")
            )
            self.text(68, 648, label, 24, MUTED)
            self.text(68, 707, f"{1000 * DT * step:.0f} ms", 36, GOLD)
        self.footer(tick)

    def flight(self, f):
        tick = round(55 + 693 * f)
        camera = _offset(
            (
                self.spot.angle + 74 + 13 * f,
                -14 + 4 * f,
                8.62,
                [*(self.spot.origin * 0.46), 1.72],
            ),
            1.16,
        )
        self.canvas(
            self.view.frame(
                self.data, tick, [self.index], camera=camera, net=self.net, traces=True
            )
        )
        self.section(4, self.tr("完整球路", "Ball flight"))
        self.number(
            240,
            f"{self.path[tick, 2]:.2f} m",
            self.tr("当前球心高度", "Ball height"),
            CYAN,
        )
        self.number(
            414,
            f"{self.row['release_speed_m_s']:.2f} m/s",
            self.tr("离手速度", "Release speed"),
        )
        self.number(
            588,
            f"{self.row['backspin_rad_s']:+.1f} rad/s",
            self.tr("离手后旋", "Backspin"),
        )
        self.footer(tick)

    def rim(self, f):
        height = self.path[:, 2] - RIM_HEIGHT
        crosses = np.flatnonzero((height[:-1] > 0) & (height[1:] <= 0))
        crossing = crosses[0] if len(crosses) else height.argmax()
        tick = int(np.clip(round(crossing - 140 + 250 * f), 0, STEPS))
        camera = _offset((49 + 13 * f, -24, 2.38, [0.03, -0.01, 3.04]), 0.34)
        self.canvas(
            self.view.frame(self.data, tick, [self.index], camera=camera, net=self.net)
        )
        self.section(5, self.tr("篮圈高度   /   3.05 m", "Rim height   /   3.05 m"))
        self.number(
            235, _cm(self.row["radial_cm"]), self.tr("过筐偏差", "Radial error"), CYAN
        )
        self.number(
            398,
            f"{self.row['clearance_lower_mm']:.1f} mm",
            self.tr("最小间隙下界", "Clearance lower bound"),
        )
        if tick >= crossing + 24:
            result = (
                self.tr("命中", "Made")
                if self.row["made"]
                else self.tr("未命中", "Missed")
            )
            if self.row["swish"]:
                result = self.tr("空心命中", "Swish")
            self.text(66, 604, result, 50, GOLD)
        self.footer(tick)

    def summary(self, f):
        self.formation(round(190 + 560 * f), -24 + 25 * f, 11.1 + 0.5 * f)
        self.section(6, self.tr("16 次独立仿真叠加", "16 independent trials"))
        stats = self.stats["policy"]
        self.text(66, 175, self.tr("仿真验收", "Evaluation"), 57)
        self.number(
            290,
            f"{stats['valid_swishes']} / {stats['shots']}",
            self.tr("动作合格且空心", "Valid swishes"),
            CYAN,
        )
        self.number(
            418,
            f"{stats['max_foot_slip_mm']:.2f} mm",
            self.tr("最大脚底位移", "Max foot displacement"),
        )
        self.number(
            546,
            f"{stats['max_tilt_deg']:.2f}°",
            self.tr("最大躯干倾角", "Max torso tilt"),
        )
        if "max_demand_fraction" in stats:
            self.number(
                674,
                f"{100 * stats['max_demand_fraction']:.1f} %",
                self.tr("峰值力矩需求 / 限值", "Peak demand / torque limit"),
                GOLD,
            )
        if "holdout" in self.stats:
            row = self.stats["holdout"]
            total = f"{row['valid_swishes']} / {row['shots']}"
            self.text(
                68,
                836,
                self.tr("随机站位有效空心", "Random valid swishes") + "     " + total,
                26,
                CYAN,
            )
        self.text(
            1536,
            836,
            self.tr("ONNX Runtime    /    CPU 推理", "ONNX Runtime    /    CPU"),
            25,
            anchor="rm",
        )

    def frame(self, chapter, progress):
        getattr(self, chapter)(progress)
        return self.image
