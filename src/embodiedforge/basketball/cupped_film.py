"""Close-up replay of the recorded cupped shot, using measured finger loads."""

from .film import CYAN, GOLD, MUTED, WHITE, Film, _offset
from .hand_geometry import REGIONS
from .motion import SPOTS, STEPS
from .scene import DT

CHAPTERS = (
    ("grip", 5),
    ("roll", 5),
    ("follow", 4),
    ("flight", 4),
    ("rim", 4),
    ("deep", 4),
)


class CuppedFilm(Film):
    chapters = CHAPTERS

    def __init__(self, *args):
        super().__init__(*args)
        if self.data.hand_region_loads_n is None:
            raise ValueError("The cupped film needs per-finger contact forces")
        self.loads = self.data.hand_region_loads_n[self.index]
        self.left = round(self.row["hands"]["left"]["last_load_s"] / DT)
        self.right = round(self.row["hands"]["right"]["last_load_s"] / DT)

    def _close(self, k, az, el, dist, tilt):
        # Track the measured ball until release, then stay on the wrists.
        centre = self.path[min(k, self.right)].copy()
        if k > self.right:
            centre += 0.68 * (self.path[k] - centre)
        centre[2] += tilt
        camera = _offset((self.spot.angle + az, el, dist, centre), dist * 0.102)
        self.canvas(self.view.frame(self.data, k, [self.index], camera=camera))
        self.footer(k)

    def _forces(self, k):
        left, right = self.loads[k]
        self.text(68, 182, self.tr("手部法向力", "Normal load"), 34)
        self.text(363, 184, "N", 23, MUTED, font="mono", anchor="rm")
        for x, total, color, label in (
            (201, left.sum(), GOLD, self.tr("左手", "Left")),
            (362, right.sum(), CYAN, self.tr("右手", "Right")),
        ):
            self.text(x, 256, label, 23, color, anchor="rm")
            self.text(x, 302, f"{total:.1f}", 43, color, anchor="rm", font="mono")
        self.line(69, 350, 362, 350, "#436074")
        for i, (key, label, name) in enumerate(
            (
                ("thumb", "拇指", "Thumb"),
                ("index", "食指", "Index"),
                ("middle", "中指", "Middle"),
                ("ring", "无名指", "Ring"),
                ("little", "小指", "Little"),
                ("palm", "掌面", "Palm"),
            )
        ):
            y = 392 + i * 53
            self.text(219, y, self.tr(label, name), 20, MUTED, anchor="mm")
            for x, load, color in ((148, left, GOLD), (288, right, CYAN)):
                val = load[REGIONS.index(key)]
                self.text(
                    x,
                    y,
                    f"{val:.2f}",
                    20,
                    color if val >= 0.1 else MUTED,
                    anchor="rm" if x == 148 else "lm",
                    font="mono",
                )
        self.line(69, 696, 362, 696, "#436074")
        self.text(
            68,
            733,
            self.tr("刚性手模   /   500 Hz", "Rigid hands   /   500 Hz"),
            23,
            WHITE,
        )

    def grip(self, f):
        # Two complementary views. The first moves around the guide hand.
        k = round(150 * f)
        self._close(k, 234 + 33 * f, -11 - 2 * f, 0.84 + 0.09 * f, -0.041)
        self.section(1, self.tr("双手托球", "Two-hand support"))
        self._forces(k)

    def roll(self, f):
        k = round(150 + (self.right + 13 - 150) * f)
        self._close(k, 92 - 26 * f, -4 + 3 * f, 0.98 + 0.18 * f, -0.057 - 0.043 * f)
        if k < self.left:
            title = self.tr("抬球", "Lift")
        elif k < self.right:
            title = self.tr("左手离球", "Guide hand off")
        else:
            title = self.tr("右手离球", "Release")
        self.section(2, title)
        self._forces(k)

    def follow(self, f):
        k = round(self.right - 65 + 190 * f)
        centre = self.spot.origin * 0.94
        camera = _offset(
            (
                self.spot.angle + 211 - 30 * f,
                -6,
                2.02,
                [*centre, 1.05 + 0.26 * min(1, f * 2.0)],
            ),
            0.228,
        )
        self.canvas(self.view.frame(self.data, k, [self.index], camera=camera))
        self.section(3, self.tr("出手与随挥", "Follow-through"))
        self.number(
            244,
            f"{round(self.left * DT * 1000)} ms",
            self.tr("左手离球", "Guide hand off"),
            GOLD,
        )
        self.number(
            407,
            f"{round(self.right * DT * 1000)} ms",
            self.tr("右手离球", "Right hand off"),
            CYAN,
        )
        self.number(
            570,
            f"{round((self.right - self.left) * DT * 1000)} ms",
            self.tr("左手提前量", "Guide hand lead"),
        )
        self.footer(k)

    def deep(self, f):
        spot = SPOTS[self.long]
        k = round(STEPS * f)
        camera = (spot.angle + 88, -7, 7.30, [*(spot.origin * 0.48), 1.70])
        self.canvas(
            self.view.frame(self.data, k, [self.long], camera=camera), side=False
        )
        self.section(6, self.tr("远点全景", "Long shot"))
        stats = self.data.run["summaries"]["policy"]
        self.text(68, 836, f"{spot.name}    /    {spot.distance:.2f} m", 26)
        label = self.tr("固定站位空心命中", "Clean shots at fixed spots")
        self.text(
            1536,
            836,
            f"{label}    {stats['swishes']} / {stats['shots']}",
            26,
            CYAN,
            anchor="rm",
        )
