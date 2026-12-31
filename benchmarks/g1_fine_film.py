"""Small, shared drawing and encoding tools for the fine-clock G1 films."""

import shutil
from contextlib import closing

import numpy as np
from PIL import Image, ImageDraw

from embodiedforge.basketball.film import _font
from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = 1920, 1080
BG = "#08141d"
CARD = "#102430"
RULE = "#314350"
WHITE = "#f4f6f0"
FADED = "#aac0ca"
MINT = "#70edc5"
APRICOT = "#ffb56d"
RED = "#ff8b84"
BLUE = "#85bdff"


def text(draw, x, y, value, size=26, color=WHITE, face="cn", anchor="lm"):
    draw.text((x, y), str(value), font=_font(size, face), fill=color, anchor=anchor)


def number(draw, x, y, value, size=26, color=WHITE, align="lm"):
    text(draw, x, y, value, size, color, "mono", align)


def dot(draw, point, color, r=7):
    x, y = point
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=BG, width=2)


def top(label, title, subhead, stamp=""):
    image = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(image)
    d.rectangle((52, 36, 59, 105), fill=MINT)
    text(d, 80, 47, label, 22, MINT, "bold")
    text(d, 80, 92, title, 38)
    text(d, 1868, 50, "G1    /    投篮仿真     " + stamp, 23, FADED, anchor="rm")
    text(d, 1868, 95, subhead, 26, WHITE, anchor="rm")
    return image, d


def bottom(draw, note, detail):
    draw.line((52, 983, 1868, 983), fill=RULE, width=2)
    text(draw, 52, 1024, note, 26)
    text(draw, 1868, 1026, detail, 22, FADED, anchor="rm")


def trace_panel(
    draw,
    rect,
    times,
    curves,
    current,
    *,
    lo=None,
    hi=None,
    digits=2,
    ref=None,
    dots=False,
    unit="ms",
    force_detail=False,
):
    """Axes, thresholds and current sample for short physical traces."""
    if force_detail and (lo != 0.0 or ref != 0.1):
        raise ValueError("The expanded force scale needs zero and a 0.1 N threshold")
    x0, y0, x1, y1 = rect
    values = np.stack([a for a, _ in curves])
    vmin, vmax = values.min(), values.max()
    if ref is not None:
        vmin, vmax = min(vmin, ref), max(vmax, ref)
    span = max(vmax - vmin, 1e-6)
    if lo is None:
        lo = vmin - 0.13 * span
    if hi is None:
        hi = vmax + 0.13 * span
    if (
        not lo <= vmin <= vmax <= hi
        or lo >= hi
        or len(times) < 2
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Hidden data or invalid graph axis")
    xs = x0 + (np.asarray(times) - times[0]) * (x1 - x0) / (times[-1] - times[0])

    def y(v):
        if force_detail:
            # Keep zero and the true peak visible while resolving weak loads.
            return y1 - np.log1p(v / 0.02) * (y1 - y0) / np.log1p(hi / 0.02)
        return y1 - (v - lo) * (y1 - y0) / (hi - lo)

    ticks = [hi, lo]
    if force_detail:
        for v in (1.0, 10.0):
            if v < hi and min(abs(y(v) - y(z)) for z in (*ticks, ref)) > 22:
                ticks.append(v)
    for v in ticks:
        draw.line((x0, y(v), x1, y(v)), fill=RULE, width=2)
        number(draw, x0 - 12, y(v), f"{v:.{digits}f}", 19, FADED, "rm")
    if ref is not None:
        for x in range(x0, x1 - 12, 18):
            draw.line((x, y(ref), x + 10, y(ref)), fill=RED, width=2)
        if y0 + 20 < y(ref) < y1 - 20:
            number(draw, x0 - 12, y(ref), f"{ref:.{digits}f}", 18, RED, "rm")
    for j, anchor in ((0, "lm"), (-1, "rm")):
        number(draw, xs[j], y1 + 26, f"{times[j]:g} {unit}".strip(), 18, FADED, anchor)
    draw.line((xs[current], y0, xs[current], y1), fill=WHITE, width=2)
    for vs, tint in curves:
        xy = list(zip(xs, y(vs), strict=True))
        draw.line(xy, fill=tint, width=4, joint="curve")
        if dots:
            for p in xy:
                dot(draw, p, tint, 5)
        dot(draw, xy[current], tint, 9)


def camera(g1, width, height, *, radius=BALL_RADIUS):
    view = View(
        g1,
        width,
        height,
        form="adaptive",
        inscribed=True,
        middle_capsule=True,
        distal_capsules=HandFit.RUBBER,
        broadcast=True,
        ball_radius=radius,
    )
    view.model.vis.headlight.ambient[:] = [0.44, 0.46, 0.51]
    view.model.vis.headlight.diffuse[:] = [0.54, 0.53, 0.49]
    return closing(view)


def encode(output, stream, ffmpeg, meta):
    encoder = shutil.which(ffmpeg)
    if encoder is None:
        raise FileNotFoundError(ffmpeg)
    with closing(stream):
        encode_frames(output, FPS, encoder, stream, SIZE)
    write_json(
        output / "film.json",
        dict(
            **meta,
            simulation_only=True,
            fps=FPS,
            size=SIZE,
            sha256=file_sha256(output / "replay.mp4"),
        ),
    )


def wrist_inset(draw, column, section):
    """Show 6 mm of the wrist section without exaggerating the vertical scale."""
    xs, ball, shell = section
    gap = shell[len(xs) // 2]
    x = column + 706
    y = 537
    scale = 50
    mid = y - gap * scale / 2
    draw.rounded_rectangle((x - 174, y - 139, x + 174, y + 94), 10, fill=BG)
    text(draw, x - 152, y - 110, "球面", 22, APRICOT)
    text(draw, x - 73, y - 110, "腕壳", 22, BLUE)
    draw.line((x + 26, y - 110, x + 26 + scale, y - 110), fill=WHITE, width=3)
    number(draw, x + 152, y - 110, "1 mm", 20, WHITE, "rm")
    draw.line((x, y - 78, x, y + 78), fill=RULE, width=2)
    for row, color in ((ball, APRICOT), (shell, BLUE)):
        px, py = x + scale * xs, mid + scale * row
        valid = np.isfinite(py) & (np.abs(py - y) < 77)
        edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
        for a, b in edges.reshape(-1, 2):
            if b - a >= 2:
                draw.line(list(zip(px[a:b], py[a:b], strict=True)), fill=color, width=3)
        if valid[len(xs) // 2]:
            dot(draw, (x, py[len(xs) // 2]), color, 4)
