"""Play the measured 16-spot G1 court and net trajectories.

The group view is a temporal composite. Only single-shot views draw
a deforming net, using that shot's complete flex state at the frame.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import audit_g1_fine_arena as arena
import g1_fine_film as film
import numpy as np
from PIL import Image, ImageDraw

from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.scene import RIM_HEIGHT
from embodiedforge.runtime.hashing import file_sha256


def schedule(all_spots):
    count = STEPS // arena.STEP
    if arena.FPS != film.FPS * 2 or STEPS % arena.STEP or count % 2:
        raise ValueError("Expected a 100 Hz source and a complete 50 fps replay")
    if all_spots:
        items = [("court", i, 0, count, 2) for i in range(len(SPOTS))]
    else:
        items = [
            ("court", 11, 0, count, 2),
            ("court", 4, 0, count, 2),
            ("group", None, 0, count, 1),
            ("lift", 11, 0, 66, 1),
            ("follow", 11, 66, 128, 1),
            ("rim", 11, 128, count, 1),
            ("court", 15, 0, count, 2),
            ("court", 8, 0, count, 2),
        ]
    offset = 0
    chapters = []
    for name, i, a, b, step in items:
        n = len(range(a, b, step))
        title = (
            {"lift": "抬球", "group": "十六个站位", "follow": "飞行", "rim": "入筐"}[
                name
            ]
            if name != "court"
            else SPOTS[i].name
        )
        chapters.append(
            dict(
                name=name,
                title=title,
                spot=i,
                first=offset,
                focus=offset + min(n - 1, round(n * 0.48)),
                stop=offset + n,
                samples=(a, b, step),
            )
        )
        offset += n
    return chapters, offset


def direction(ch, t, data):
    i = ch["spot"]
    mode = ch["name"]
    if mode == "group":
        phase = t / (STEPS // arena.STEP - 1)
        return (15 - 30 * phase, -26, 10.25, [-1.56, 0, 1.72])
    s = SPOTS[i]
    if mode == "lift":
        phase = np.clip((t - 35) / 23, 0.0, 1.0)
        up = phase * phase * (3 - 2 * phase)
        return (s.angle + 218, -7, 2.52, [*(s.origin * 0.936), 1.085 + 0.46 * up])
    if mode == "follow":
        p = data.states[i, t, 36:39]
        return (s.angle + 65, -7, 3.62, [*p[:2], 0.84 * p[2] + 0.29])
    if mode == "rim":
        return (32, -16, 2.86, [0.0, 0.0, RIM_HEIGHT - 0.12])
    return (s.angle + 82, -8.5, 7.19, [*(s.origin * 0.49), 1.81])


def overlay(pic, rec, ch, t):
    img = Image.fromarray(pic)
    d = ImageDraw.Draw(img, "RGBA")
    i = ch["spot"]
    mode = ch["name"]
    speed = "实速" if ch["samples"][2] == 2 else "半速"
    if mode == "group":
        label = "16 条独立轨迹叠加"
        trail = "只叠加运动，篮网保持初始形状"
        width = 527
    else:
        s = SPOTS[i]
        label = f"{s.name}     {s.distance:.2f} m"
        trail = f"第 {i + 1:02d} 球    /    16 个站位"
        width = 498
    d.rounded_rectangle((40, 34, 40 + width, 150), radius=17, fill=(5, 18, 26, 219))
    film.text(d, 68, 72, label, 30, film.WHITE, "cn" if i is None else "bold")
    film.text(d, 68, 117, trail, 22, film.FADED)
    film.text(d, 14 + width, 117, speed, 22, film.MINT, anchor="rm")
    film.text(d, 14 + width, 72, f"{t / arena.FPS:4.2f} s", 21, film.MINT, "mono", "rm")
    d.rounded_rectangle((40, 985, 487, 1047), radius=13, fill=(5, 18, 26, 205))
    film.text(d, 67, 1015, "G1  投篮仿真    /    ONNX  500 Hz    /    0.5 ms", 21)
    if i is not None and t >= 161:
        a = rec["shots"][i]["shot"]
        result = "空心命中" if a["swish"] else ("命中" if a["made"] else "未中")
        d.rounded_rectangle((1646, 978, 1882, 1048), radius=12, fill=(5, 18, 26, 218))
        film.text(
            d, 1764, 1011, result, 32, film.MINT if a["made"] else film.RED, anchor="mm"
        )
    return img


def render(
    recording, output, *, g1=None, preview=False, all_spots=False, ffmpeg="ffmpeg"
):
    rec, states, net = arena.load_movie(recording)
    data = SimpleNamespace(states=states, net=net, run={"court": "arena"})
    chapters, count = schedule(all_spots)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        with film.camera(g1, *film.SIZE) as view:
            for i, ch in enumerate(chapters):
                name, index = ch["name"], ch["spot"]
                indices = [index] if index is not None else list(range(len(SPOTS)))
                samples = range(*ch["samples"])
                print(name, index, ch["first"], ch["stop"], flush=True)
                for j, t in enumerate(samples):
                    if (
                        preview
                        and j not in (0, len(samples) // 2, len(samples) - 1)
                        and t not in (50, 146, 158)
                    ):
                        continue
                    rgb = view.frame(data, t, indices, camera=direction(ch, t, data))
                    image = overlay(rgb, rec, ch, t)
                    if preview:
                        image.save(output / f"{i:02}-{name}-{t:03}.jpg", quality=93)
                        continue
                    if (name == "group" and t == 81) or (i == 0 and t == 74):
                        image.save(output / (name + ".jpg"), quality=95)
                    yield image

    if preview:
        list(frames())
        return
    info = dict(
        kind="g1-fine-court-film",
        recording=file_sha256(recording / "run.json"),
        chapters=chapters,
        count=count,
    )
    film.encode(output, frames(), ffmpeg, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--all-spots", action="store_true")
    p.add_argument("--g1", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    render(**vars(p.parse_args()))
