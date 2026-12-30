"""Show where a real capsule contact moves during the deployed G1 shot.

The dotted spherical outline is purely geometric. Both primitive distances
are evaluated with the same measured wrist and ball. Only the simulated
capsule supplies a load. The cross section uses the full middle axis and
ball centre. Readouts use the nearest 3D triangle of each distal finger.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_distal_surfaces import compare_caps
from audit_g1_hands import DISTAL, Surface
from PIL import Image, ImageDraw
from render_g1_contact_section import BLUE, outline, section
from render_g1_progress import AMBER, FPS, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.hand_geometry import (
    INSCRIBED_MM,
    contact_name,
    middle_endpoints,
    nearest_cap,
)
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

VIDEO = 1000, 620
OUTPUT = 1920, 1080
PLOT = 804, 352
PRIOR = "#ecaaff"
MS = round(1000 * DT)
HAND = SIDES.index("right")
MID = DISTAL.index("middle")
LABEL = dict(index="食指", middle="中指", ring="无名指", little="小指")
ORDER = ("index", "middle", "ring", "little")
HOLD = 135


def read(root):
    record = load_recording(root / "arena")
    path = root / "distal/distal.npz"
    report = json.loads((root / "distal/run.json").read_bytes())
    if (
        not record.middle_capsule
        or report["kind"] != "g1-distal-surfaces"
        or not report["middle_capsule"]
        or report["data_sha256"] != file_sha256(path)
        or report["points_sha256"] != file_sha256(root / "points/points.csv")
        or report["recording_sha256"] != record.run["recordings"]["policy"]["sha256"]
        or list(SIDES) != report["hands"]
        or list(DISTAL) != report["digits"]
        or report["shots"] != [s.name for s in SPOTS]
        or report["dt_s"] != DT
        or not report["policy_sha256"]
        == record.run["policy_sha256"]
        == file_sha256(root / "deploy/policy.onnx")
        or not report["court_sha256"]
        == record.run["court_sha256"]
        == file_sha256(root / "deploy/court.xml")
    ):
        raise ValueError("Expected a matched middle capsule recording and distal audit")
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k][:, :, HAND] for k in data.files}
    return record, report, arrays


def events(arrays):
    """The same two standard windows plus the largest old coverage error."""
    force = arrays["force_n"][:, :, MID]
    if force.shape[1] < 268:
        raise ValueError("Missing final pressure readings")
    error = arrays["sphere_gap_mm"][:, :, MID] - arrays["mesh_gap_mm"][:, :, MID]
    index, end = np.unravel_index(
        np.argmax(np.where(force > 1e-6, error, -np.inf)), error.shape
    )
    focus = int(np.argmax(force[5, 227:260])) + 227
    if not (235 <= end <= 267 and force[5, 114] > 0 and force[5, focus] > 0):
        raise ValueError("Unexpected lift or release timing")
    yield "托球", 5, 65, 114, 155, 60, -12, 0.41
    yield "双指推球", 5, 198, focus, 260, 37, -5, 0.41
    yield (
        "离手前",
        int(index),
        int(end) - 44,
        int(end),
        min(int(end) + 5, force.shape[1] - 1),
        53,
        -13,
        0.40,
    )


def timeline(draw, force, mesh, tick):
    """Unsmoothed loads and same-pose 3D signed gaps in hand order."""
    left, width = 566, 1300
    denominator = max(35.0, float(force.max()))
    for row, part in enumerate(ORDER):
        k = DISTAL.index(part)
        y = 807 + row * 60
        value = force[tick, k]
        col = (MINT if part == "middle" else BLUE) if value > 1e-6 else SOFT
        text(draw, (45, y), LABEL[part], 26, col)
        text(draw, (283, y), f"{value:5.2f} N", 24, col, "mono", "rm")
        text(draw, (502, y), f"{mesh[tick, k]:+.3f} mm", 24, PALE, "mono", "rm")
        values = force[:, k]

        def point(t, v, y=y):
            return round(left + width * t / (len(force) - 1)), round(
                y + 17 - v * 39 / denominator
            )

        draw.line((point(0, 0), point(len(force) - 1, 0)), SLATE, 2)
        for t in range(0, len(force), 50):
            x = point(t, 0)[0]
            draw.line((x, y - 24, x, y + 19), SLATE, 1)
            if row == 3:
                text(draw, (x, y + 38), str(t * MS), 18, SOFT, "mono", "mm")
        draw.line(
            [point(t, v) for t, v in enumerate(values)],
            fill=BLUE if part != "middle" else MINT,
            width=3,
        )
        x, y0 = point(tick, value)
        draw.line((x, y - 25, x, y + 19), PALE, 2)
        draw.ellipse((x - 5, y0 - 5, x + 5, y0 + 5), fill=PALE)


class Film:
    def __init__(self, view, record, arrays):
        self.view = view
        self.record = record
        self.arrays = arrays
        self.rubber = Surface(view.model, "right")
        self.patches = {d: view.model.geom(contact_name("right", d)).id for d in ORDER}

    def frame(self, phase, k):
        title, i, _, focus, _, az, el, distance = phase
        model, data = self.view.model, self.view.data
        data.qpos[:] = self.record.states[i, k, : model.nq]
        mj.mj_fwdPosition(model, data)
        force = self.arrays["force_n"][i]
        mesh = self.arrays["mesh_gap_mm"][i]
        patch = self.patches["middle"]
        sample = section(model, data, self.rubber, patch)
        body = self.rubber.body
        ball = data.qpos[36:39].copy()
        wrist = (ball - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        np.testing.assert_allclose(self.arrays["ball_wrist_m"][i, k], wrist, atol=1e-12)
        sphere, cap, alpha = compare_caps(
            wrist, "right", "middle", distal_capsules=self.record.distal_capsules
        )
        old_center = (
            data.xpos[body]
            + data.xmat[body].reshape(3, 3) @ middle_endpoints("right")[0]
        )
        circle = sample.sphere_cut(old_center, INSCRIBED_MM["middle"])
        np.testing.assert_allclose(
            [sphere, cap, cap, alpha],
            [
                self.arrays["sphere_gap_mm"][i, k, MID],
                sample.collider_gap,
                self.arrays["capsule_gap_mm"][i, k, MID],
                self.arrays["axis_fraction"][i, k, MID],
            ],
            atol=1e-8,
            rtol=0,
        )
        target = sample.point.copy()
        target[2] -= 0.026
        cam = (SPOTS[i].angle + az, el, distance, target)
        centers = {
            d: nearest_cap(model, data, g, ball).copy() for d, g in self.patches.items()
        }
        frame = Image.fromarray(self.view.frame(self.record, k, [i], camera=cam))
        if k == focus:
            pen = ImageDraw.Draw(frame)
            for d, p in centers.items():
                x, y = self.view.project(p)
                color = (
                    MINT
                    if d == "middle"
                    else BLUE
                    if force[k, DISTAL.index(d)] > 1e-6
                    else SOFT
                )
                for radius, shade, weight in ((14, INK, 8), (14, color, 4)):
                    pen.ellipse(
                        (x - radius, y - radius, x + radius, y + radius),
                        outline=shade,
                        width=weight,
                    )
        image = Image.new("RGB", OUTPUT, INK)
        draw = ImageDraw.Draw(image)
        image.paste(frame, (40, 92))
        text(draw, (40, 45), "右手接触", 38)
        text(draw, (244, 47), title, 31, MINT)
        text(draw, (505, 47), SPOTS[i].name.upper(), 25, SOFT, "mono")
        text(draw, (850, 47), "定格" if k == focus else "0.1×", 24, SOFT, "cn", "rm")
        text(draw, (1040, 47), f"{MS * k:03d} ms", 32, PALE, "mono", "rm")
        text(draw, (1076, 45), "中指纵剖面", 33)
        for x, name, color in [
            (1320, "球面", AMBER),
            (1422, "手模", PALE),
            (1529, "短胶囊", BLUE),
            (1670, "原球形轮廓", PRIOR),
        ]:
            text(draw, (x, 48), name, 24, color)
        scale = min(245.0, 252.0 / (0.45 + abs(cap)))
        image.paste(
            outline(
                sample, scale, 0.5 * cap, size=PLOT, sphere_color=PRIOR, sphere=circle
            ),
            (1076, 92),
        )
        text(draw, (1076, 483), "同一姿态下的三维间隙", 27)
        text(draw, (1876, 483), "覆盖误差", 23, SOFT, "cn", "rm")
        for row, (name, gap, col) in enumerate(
            (
                ("原始橡胶网格", mesh[k, MID], PALE),
                ("球形碰撞体", sphere, PRIOR),
                ("短胶囊碰撞体", cap, BLUE),
            )
        ):
            y = 534 + row * 48
            text(draw, (1078, y), name, 24, col)
            text(draw, (1590, y), f"{gap:+.3f} mm", 25, col, "mono", "rm")
            if row:
                text(
                    draw,
                    (1876, y),
                    f"{gap - mesh[k, MID]:+.3f} mm",
                    24,
                    col,
                    "mono",
                    "rm",
                )
        text(draw, (1078, 692), "负间隙表示软接触重叠。紫色虚线仅作对照。", 23, SOFT)
        draw.line((40, 733, 1880, 733), SLATE, 2)
        text(draw, (45, 758), "指尖", 22, SOFT)
        text(draw, (283, 758), "实测法向力", 22, SOFT, "cn", "rm")
        text(draw, (502, 758), "手模与球间隙", 22, SOFT, "cn", "rm")
        text(draw, (565, 758), "每 2 毫秒记录一次法向力", 22, SOFT)
        text(draw, (1870, 758), "时间  /  ms", 22, SOFT, "cn", "rm")
        timeline(draw, force, mesh, k)
        return image, dict(
            tick=k,
            index=i,
            force_n=force[k].tolist(),
            mesh_gap_mm=mesh[k].tolist(),
            sphere_gap_mm=float(sphere),
            capsule_gap_mm=float(cap),
            axis_fraction=float(alpha),
        )


def render(root, output, *, g1=None, preview=False):
    record, report, arrays = read(root)
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    with closing(
        View(
            g1,
            *VIDEO,
            form="adaptive",
            broadcast=True,
            middle_capsule=True,
            distal_capsules=record.distal_capsules,
        )
    ) as view:
        film = Film(view, record, arrays)

        def frames():
            cursor = 0
            for stage, phase in enumerate(events(arrays)):
                title, i, first, focus, last = phase[:5]
                entry = dict(
                    title=title, index=i, first=first, last=last, start_frame=cursor
                )
                for k in range(first, last + 1):
                    count = HOLD if k == focus else 1
                    if not preview or k == focus:
                        image, metric = film.frame(phase, k)
                        if k == focus:
                            entry.update(focus=metric, focus_frame=cursor)
                            image.save(output / f"roll-{stage}.jpg", quality=97)
                            if stage == 2:
                                image.save(output / "poster.jpg", quality=97)
                        if not preview:
                            for _ in range(count):
                                yield image
                    cursor += count
                entry["end_frame"] = cursor
                chapters.append(entry)
                print(title, i, entry["focus_frame"], flush=True)

        if preview:
            list(frames())
            return
        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), OUTPUT)
    write_json(
        output / "run.json",
        dict(
            kind="g1-finger-roll",
            dt=DT,
            fps=FPS,
            frames=chapters[-1]["end_frame"],
            hold=HOLD,
            policy_sha256=report["policy_sha256"],
            court_sha256=report["court_sha256"],
            data_sha256=report["data_sha256"],
            distal_sha256=file_sha256(root / "distal/run.json"),
            video_sha256=file_sha256(output / "replay.mp4"),
            chapters=chapters,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
