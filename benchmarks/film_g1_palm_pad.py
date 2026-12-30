"""Show native right-hand contact and pad forces at one tenth speed."""

import argparse
import json
from pathlib import Path

import g1_fine_film as film
import mujoco as mj
import numpy as np
from audit_g1_palm_pad import PAD_RADIUS, endpoints
from g1_fine_film import APRICOT, BG, FADED, MINT, WHITE, number, text
from PIL import Image, ImageDraw


def frame(v, shots, j, k, *, padded):
    d = v.data
    d.qpos[:] = shots[j]["pose"][k]
    mj.mj_forward(v.model, d)
    b = d.body("right_wrist_yaw_link")
    mat = b.xmat.reshape(3, 3)
    p = b.xpos
    t = p + mat @ [0.100, 0.016, 0.004]
    ray = mat[:, 2]
    c = v.camera
    c.lookat[:] = t
    c.distance = 0.34
    c.azimuth = np.degrees(np.arctan2(ray[1], ray[0]))
    c.elevation = np.degrees(np.arcsin(ray[2] / np.linalg.norm(ray)))
    v.renderer.update_scene(d, camera=c, scene_option=v.options)
    if padded:
        scene = v.renderer.scene
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).flatten(),
            np.array([0.04, 0.74, 0.67, 1], dtype=np.float32),
        )
        start, end = endpoints("right")
        mj.mjv_connector(
            g,
            mj.mjtGeom.mjGEOM_CAPSULE,
            PAD_RADIUS,
            p + mat @ start,
            p + mat @ end,
        )
        scene.ngeom += 1
    return Image.fromarray(v.renderer.render())


def video(root, shots, g1, tau, tuned):
    labels = (
        ["32 ms 掌垫   /   原动作", "32 ms 掌垫   /   手臂微调"]
        if tuned
        else ["原版固定手型", f"柔性掌垫   /   {tau} ms 仿真"]
    )
    with film.camera(g1, 760, 520) as v:
        for k in range(0, 1280, 4):
            im = Image.new("RGB", (1600, 900), BG)
            d = ImageDraw.Draw(im)
            text(d, 34, 46, "G1   /   右手托球与出手", 32)
            text(
                d,
                1560,
                46,
                f"标准投篮     •     1/10 倍速      {k / 2:05.1f} ms",
                26,
                FADED,
                anchor="rm",
            )
            for j, label in enumerate(labels):
                x = 32 + 776 * j
                im.paste(frame(v, shots, j, k, padded=tuned or j == 1), (x, 88))
                text(d, x + 6, 648, label, 30, MINT if j else WHITE)
                load = shots[j]["load"][k]
                for i, (value, name, color) in enumerate(
                    [
                        (load[1], "食指", APRICOT),
                        (load[0], "中指", APRICOT),
                        (shots[j]["pad"][k], "掌垫", MINT),
                    ]
                ):
                    y = 706 + 48 * i
                    text(d, x + 6, y, name, 24, FADED)
                    number(d, x + 216, y, f"{value:5.2f} N", 24, color, "rm")
                    w = 5 if i == 2 else 40
                    d.rectangle((x + 236, y - 6, x + 740, y + 6), fill="#253c49")
                    if value > 0:
                        d.rectangle(
                            (x + 236, y - 6, x + 236 + min(1, value / w) * 504, y + 6),
                            fill=color,
                        )
            text(
                d,
                34,
                866,
                "同站位独立仿真   /   青色为新增碰撞体   /   指尖量程 40 N，掌垫量程 5 N   /   采样步长 0.5 ms",
                22,
                FADED,
            )
            if k == 400:
                im.save(root / "peak.png")
            yield im


def render(source, output, g1, tau):
    info = json.loads((source / "run.json").read_text())
    if info["boundary"] or info["hand"] != "right" or info["grid"] is not None:
        raise ValueError("Expected the standard right-hand palm experiment")
    shots = []
    tuned = "trim" in info
    if tuned and tau != 32:
        raise ValueError("Arm trim requires the 32 ms pad")
    for name in ("pad32", "tuned") if tuned else ("base", f"pad{tau}"):
        with np.load(source / f"{name}.npz", allow_pickle=False) as data:
            shots.append(dict(data))
    output.mkdir()
    film.encode_frames(
        output, 50, "ffmpeg", video(output, shots, g1, tau, tuned), (1600, 900)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--g1", type=Path)
    cli.add_argument("--tau", type=int, choices=(22, 32), default=32)
    render(**vars(cli.parse_args()))
