"""Watch a right-hand load transfer on the same clean R-Elbow pickup.

The observations for each iterate are measured from reset. The left pane
uses the actual initial iterate (not the original teacher). All three cuts
use the same pre-step pose as the normal-force readouts. The 440 ms
release controller is outside this comparison.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
import record_g1_rise_tail as progress
from audit_g1_hands import Surface
from g1_support_sensors import GROUPS, TIPS, patch_forces, tip_motion
from PIL import Image, ImageDraw
from render_g1_contact_section import outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_rise import COLORS, FPS, NAMES, SIZE
from render_g1_rise_progress import Fingers, read

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.finger_loads import (
    LIFT,
    RISE,
    SUPPORT,
    THRESHOLD_N,
    support_order,
)
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT, G1_SHA256
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

RIGHT = 1
SPOT = next(spot for spot in SPOTS if spot.name == "R-Elbow")
FIRST, STOP = LIFT.stop, RISE.stop
MS = round(DT * 1000)
PHOTO = (896, 330)
CUT = (288, 208)
MARKS = {380: "看无名指", 388: "看食指", 426: "食指与中指", 434: "推球前的间隙"}


def schedule(count):
    """Compare the final pair in physical order, then sweep the iterates."""
    if count < 2:
        raise ValueError("Expected an initial pickup and one or more updates")
    for step in range(FIRST, STOP):
        title = MARKS.get(step * MS, "")
        yield step, count - 1, False, 102 if title else 6, title
    for j in range(count):
        yield (
            434 // MS,
            j,
            True,
            74 if j in (0, count - 1) else 25,
            ("复查 434 毫秒" if not j else f"第 {j} 轮"),
        )


def pickup(initial, tail):
    """Use the standard reset with the actual target, no delay or sensor noise."""
    source = initial / "deploy/court.xml"
    manifest = read(initial / "deploy/manifest.json")
    teacher = read(initial / "train/run.json")
    weights, config = progress.snapshots(tail, source, teacher["lift_sha256"])
    if (
        config["court_sha256"] != manifest["court_sha256"]
        or config["court_sha256"] != file_sha256(source)
        or config["teacher_policy_sha256"] != manifest["policy_sha256"]
        or config["teacher_policy_sha256"]
        != file_sha256(initial / "deploy/policy.onnx")
        or config["pairs_sha256"] != teacher["pairs_sha256"]
        or config["tail"]["frozen_until"] != FIRST
        or len(weights) != len(config["tail"]["history"]) + 2
        or SPOTS[5] != SPOT
    ):
        raise ValueError("Expected the matched G1 pickup, teacher and transfer")
    reset = cases.centered(0)
    trial = replace(reset, targets=np.tile(SPOT.target, (len(reset.delay), 1)))
    samples = []

    def observe(model, lag, u, path, raw):
        if lag.tolist() != [0] or not np.isclose(model.opt.timestep, DT):
            raise ValueError("Expected the undelayed motor clock")
        if float(model.geom("ball").size[0]) != BALL_RADIUS:
            raise ValueError("Expected the nominal R-Elbow ball")
        poses = path[0, FIRST - 1 : STOP - 1, 1 : 1 + model.nq]
        incoming = raw[0, FIRST:STOP]
        all_pads = patch_forces(raw[0, RISE])
        pads = all_pads[FIRST - RISE.start :]
        _, gap = tip_motion(model, incoming)
        regions = all_pads[:, RIGHT, : len(PATCHES)] @ GROUPS
        samples.append((poses, pads[..., TIPS], gap[:, RIGHT] * 1000, regions))

    metrics = progress.measure(
        source, trial, [0], weights, factor=1, observer=observe, exchange=True
    )
    poses, tips, gaps, regions = map(np.stack, zip(*samples[1:], strict=True))
    _, solo = support_order(regions)
    np.testing.assert_array_equal(solo.sum(1) * MS, metrics[1:, 0]["right_single_ms"])
    if (
        poses.shape != (len(weights) - 1, STOP - FIRST, 43)
        or tips.shape != (*poses.shape[:2], 2, len(SUPPORT))
        or gaps.shape != tips[:, :, RIGHT].shape
        or any(not np.isfinite(a).all() for a in (poses, tips, gaps, regions))
        or (regions.sum(-1) <= THRESHOLD_N).any()
        or ((tips[:, :, RIGHT] > THRESHOLD_N) & (gaps > 1e-6)).any()
    ):
        raise ValueError("Incomplete right-hand support or inconsistent tip geometry")
    return SimpleNamespace(
        poses=poses,
        tips=tips,
        gaps=gaps,
        solo=solo[:, FIRST - RISE.start :],
        clock=solo,
        radius=BALL_RADIUS,
        regions=regions[:, FIRST - RISE.start :],
        durations=metrics[1:, 0]["right_single_ms"],
        policy=config["teacher_policy_sha256"],
        court=config["court_sha256"],
    )


def sections(clip, g1):
    """Sample the OEM triangle mesh and the physical patch independently."""
    model = visual_model(
        g1, 80, 60, form="adaptive", middle_capsule=True, ball_radius=clip.radius
    )
    data = mj.MjData(model)
    hand = Surface(model, "right")
    ids = [model.geom(contact_name("right", finger)).id for finger in SUPPORT]
    cuts = {}
    for step, j, *_ in schedule(len(clip.poses)):
        t = step - FIRST
        for i in (0, j):
            if (i, t) in cuts:
                continue
            data.qpos[:] = clip.poses[i, t]
            mj.mj_fwdPosition(model, data)
            profiles = [
                section(model, data, hand, patch, ball_radius=clip.radius)
                for patch in ids
            ]
            np.testing.assert_allclose(
                [p.collider_gap for p in profiles], clip.gaps[i, t], rtol=0, atol=1e-5
            )
            visual = np.array([p.gap for p in profiles])
            loaded = clip.tips[i, t, RIGHT] > THRESHOLD_N
            if not np.isfinite(visual).all() or np.any(loaded & (visual > 1e-5)):
                raise ValueError("Inconsistent visible fingertip contact")
            cuts[i, t] = profiles
    return cuts


def timeline(clip, cuts):
    """Record every unique measured frame, including repeated training poses."""
    groups, cursor = [], 0
    for step, j, training, hold, title in schedule(len(clip.poses)):
        t = step - FIRST
        views = []
        for i in (0, j):
            views.append(
                dict(
                    update=i,
                    solo=bool(clip.solo[i, t]),
                    right_single_ms=float(clip.durations[i]),
                    tips_n=clip.tips[i, t, RIGHT].tolist(),
                    regions_n=clip.regions[i, t].tolist(),
                    collider_mm=clip.gaps[i, t].tolist(),
                    mesh_mm=[p.gap for p in cuts[i, t]],
                )
            )
        groups.append(
            dict(
                frame=cursor,
                hold=hold,
                title=title,
                training=training,
                ms=step * MS,
                readings=views,
            )
        )
        cursor += hold
    return groups


def draw_clock(dr, x, clip, j, t):
    """Show all unloaded-neighbour intervals, including a transfer that moved earlier."""
    row = clip.clock[j]
    for k, alone in enumerate(row):
        a = x + 8 + k * 11
        dr.rectangle((a, 922, a + 8, 943), fill=AMBER if alone else MINT)
        if k + RISE.start == t + FIRST:
            dr.rectangle((a - 2, 916, a + 10, 949), outline=PALE, width=3)
    for k in range(0, len(row), 10):
        text(
            dr,
            (x + 14 + k * 11, 970),
            str((RISE.start + k) * MS),
            20,
            SOFT,
            "mono",
            "mm",
        )
    text(dr, (x + 892, 970), "ms", 20, SOFT, "mono", "rm")


def frame(clip, cuts, camera, step, j, training):
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    t = step - FIRST
    title = (
        "推球前的右食指  ·  逐轮复测" if training else "举球时，右手哪根手指在托球？"
    )
    text(dr, (40, 49), title, 38, PALE)
    text(dr, (1880, 49), f"R-Elbow     {step * MS} ms", 33, PALE, "mono", "rm")
    for x, index, tint, heading in (
        (40, 0, AMBER, "训练初值"),
        (984, j, MINT, f"第 {j} 轮" if j else "训练初值"),
    ):
        text(dr, (x, 114), heading, 29, tint)
        text(
            dr,
            (x + 892, 114),
            f"280–440 毫秒内单指承力  {clip.durations[index]:.0f} 毫秒",
            25,
            SOFT,
            "cn",
            "rm",
        )
        image.paste(camera.show(index, t, distance=0.231), (x, 150))
        for k, profile in enumerate(cuts[index, t]):
            col = x + 304 * k
            force = clip.tips[index, t, RIGHT, k]
            text(dr, (col, 518), NAMES[k], 25, COLORS[k])
            text(
                dr,
                (col + 284, 518),
                f"{force:.3f} N",
                27,
                PALE if force > THRESHOLD_N else SOFT,
                "mono",
                "rm",
            )
            # The scale for each finger stays fixed across all motor ticks and updates.
            low = min(0, float(clip.gaps[..., k].min()))
            high = max(0, float(clip.gaps[..., k].max()))
            scale = min(40, 150 / (high - low + 1))
            image.paste(outline(profile, scale, (low + high) / 2, size=CUT), (col, 551))
            for r, (label, value) in enumerate(
                (("手模", profile.gap), ("碰撞体", profile.collider_gap))
            ):
                y = 795 + 45 * r
                text(dr, (col, y), label, 22, SOFT)
                text(dr, (col + 284, y), f"{value:+.3f} mm", 23, PALE, "mono", "rm")
        draw_clock(dr, x, clip, index, t)
    text(
        dr,
        (40, 885),
        "白线为手模，蓝线为碰撞体，橙线为球面。负间隙表示局部重叠，指尖力请读上方数值。",
        22,
        SOFT,
    )
    dr.line((40, 1000, 1880, 1000), SLATE, 2)
    text(
        dr,
        (40, 1038),
        "时间条按右手五指和掌面受力统计。黄格表示单指承力，绿格表示还有其他部位分担，每格 2 毫秒。",
        23,
        PALE,
    )
    return image


def movie_info(digest, clip, cuts):
    groups = timeline(clip, cuts)
    return dict(
        kind="g1-transfer-window",
        g1_sha256=G1_SHA256,
        spot=SPOT.name,
        teacher_policy_sha256=clip.policy,
        court_sha256=clip.court,
        update_sha256=digest,
        control_dt_s=DT,
        threshold_n=THRESHOLD_N,
        tips=list(SUPPORT),
        updates=len(clip.poses) - 1,
        frames=sum(g["hold"] for g in groups),
        fps=FPS,
        timeline=groups,
        chapters=[
            {k: group[k] for k in ("title", "frame", "hold")}
            for group in groups
            if group["title"]
        ],
    )


def render(initial, tail, output, *, g1=None, preview=False):
    digest = file_sha256(tail / "run.json")
    clip = pickup(initial, tail)
    cuts = sections(clip, g1)
    info = movie_info(digest, clip, cuts)
    output.mkdir(parents=True, exist_ok=False)

    def images():
        with closing(
            View(
                g1,
                *PHOTO,
                form="adaptive",
                inscribed=True,
                middle_capsule=True,
                ball_radius=clip.radius,
            )
        ) as view:
            camera = Fingers(view, clip, side=RIGHT)
            for step, j, training, hold, title in schedule(len(clip.poses)):
                if preview and (not title or (training and j != len(clip.poses) - 1)):
                    continue
                image = frame(clip, cuts, camera, step, j, training)
                if step * MS == 388:
                    image.save(output / "poster.jpg", quality=96)
                if preview:
                    image.save(
                        output / f"ms{step * MS}-{int(training)}.jpg", quality=95
                    )
                else:
                    for _ in range(hold):
                        yield image

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    if file_sha256(tail / "run.json") != digest:
        raise ValueError("The late fit changed during rendering")
    write_json(
        output / "run.json", dict(info, video_sha256=file_sha256(output / "replay.mp4"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "tail", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
