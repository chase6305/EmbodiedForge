"""Paired close-ups with fixed camera geometry and synchronized force readouts."""

from dataclasses import dataclass

import g1_wrist_mesh as wrist
import mujoco as mj
import numpy as np
from audit_g1_grasp_clearance import Region
from g1_pair_section import section
from PIL import Image, ImageDraw
from render_g1_progress import MINT, RED

from embodiedforge.basketball.finger_loads import THRESHOLD_N


@dataclass(frozen=True)
class Detail:
    name: str
    caption: str
    values: np.ndarray
    unit: str
    minimum: float
    start: int
    stop: int
    explanation: str
    note: str

    @property
    def focus(self):
        samples = self.values[0, self.start : self.stop]
        low = np.flatnonzero(samples == samples.min())
        return int(self.start + low[len(low) // 2])


def detail(shot):
    """All times in these panels are measured from reset, including the queue."""
    r = shot.readings
    match shot.title:
        case "middle":
            return Detail(
                "举球时的右手中指",
                "中指法向力",
                r["tips"][:, :, 1, 1],
                "N",
                THRESHOLD_N,
                174,
                199,
                "圆圈标出右手中指。红线为承力判据 0.10 N。",
                "指关节固定，策略调整双臂和手腕。",
            )
        case "wrist":
            return Detail(
                "起手时的右腕外壳",
                "右腕可见表面到球面的间隙",
                r["wrist"][:, :, 1],
                "mm",
                0.0,
                83,
                116,
                "圆圈标出腕壳外形最接近篮球的位置。",
                "负值表示外壳网格与球面重叠。",
            )
        case "stance":
            return Detail(
                "出手后的右脚支撑",
                "右脚地面法向力",
                r["feet"][:, :, 1],
                "N",
                0.0,
                287,
                320,
                "力为零表示右脚没有承重，画面里未必能看到离地。",
                "左脚的读数列在画面上方。",
            )
        case "basket":
            return Detail(
                "篮球过筐",
                "球面到篮圈的间隙",
                r["ring"],
                "mm",
                0.0,
                615,
                649,
                "间隙按篮球和篮圈的碰撞几何计算。",
                "篮网随篮球运动，两次仿真各自独立。",
            )
        case _:
            raise ValueError("Unknown close-up")


def eye(gaze, distance, point):
    gaze = gaze / np.linalg.norm(gaze)
    yaw, elevation = np.rad2deg([np.arctan2(gaze[1], gaze[0]), np.arcsin(gaze[2])])
    return yaw, elevation, distance, point


def wrist_camera(view, shot, t):
    states = shot.states[:, t]
    centers = wrist.from_poses(view.model, states)
    shell = wrist.Wrist(view.model, "right")
    gaps, near = shell.nearest(centers[:, 1:2], shot.radius, full=True)
    np.testing.assert_allclose(
        gaps[:, 0], shot.readings["wrist"][:, t, 1], rtol=0.0, atol=1.0e-7
    )
    index = view.model.body("right_wrist_yaw_link").id
    targets = []
    for state, local in zip(states, near[:, 0], strict=True):
        view.data.qpos[:] = state[: view.model.nq]
        mj.mj_kinematics(view.model, view.data)
        rot = view.data.xmat[index].reshape(3, 3)
        targets.append(view.data.xpos[index] + rot @ local)
    normal = states[0, 36:39] - targets[0]
    normal /= np.linalg.norm(normal)
    tangent = np.cross([0.0, 0.0, 1.0], normal)
    tangent /= np.linalg.norm(tangent)
    phi = np.pi + 0.35
    gaze = (
        np.cos(phi) * tangent + np.sin(phi) * np.cross(normal, tangent) + 0.04 * normal
    )
    return eye(gaze, 0.235, targets[0]), targets


def middle_camera(view, shot, t):
    region = Region(view.model, "right", "middle")
    cuts = []
    for state in shot.states[:, t]:
        view.data.qpos[:] = state[: view.model.nq]
        mj.mj_fwdPosition(view.model, view.data)
        cuts.append(section(view.model, view.data, region))
    ref = cuts[0]
    a = 6.67 * np.pi / 8.0
    gaze = ref.axis * np.cos(a) + np.cross(ref.normal, ref.axis) * np.sin(a)
    target = ref.point + 0.004 * ref.normal - 0.004 * ref.axis
    return eye(gaze, 0.159, target), [cut.point for cut in cuts]


def cameras(view, shot, t, close):
    if not close:
        return (80, -8, 6.59, [*(shot.origin * 0.49), 1.80]), None
    if shot.title == "middle":
        return middle_camera(view, shot, t)
    if shot.title == "wrist":
        return wrist_camera(view, shot, t)
    if shot.title == "stance":
        return (124, -8, 0.69, [*(shot.origin + [0.03, -0.085]), 0.06]), None
    return (105, -37, 1.32, [0.0, 0.0, 3.06]), None


def perspective(view, motion, t, j, pose, points, warn):
    photo = Image.fromarray(view.frame(motion, t, [j], camera=pose))
    if points is not None:
        x, y = view.project(points[j])
        draw = ImageDraw.Draw(photo)
        for i in range(4):
            draw.arc(
                (x - 28, y - 28, x + 28, y + 28),
                i * 90 + 10,
                i * 90 + 80,
                fill=RED if warn else MINT,
                width=4,
            )
    return photo
