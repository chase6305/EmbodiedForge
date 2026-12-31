"""Compare paired ONNX replays at the deepest measured hand contacts.

Choose extrema independently in both verified evaluations, then replay both
policies at each identical physical draw. The cut goes through the ball and
the entire middle finger capsule axis, including on the sphere baseline.
The numerical mesh gap uses all distal triangles, not just the displayed cut.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_contact_phases import phases, replay_trial
from audit_g1_distal_surfaces import compare_caps, nearest_rubber
from audit_g1_hands import DISTAL, LoadedMesh, Surface
from render_g1_fingertip_fit import plane_segments

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import (
    INSCRIBED_MM,
    PATCHES,
    TIPS,
    middle_endpoints,
)
from embodiedforge.basketball.scene import (
    CRADLE_COURT_SHA256,
    DT,
    MIDDLE_CAPSULE_SHA256,
    SIDES,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def read(path):
    return json.loads(path.read_bytes())


def cut(triangles, ball, side, part, extended):
    """Return a true-scale wrist-local cross-section in mm.

    The origin is the old tip centre in both views. Positive y points at
    the ball. Projecting the full axis determines the orientation of x.
    """
    if part == "middle":
        first, end = middle_endpoints(side)
        axis = end - first
    else:
        mirror = [1, -1 if side == "left" else 1, 1]
        first = np.array(TIPS[part][:3]) * mirror / 1000
        axis = np.array([1.0, 0.0, 0.0])
    delta = ball - first
    up = delta / np.linalg.norm(delta)
    right = axis - up * (axis @ up)
    if np.linalg.norm(right) < 1e-10:
        raise ValueError("The ball and section axis are collinear")
    right /= np.linalg.norm(right)
    basis = np.stack((right, up, np.cross(right, up)), axis=1)
    lines = plane_segments(triangles, first, basis)
    if not len(lines):
        raise ValueError("The section missed the measured fingertip")
    spine = np.zeros(2)
    if extended and part == "middle":
        spine = 1000 * (axis @ basis[:, :2])
    return lines, spine, 1000 * np.linalg.norm(delta)


def select(studies):
    """Include both regressions and improvements, preserving draw identity."""
    if len(studies) != 2:
        raise ValueError("Expected two verified deployments")
    cases = {}
    for label in ("settle", "lift", "guide", "throw"):
        for j, study in enumerate(studies):
            if label == "guide":
                index = int(np.argmax(study.little))
            else:
                index = study.parts[label]["minimum"]["index"]
            if not 0 <= index < len(study.little):
                raise ValueError("Unknown hand phase trial")
            cases.setdefault((label, index), []).append(j)
    return cases


def verify_draw(rows):
    if len(rows) != 2 or rows[0]["trial"] != rows[1]["trial"]:
        raise ValueError("Different resets, targets, drives, ball or encoder noise")
    return rows[0]["trial"]


class Replay:
    def __init__(self, root, group, g1):
        self.root = root
        folder = root / group
        self.log = folder / "pairs.jsonl"
        source = read(folder / "summary.json")
        self.actor = Deployment(root / "deploy")
        self.version = source.get("metrics_version", 1)
        current = source["current"]
        path = root / ("phases.json" if group == "holdout" else "extreme-phases.json")
        result = read(path)
        if (
            source["court"] != "arena"
            or result["kind"] != "g1-loaded-hand-phases"
            or result["dt"] != DT
            or not result["add_motor_delay"]
            or file_sha256(self.log) != source["pairs_sha256"]
            or any(source[k] != result[k] for k in ("pairs_sha256", "seed", "trials"))
            or any(
                not current[k] == self.actor.manifest[k] == result[k]
                for k in ("court_sha256", "policy_sha256")
            )
        ):
            raise ValueError("Require phase and trial records for this ONNX deployment")
        court = current["court_sha256"]
        if court not in (CRADLE_COURT_SHA256, MIDDLE_CAPSULE_SHA256):
            raise ValueError("The grip comparison requires the fitted G1 rubber hands")
        self.extended = court == MIDDLE_CAPSULE_SHA256
        self.mesh = LoadedMesh(g1, middle_capsule=self.extended)
        self.parts = result["phases"]
        self.little = []
        with self.log.open(encoding="utf-8") as stream:
            for line in stream:
                self.little.append(
                    json.loads(line)["digits"]["current"]["left_peak_little_n"]
                )
        if (
            len(self.little) != source["trials"]
            or max(self.little) != current["digits"]["left_peak_little_n"]["max"]
        ):
            raise ValueError("Guide-hand sample count or peak differs")
        self.snapshot = dict(
            name=root.name,
            capsule=self.extended,
            policy_sha256=current["policy_sha256"],
            court_sha256=court,
            pairs_sha256=source["pairs_sha256"],
            trials=source["trials"],
            seed=source["seed"],
            phases_sha256=file_sha256(path),
        )
        self.rows = {}
        self.surfaces = {}

    def keep(self, wanted):
        with self.log.open(encoding="utf-8") as stream:
            self.rows = {
                i: json.loads(line) for i, line in enumerate(stream) if i in wanted
            }
        if len(self.rows) != len(wanted):
            raise ValueError("Missing the matching trial in the other evaluation")

    def replay(self, index):
        row = self.rows[index]
        shot, radius = replay_trial(self.actor, index, row, self.version)
        audit, gaps = self.mesh.trace(shot, ball_radius=radius)
        if audit != row["hand_mesh"]["current"]:
            raise ValueError("Replayed hand surface differs from the recorded motion")
        record = phases(gaps, row["trial"]["delay"], index)
        return shot, radius, record

    def fingertip(self, side, part):
        if (side, part) in self.surfaces:
            return self.surfaces[side, part]
        view = self.mesh.model
        surface = Surface(view, side, distal=part)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, view.geom_quat[surface.geom])
        triangles = (
            surface.triangles @ rotation.reshape(3, 3).T + view.geom_pos[surface.geom]
        )
        self.surfaces[side, part] = surface, triangles
        return surface, triangles

    def positions(self, shot, side, ticks):
        view, data = self.mesh.model, self.mesh.data
        body = view.body(f"{side}_wrist_yaw_link").id
        ball = []
        for k in ticks:
            data.qpos[:] = shot.states[k, : view.nq]
            mj.mj_kinematics(view, data)
            ball.append(
                (data.qpos[36:39] - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
            )
        return np.stack(ball)

    def focus(self, result, index, label):
        shot, radius, record = result
        if label == "guide":
            little = shot.hand_region_loads_n[:, 0, 3]
            k = int(little.argmax())
            if self.little[index] != little[k] or little[k] <= 1e-6:
                raise ValueError("Replayed little-finger peak differs")
            return "left", "little", k
        event = record[label]["minimum"]
        if event != self.parts[label]["minimum"]:
            raise ValueError("The selected maximum overlap was not reproduced")
        side, k = event["side"], event["tick"]
        center = self.positions(shot, side, [k])
        gaps = [
            nearest_rubber(
                self.mesh.model, self.fingertip(side, p)[0], center, radius=radius
            )[0][0]
            for p in DISTAL
        ]
        if abs(min(gaps) - event["mm"]) > 1e-6:
            raise ValueError("Deepest hand contact is outside the long fingertips")
        return side, DISTAL[int(np.argmin(gaps))], k

    def trace(self, result, side, part, ticks):
        shot, radius, _ = result
        ball = self.positions(shot, side, ticks)
        hand = SIDES.index(side)
        force = shot.hand_patch_loads_n[ticks, hand][
            :, [list(PATCHES).index(p) for p in DISTAL]
        ]
        surface, triangles = self.fingertip(side, part)
        gap, _ = nearest_rubber(self.mesh.model, surface, ball, radius=radius)
        old, extended, _ = compare_caps(ball, side, part, radius=radius)
        collider = extended if self.extended else old
        frames = []
        for i, point in enumerate(ball):
            lines, axis, distance = cut(triangles, point, side, part, self.extended)
            vector = np.array([0, distance])
            alpha = (
                np.clip((vector @ axis) / (axis @ axis), 0, 1) if axis.any() else 0.0
            )
            measured = (
                np.linalg.norm(vector - alpha * axis)
                - INSCRIBED_MM[part]
                - radius * 1000
            )
            if abs(collider[i] - measured) > 1e-8:
                raise ValueError(
                    "Drawn collision outline differs from the simulated shape"
                )
            frames.append(
                dict(
                    y=distance,
                    axis=axis.tolist(),
                    mesh=lines.reshape(-1, 4).round(5).tolist(),
                    surface_mm=float(gap[i]),
                    collider_mm=float(collider[i]),
                    force_n=force[i].tolist(),
                )
            )
        return frames


def compare(studies, group):
    cases = select(studies)
    for study in studies:
        study.keep({i for _, i in cases})
    scenes = []
    for (label, index), picked in cases.items():
        trial = verify_draw([s.rows[index] for s in studies])
        runs = [s.replay(index) for s in studies]
        anchors = {}
        for j in picked:
            key = studies[j].focus(runs[j], index, label)
            anchors.setdefault(key, []).append(j)
        for (side, part, k), selected in anchors.items():
            stop = min(k + 24, *(len(r[0].hand_patch_loads_n) for r in runs))
            ticks = np.arange(max(0, k - 24), stop)
            traces = [
                s.trace(r, side, part, ticks)
                for s, r in zip(studies, runs, strict=True)
            ]
            scenes.append(
                dict(
                    phase=label,
                    index=index,
                    selected=selected,
                    side=side,
                    tip=part,
                    radius_mm=INSCRIBED_MM[part],
                    ball_mm=1000 * runs[0][1],
                    target_m=trial["spot"]["distance"],
                    delay=trial["delay"],
                    start=int(ticks[0]),
                    tick=int(k),
                    traces=traces,
                )
            )
    return dict(
        kind="g1-contact-depth",
        group=group,
        dt=DT,
        parts=list(DISTAL),
        policies=[s.snapshot for s in studies],
        scenes=scenes,
    )


def export(previous, current, output, *, group="extreme", g1=None):
    if output.exists():
        raise FileExistsError(output)
    studies = [Replay(path, group, g1) for path in (previous, current)]
    report = compare(studies, group)
    content = json.dumps(
        report, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("g1_depth.html").read_text(encoding="utf-8")
    if template.count("__DEPTH_DATA__") != 1:
        raise ValueError("Missing depth viewer data slot")
    output.mkdir(parents=True)
    page = output / "index.html"
    page.write_text(template.replace("__DEPTH_DATA__", content), encoding="utf-8")
    write_json(
        output / "run.json",
        dict(
            kind=report["kind"],
            group=group,
            policies=report["policies"],
            cases=len(report["scenes"]),
            html_sha256=file_sha256(page),
        ),
    )
    print(len(report["scenes"]), page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group", choices=("holdout", "extreme"), default="extreme")
    parser.add_argument("--g1", type=Path)
    export(**vars(parser.parse_args()))
