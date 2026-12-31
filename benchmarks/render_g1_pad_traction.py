"""Compare the traction fit and the final ONNX on matched noisy pad trials.

Replay the same incoming lift, reconstruct physical fingertip velocities,
and measure the unmodified hand surface separately at each recorded pose.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import g1_pad_motion as motion
import numpy as np
import torch
from audit_g1_hands import Surface
from record_g1_pad_training import deployed_trials, restore, shoot
from render_g1_pad_training import verify
from render_g1_soft_release import (
    FPS,
    PHOTO,
    SIZE,
    Take,
    focus,
    frame,
)

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import CUP_END, Spot
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

TITLES = {
    "peak": "原左小指峰值最高",
    "typical": "原小指冲量最接近中位数",
    "travel": "原双指滑程最长",
    "adverse": "滑程变化最不利",
    "weakest": "重校后较弱指受力最小",
    "return": "重校后左手有回碰",
}


class NativeTake(Take):
    def __init__(self, model, shot, trial, expected, side):
        lag = trial["delay"]
        key = slice(grip.START + lag, CUP_END + lag)
        self.clip = Recording(
            {}, [trial["spot"]], shot.states[key][None], shot.commands[key][None]
        )
        measured, normal, self.travel = motion.measure(model, shot, lag)
        if measured != expected:
            raise ValueError("Regenerated fingertip path differs from the recording")
        self.values = measured["handoff"]
        left = shot.hand_region_loads_n[key, 0]
        self.hand = left.sum(1)
        little = left[:, REGIONS.index("little")]
        self.alone = (little > THRESHOLD_N) & (self.hand - little <= THRESHOLD_N)
        self.force = normal[:, 1, :2] if side else normal[:, 0, 2:4]
        if not side:
            # The headline integrates the whole digit. Never label another
            # segment's force as that of a marked fingertip.
            np.testing.assert_allclose(
                self.force,
                left[:, [REGIONS.index(p) for p in ("ring", "little")]],
                atol=3e-6,
                rtol=2e-6,
            )
        self.xyz = np.empty((*self.force.shape, 3))
        self.mesh = np.full_like(self.force, np.nan)

    def record(self, t):
        return dict(
            handoff=self.values,
            load_n=self.force[t].tolist(),
            mesh_mm=[float(v) if np.isfinite(v) else None for v in self.mesh[t]],
            guide_n=float(self.hand[t]),
            so_far_mm=self.travel[t].tolist(),
            path_mm=self.travel[-1].tolist(),
        )


def replay(actors, table, c, trial):
    """Measure both policies on the same ball and the same incoming state."""
    i = c["trial_id"]
    model = motion.rigid_model(actors[-1], trial)
    indices = (0, -2 if c["stage"] == 1 else -1)
    pair = []
    for k in indices:
        shot = shoot(actors[k], trial)
        if k == 0:
            stop = grip.START + trial["delay"] + 1
            prefix = shot.states[:stop]
        else:
            np.testing.assert_array_equal(shot.states[:stop], prefix)
        pair.append(NativeTake(model, shot, trial, table[k][i], c["side"]))
    return pair


@torch.no_grad()
def render(teacher, pulses, root, output, *, g1=None, preview=False):
    history, _, _ = verify(teacher, pulses, root)
    history["history"].pop()  # verify appends the final tight evaluation
    final = Deployment(root / "deploy")
    pairs, digest = deployed_trials(root, history["trials"], final, teacher)
    data = motion.validate(history, pairs, final.manifest, digest)
    snapshots, _, _ = restore(teacher, pulses)
    actors = [snapshots[0], snapshots[-1], final]
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def frames():
        cursor = 0
        for c in motion.chapters(data["selection"]):
            i, side, name = c["trial_id"], c["side"], c["case"]
            trial = history["trials"][i]
            pair = replay(actors, data["table"], c, trial)
            lag = trial["delay"]
            radius = trial["radius"]
            with closing(
                View(
                    g1,
                    *PHOTO,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    middle_capsule=True,
                    ball_radius=radius,
                )
            ) as view:
                hand = Surface(view.model, ("left", "right")[side]).geom
                for take in pair:
                    take.measure(view, hand, side)
                t = (
                    motion.WINDOW.stop - 1
                    if name in ("travel", "adverse")
                    else focus(name, *pair)
                )
                last = max(int(a.values["last_guide_tick"]) for a in pair)
                stop = min(motion.STEPS, max(t + 12, last + 5, 51 if side else 33))
                hold = 76
                chapter = dict(
                    **c,
                    title=TITLES[name],
                    diameter_mm=2000 * radius,
                    yaw_deg=float(np.rad2deg(Spot(**trial["spot"]).yaw)),
                    lag_ms=round(lag * 1000 * DT),
                    first_tick=grip.START + lag,
                    ticks=stop,
                    start_frame=cursor,
                    focus_tick=t + grip.START + lag,
                    focus_frame=cursor + t,
                    end_frame=cursor + stop + hold,
                    before=pair[0].record(t),
                    after=pair[1].record(t),
                    limit=max(
                        5, 5 * int(np.ceil(max(a.force.max() for a in pair) / 5))
                    ),
                )
                chapters.append(chapter)
                print(name, i, t, c["stage"], flush=True)
                if preview:
                    frame(view, pair, chapter, t, True).save(
                        output / f"{name}-{c['stage']}.jpg", quality=95
                    )
                else:
                    for tick in range(stop):
                        image = frame(view, pair, chapter, tick, tick == t)
                        if tick == t and name == "travel" and c["stage"] == 2:
                            image.save(output / "poster.jpg", quality=96)
                        for _ in range(1 + (hold if tick == t else 0)):
                            yield image
                cursor = chapter["end_frame"]

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-pad-traction-film",
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
            progress_sha256=file_sha256(root / "pressure_progress/run.json"),
            pairs_sha256=digest,
            policy_sha256=data["policy_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
            chapters=chapters,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pulses", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
