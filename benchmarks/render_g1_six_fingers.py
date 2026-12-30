"""Replay real support checkpoints and delayed pickups, including regressions."""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
import record_g1_support as grid
from g1_finger_loads import LIFT, THRESHOLD_N
from g1_support_cases import versions
from PIL import ImageDraw
from render_g1_cradle import END, FPS, PANES, SHOT, VIDEO, Lift, camera, contact_panels
from render_g1_progress import MINT, PALE, SOFT, text

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.motion import SPOTS, place
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
TITLES = {
    "recovered": "连续承力改善最多",
    "minimum": "新版连续承力最短",
    "regression": "连续承力变化最小",
}


def interval(mask):
    """Half-open interval of the longest uninterrupted six-fingertip hold."""
    active = np.zeros(END, dtype=np.int8)
    active[LIFT] = mask[LIFT]
    changes = np.diff(np.r_[0, active, 0])
    runs = np.column_stack((np.where(changes == 1)[0], np.where(changes == -1)[0]))
    if not len(runs):
        return 0, 0
    return tuple(map(int, runs[np.argmax(runs[:, 1] - runs[:, 0])]))


class Trial:
    """Recreate a recorded developer case with the exact actuator queue."""

    def __init__(self, view, opts, recs, summary, window):
        self.stages = len(recs) - 3
        self.names = versions(self.stages)
        self.opts = opts
        self.summary = summary
        self.lifts = {}
        self.view = view
        j, lag = opts["slot"], opts["delay"]
        self.poses = []
        self.loads = []
        for state, force, _, _ in recs:
            # Compare on the command clock. All members have the same physical
            # lag and the same gravitational fall before the first command.
            take = state[j, lag : lag + END, : view.model.nq]
            self.poses.append(np.stack([place(q, SPOTS[SHOT]) for q in take]))
            self.loads.append(force[j, lag : lag + END])
        self.clip = Recording(
            dict(form="adaptive", court="original"),
            [],
            np.stack(self.poses),
            np.empty(0),
        )
        self.loads = np.stack(self.loads)
        self.active = (self.loads > THRESHOLD_N).all(-1)
        self.holds = [interval(x.all(-1)) for x in self.active]
        if np.any(summary[:, grid.METRICS.index("loaded_outside_tips")]):
            raise ValueError("A shaft load cannot be drawn as a tip contact")
        np.testing.assert_array_equal(self.active[:, LIFT].sum(1) * 2, summary[:, :2])
        np.testing.assert_array_equal(
            [(b - a) * 2 for a, b in self.holds], summary[:, -1]
        )
        first = window.start + 1
        for k in range(1, len(recs)):
            np.testing.assert_array_equal(
                self.clip.states[k, :first], self.clip.states[0, :first]
            )
        # Choose a single hand per comparison. The larger change identifies
        # the main contributor for the side-by-side detail.
        before, after = self.active[-2:].all(-1)
        # Freeze the same instant at all checkpoints. Prefer the middle
        # of the longest newly supported interval over a one-step force peak.
        gained = self.active[self.stages].all(-1) & ~self.active[0].all(-1)
        start, end = interval(gained)
        self.training_focus = (start + end) // 2 if start < end else 100
        self.change = int(summary[-1, -1] - summary[-2, -1])
        old, new = self.active[-2:]
        if self.change < 0:
            old, new = new, old
        eligible = new & ~old
        self.hand = int(np.argmax(eligible[LIFT].sum(0)))
        mask = (before & ~after) if self.change < 0 else (after & ~before)
        a, b = interval(mask & eligible[:, self.hand])
        if a == b:
            a, b = self.holds[-1]
        self.focus = (a + b) // 2 if b > a else 102

    def lift(self, i):
        if i not in self.lifts:
            self.lifts[i] = Lift(self.view, self.clip, i, self.loads[i])
        return self.lifts[i]

    def evidence(self, indices, tick):
        return [
            dict(
                stage=self.names[i],
                hold_ticks=list(self.holds[i]),
                longest_ms=int(self.summary[i, -1]),
                both_ms=int(self.summary[i, 2]),
                force_n=self.loads[i, tick].tolist(),
                signed_mesh_mm=self.lift(i).gaps[tick].tolist(),
            )
            for i in indices
        ]


def stripe(image, trial, stages, tick):
    """Highlight every six-tip contact and the current 2 ms command."""
    draw = ImageDraw.Draw(image)
    for left, stage in zip(PANES, stages, strict=True):
        text(draw, (left + 9, 738), "六指共托", 18, SOFT)
        x0, w = left + 147, 366
        draw.rectangle((x0, 734, x0 + w, 742), fill="#193444")
        mask = np.zeros(END, dtype=int)
        mask[LIFT] = trial.active[stage, LIFT].all(-1)
        events = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
        for a, b in events.reshape(-1, 2):
            draw.rectangle(
                (
                    x0 + round(a * w / (END - 1)),
                    734,
                    x0 + round(b * w / (END - 1)) - 1,
                    742,
                ),
                fill=MINT,
            )
        pos = x0 + round(w * tick / (END - 1))
        draw.line((pos, 729, pos, 747), fill=PALE, width=3)
        ms = int(trial.summary[stage, 2])
        text(
            draw,
            (left + 887, 737),
            f"累计 {ms} ms   /   60–330 ms",
            18,
            SOFT,
            anchor="rm",
        )
    return image


def training(view, trial, step, tick, hold, mean_ms):
    lift = trial.lift(step)
    panels = []
    for j, hand in enumerate(("左手", "右手")):
        panels.append((lift, j, camera([lift], j, tick), hand, None))
    name = f"阶段 {step} / {trial.stages}" if step else "训练起点"
    caption = f"同一初态   /   整组平均六指共托 {mean_ms:.1f} ms   /   此球 {trial.summary[step, 2]:.0f} ms"
    frame = contact_panels(view, panels, tick, hold, "托球训练", name, caption)
    return stripe(frame, trial, (step, step), tick)


def comparison(view, trial, key, tick, hold):
    hand = trial.hand
    pair = [trial.lift(i) for i in (-2, -1)]
    cam = camera(pair, hand, tick)
    labels = ("原托球", "提前调整")
    panels = [
        (item, hand, cam, label, f"六指连续 {int(trial.summary[i - 2, -1])} ms")
        for i, (label, item) in enumerate(zip(labels, pair, strict=True))
    ]
    title = TITLES[key]
    if key == "regression" and trial.change < 0:
        title = "连续承力退步最多"
    radius = BALL_RADIUS * 1000 + trial.opts["shift"][0]
    label = "右手" if hand else "左手"
    caption = f"{title}    /    半径 {radius:.1f} mm    /    已对齐 {2 * trial.opts['delay']} ms 延迟"
    frame = contact_panels(view, panels, tick, hold, "同球对照", label, caption)
    return stripe(frame, trial, (-2, -1), tick)


def verify(source, fit, carry, calibrated, audit):
    info, meta, variants = grid.load(source, fit, carry, calibrated)
    report = json.loads((audit / "run.json").read_bytes())
    raw = audit / "trials.npy"
    if (
        report["kind"] != "g1-support-training-grid"
        or report["fit_run_sha256"] != file_sha256(fit / "run.json")
        or report["trials_sha256"] != file_sha256(raw)
        or report["support_sha256"] != info["support_sha256"]
        or report["previous_sha256"] != meta["initial_sha256"]
        or report["lift_sha256"] != meta["lift_sha256"]
        or report.get("support_timing", grip.SUPPORT.contract()) != info["timing"]
        or report["versions"] != list(versions(len(variants) - 3))
        or report["metrics"] != list(grid.METRICS)
        or report["threshold_n"] != THRESHOLD_N
        or report["dt"] != DT
    ):
        raise ValueError("The support snapshots or trials have changed")
    rows = np.load(raw, allow_pickle=False)
    if (
        rows.shape != (report["count"], len(variants), len(grid.METRICS))
        or grid.select(rows) != report["selected"]
        or grid.stats(rows) != report["summary"]
    ):
        raise ValueError("The recorded support summaries cannot be reproduced")
    return report, rows, variants


def render(source, fit, carry, calibrated, audit, output, *, g1=None, preview=False):
    report, rows, variants = verify(source, fit, carry, calibrated, audit)
    window = grip.support_from_contract(
        report.get("support_timing", grip.SUPPORT.contract())
    )
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def frames():
        elapsed = 0
        for key in TITLES:
            index = report["selected"][key]
            opts = grid.settings(index)
            radius = opts["shift"][0]
            values, recs = grid.run(
                source, variants, opts["profile"], radius, record=True
            )
            np.testing.assert_allclose(
                values[opts["slot"]], rows[index], rtol=0, atol=1e-9
            )
            with closing(
                View(
                    g1,
                    *VIDEO,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    ball_radius=BALL_RADIUS + radius * 0.001,
                )
            ) as view:
                trial = Trial(view, opts, recs, rows[index], window)
                episodes = [None]
                if key == "recovered":
                    episodes = list(range(trial.stages + 1)) + episodes
                for step in episodes:
                    train = step is not None
                    if train:
                        focus = trial.training_focus
                        first, last, duration = (
                            (0 if step == 0 else window.readout),
                            164,
                            48,
                        )
                        mean = report["summary"][trial.names[step]]["both_ms"]["mean"]
                    else:
                        focus = trial.focus
                        first, last, duration = 24, 188, 72
                    event = dict(
                        case=key,
                        index=index,
                        trial=opts,
                        step=step,
                        start_frame=elapsed,
                        focus_tick=focus,
                        hand="both" if train else ("right" if trial.hand else "left"),
                        readings=trial.evidence([step] if train else [-2, -1], focus),
                    )
                    chapters.append(event)
                    for tick in range(first, last + 1):
                        hold = tick == focus
                        if preview and not hold:
                            continue
                        if train:
                            img = training(view, trial, step, tick, hold, mean)
                        else:
                            img = comparison(view, trial, key, tick, hold)
                        if hold:
                            event["focus_frame"] = elapsed
                            name = f"stage-{step}" if train else key
                            img.save(output / f"{name}.jpg", quality=96)
                            if not train and key == "recovered":
                                img.save(output / "poster.jpg", quality=96)
                        count = duration if hold else 1
                        if not preview:
                            for _ in range(count):
                                yield img
                        elapsed += count
                    event["end_frame"] = elapsed
                    print(key, step, index, elapsed, flush=True)

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-support-film",
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
            audit_sha256=file_sha256(audit / "run.json"),
            lift_sha256=report["lift_sha256"],
            support_sha256=report["support_sha256"],
            court_sha256=report["court_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
            chapters=chapters,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "fit", "carry", "calibrated", "audit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
