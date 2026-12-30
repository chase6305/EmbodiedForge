"""Inspect the two worst double omissions on the actual flexible-net court.

Match the recorded controller and every 1.9 s state hash. For trajectories
without a confirmed net exit, also finish draining the queue and follow the
same solver to 2.6 s. The longer observation does not replace the first score.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import audit_g1_fine_queue as queue
import audit_g1_substeps as court
import g1_fine_film as film
import mujoco as mj
import numpy as np
from g1_lift_storage import bundle_identity
from PIL import Image

from embodiedforge.basketball.court import KNOTS, NetTrace
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.scene import RIM_HEIGHT
from embodiedforge.runtime.hashing import file_sha256

TAIL = 350
PHOTO = (896, 504)
COLORS = (film.APRICOT, film.MINT)
LABELS = ("保持上一条", "队列插值")


def load(path):
    return json.loads(path.read_bytes())


def key(row):
    return row["factor"], row["spot"], row["start"], row["length"]


def extremes(rows):
    """Preselect both methods' worst predicted aim, retaining their exact pairs."""
    queue.paired(rows)
    chosen = {}
    for index, method in enumerate(queue.METHODS):
        trials = [r for r in rows[index::2] if r["length"] == 2]
        worst = max(
            trials,
            key=lambda r: float("inf") if r["radial_mm"] is None else r["radial_mm"],
        )
        chosen.setdefault(key(worst), []).append(method)
    return chosen


class Tracked(queue.Transport):
    def controller(self, target):
        self.stream = super().controller(target)
        return self.stream


def follow(model, data, issued, delay, f, trace, pending):
    """Drain the three already generated targets and retain the last one."""
    n = TAIL * f
    if (
        len(pending) != queue.QUEUE
        or any(v is None for v in pending)
        or delay != 0
        or abs(data.time - STEPS * 0.002) > 1e-9
        or not model.nflex
    ):
        raise ValueError("Expected a complete delayed queue on the net court")
    np.testing.assert_array_equal(issued, trace.commands)
    tail = NetTrace(model, n, True)
    ball = model.geom("ball").id
    poses = np.empty((n, 43))
    for i in range(n):
        data.ctrl[:] = pending[min(i // f, len(pending) - 1)]
        mj.mj_step(model, data)
        tail.step(data, i)
        poses[i] = data.qpos[:43]
        for j, ((a, b), idx) in enumerate(
            zip(data.contact.geom, data.contact.efc_address, strict=True)
        ):
            if idx >= 0 and ((a == ball and b == -1) or (b == ball and a == -1)):
                tail.touch(i, data.efc_force[idx], data.contact.dist[j])
    if data.warning.number.any() or not np.isfinite(poses).all():
        raise ArithmeticError("Invalid continuation after shot")
    from embodiedforge.basketball.court import knots

    tail.positions[-1] = knots(data.qpos, tail.rest)
    np.testing.assert_allclose(tail.positions[0], trace.net[-1], rtol=0, atol=5e-7)
    return SimpleNamespace(
        states=np.concatenate([trace.states[:, :43], poses]),
        net=np.concatenate([trace.net, tail.positions[1:]]),
        last=tail.last,
        first=tail.first,
        commands=trace.commands,
    )


def beyond(shot, data, f):
    first = shot["net"]["first_contact_s"]
    last = shot["net"]["last_contact_s"]
    if first is None and data.first is not None:
        first = 0.002 * (STEPS + data.first / f)
    if data.last is not None:
        last = 0.002 * (STEPS + data.last / f)
    below = np.flatnonzero(data.states[:, 38] < KNOTS[-1, 2] - court.BALL_RADIUS)
    exit_time = None
    if last is not None:
        hits = below[below > round(last * 500 * f)]
        if hits.size:
            exit_time = float(hits[0]) / (500 * f)
    return dict(
        initial_clear=shot["net"]["cleared_below_net"],
        first_net_s=first,
        last_net_s=last,
        exit_s=exit_time,
        height_1900_ms=float(data.states[STEPS * f, 38]),
        height_2600_ms=float(data.states[-1, 38]),
    )


def replay(actor, row):
    factor, spot, start, length = key(row)
    trial = next(r for r in court.sample(0, 0, False) if r["spot"]["name"] == spot)
    controller = Tracked(actor, row["method"], start, length)

    def drain(*args):
        return follow(*args, controller.stream.queue.pending)

    shot, data = court.shoot(
        controller, trial, factor, record=True, court="arena", continuation=drain
    )
    if (
        row["commands"] != shot["commands_sha256"]
        or row["states"] != shot["states_sha256"]
        or row["cleared"] != shot["net"]["cleared_below_net"]
        or row["rim"] != shot["rim_contact"]
        or any(row[k] != shot[k] for k in ("made", "swish"))
    ):
        raise ValueError("Different shot before the queue extension")
    return data, beyond(shot, data, factor)


def sample_cases(actor, rows):
    cases = []
    extension = []
    chosen = extremes(rows)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        pair = (a, b)
        selected = key(a) in chosen
        data = []
        for row in pair:
            if selected or not row["cleared"]:
                trace, result = replay(actor, row)
                extension.append(
                    dict(
                        key=key(row),
                        method=row["method"],
                        states=row["states"],
                        **result,
                    )
                )
                if selected:
                    data.append(trace)
        if not selected:
            continue
        factor, spot, start, length = key(a)
        tick = start + queue.QUEUE
        commands = np.stack([r.commands for r in data])
        np.testing.assert_array_equal(commands[0, :tick], commands[1, :tick])
        np.testing.assert_array_equal(
            data[0].states[: tick * factor + 1], data[1].states[: tick * factor + 1]
        )
        diff = commands[0, tick : tick + length] - commands[1, tick : tick + length]
        joint = int(abs(diff).max(axis=0).argmax())
        scene = SimpleNamespace(
            states=np.stack([v.states for v in data]),
            net=np.stack([v.net for v in data]),
            run={"court": "arena"},
            commands=commands,
        )
        cases.append(
            dict(
                pair=pair,
                case=key(a),
                source=chosen[key(a)],
                joint=joint,
                motor=actor.model().actuator(joint).name,
                scene=scene,
            )
        )
    cases.sort(key=lambda c: list(chosen).index(c["case"]))
    return cases, extension


def chapters(cases):
    result = []
    cursor = 0
    for i, c in enumerate(cases):
        factor, spot, start, _ = c["case"]
        first = 2 * (start + queue.QUEUE)
        title = "、".join(LABELS[queue.METHODS.index(m)] for m in c["source"])
        for mode, name, times, pause, focus in (
            ("court", "整球", range(0, 2200, 20), 0, 1500),
            ("release", "缺失指令", range(first - 26, first + 66, 2), 54, first + 2),
            ("net", "篮圈", range(1130, 2270, 5), 0, 1530),
        ):
            frames = [(t, pause + 1 if t == focus else 1) for t in times]
            stop = cursor + len(times) + pause
            result.append(
                dict(
                    title=f"{i + 1}  ·  {name}",
                    mode=mode,
                    index=i,
                    spot=spot,
                    clock=2 / factor,
                    source=title,
                    loss_ms=first,
                    radial=[r["radial_mm"] for r in c["pair"]],
                    first=cursor,
                    stop=stop,
                    focus=cursor + times.index(focus),
                    frames=frames,
                )
            )
            cursor = stop
    return result, cursor


def camera(chapter, scene, t):
    spot = next(s for s in SPOTS if s.name == chapter["spot"])
    if chapter["mode"] == "net":
        return 32, -13, 2.95, [0, 0, RIM_HEIGHT - 0.176]
    if chapter["mode"] == "release":
        p = scene.states[:, t, 36:39].mean(axis=0)
        return spot.angle + 47, -4, 0.98, [p[0], p[1], p[2] - 0.09]
    return spot.angle + 82, -8.5, 7.19, [*(spot.origin * 0.49), 1.81]


def error_text(v):
    return f"{v:.2f} mm" if v is not None else "未达篮圈高度"


def frame(view, c, ch, ms, freeze):
    f, spot, start, length = c["case"]
    tick = ms * f // 2
    scene = c["scene"]
    mode = ch["mode"]
    phase = {"court": "实速", "release": "1/10 倍速", "net": "1/4 倍速"}[mode]
    if freeze:
        phase = "定格"
    pic, d = film.top(
        f"G1    /    COMMAND QUEUE     {ch['index'] + 1:02}     {spot}",
        f"连续缺失 {length} 条指令    ·    {ch['source']}时的最大偏差",
        f"{phase}     /     {ms} ms",
        f"电机队列 6 ms    /    步长 {2 / f:g} ms",
    )
    cam = camera(ch, scene, tick)
    for j, (x, tint, row) in enumerate(zip((52, 972), COLORS, c["pair"], strict=True)):
        rgb = view.frame(scene, tick, [j], camera=cam)
        pic.paste(Image.fromarray(rgb), (x, 144))
        d.rounded_rectangle((x + 18, 163, x + 272, 218), 10, fill=film.BG)
        film.text(d, x + 36, 191, LABELS[j], 26, tint)
        d.rectangle((x, 648, x + 896, 713), fill=film.CARD)
        outcome = "空心" if row["swish"] else ("命中" if row["made"] else "未中")
        if row["rim"]:
            outcome = "碰圈" + outcome
        film.text(d, x + 20, 680, outcome, 26, tint)
        film.text(
            d,
            x + 870,
            680,
            f"离手 {row['release_ms']:g} ms     /     驱动峰值 {100 * row['demand']:.2f}%",
            24,
            film.WHITE,
            anchor="rm",
        )
    film.text(d, 52, 758, "预计过圈偏差", 25)
    for j, y in enumerate((818, 883)):
        film.text(d, 52, y, LABELS[j], 23, COLORS[j])
        film.number(d, 470, y, error_text(ch["radial"][j]), 28, COLORS[j], "rm")
    if mode == "release":
        a = start + queue.QUEUE
        times = np.arange(a - 13, a + 33) * 2
        signals = scene.commands[:, times // 2, c["joint"]] * 1000
        title = "同一关节的位置目标    /    " + c["motor"] + "    (mrad)"
        current = int((ms - times[0]) // 2)
        ref = None
        note = f"缺少第 {start}、{start + 1} 条目标，影响第 {a}、{a + 1} 个控制周期。取两种补偿差异最大的关节。"
    else:
        times = np.arange(0, 2200, 20) if mode == "court" else np.arange(1130, 2270, 5)
        signals = scene.states[:, times * f // 2, 38]
        title = "球心高度    /    m"
        current = int((ms - times[0]) // (20 if mode == "court" else 5))
        ref = RIM_HEIGHT
        note = "同一模型和初态。左侧保持上一条指令，右侧根据已收到的目标插值。虚线表示篮圈高度。"
    film.text(d, 614, 753, title, 23, film.FADED)
    film.trace_panel(
        d,
        (615, 795, 1861, 926),
        times,
        list(zip(signals, COLORS, strict=True)),
        current,
        digits=1 if mode == "release" else 2,
        ref=ref,
        dots=mode == "release",
    )
    film.bottom(d, note, f"电机补偿    /    {ch['loss_ms']} 和 {ch['loss_ms'] + 2} ms")
    return pic


def render(model, study, output, *, g1=None, preview=False, ffmpeg="ffmpeg"):
    log = study / "run.json"
    raw = study / "trials.jsonl"
    digest = file_sha256(log)
    doc = load(log)
    manifest = load(model / "frozen.json")
    if (
        doc["kind"] != "g1-queue-loss"
        or doc["simulation_only"] is not True
        or doc["frozen"] != file_sha256(model / "frozen.json")
        or doc["script_sha256"] != file_sha256(Path(queue.__file__))
        or doc["shots"] != file_sha256(raw)
        or manifest["deploy"] != bundle_identity(model / "deploy")
        or doc["queue_ticks"] != queue.QUEUE
        or doc["control_period_us"] != 2000
    ):
        raise ValueError("Changed loss study or deployment")
    with raw.open(encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    if doc["summary"] != {
        str(n): queue.paired([r for r in rows if r["length"] == n]) for n in (1, 2)
    }:
        raise ValueError("Inconsistent omission totals")
    actor = Deployment(model / "deploy")
    cases, extended = sample_cases(actor, rows)
    schedule, count = chapters(cases)
    print("extended", extended, flush=True)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        with film.camera(g1, *PHOTO) as view:
            for i, ch in enumerate(schedule):
                offset = ch["first"]
                seen = set()
                for ms, repeat in ch["frames"]:
                    moment = offset
                    offset += repeat
                    selected = moment == ch["focus"]
                    if preview and not (
                        selected
                        or ms == ch["frames"][0][0]
                        or ms == ch["frames"][-1][0]
                    ):
                        continue
                    image = frame(view, cases[ch["index"]], ch, ms, repeat > 1)
                    if preview or selected:
                        if ms in seen:
                            raise ValueError("Duplicate frame")
                        seen.add(ms)
                        image.save(
                            output / f"{i + 1:02}-{ch['mode']}-{ms}.jpg", quality=93
                        )
                    if not preview:
                        for _ in range(repeat):
                            yield image
                print(ch["title"], offset, flush=True)

    if preview:
        list(frames())
        return
    if file_sha256(log) != digest or file_sha256(raw) != doc["shots"]:
        raise ValueError("Modified queue study")
    meta = dict(
        kind="g1-queue-comparison",
        recording=digest,
        frozen=doc["frozen"],
        count=count,
        extended=extended,
        extension_ms=2 * TAIL,
        chapters=schedule,
    )
    film.encode(output, frames(), ffmpeg, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "study", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
