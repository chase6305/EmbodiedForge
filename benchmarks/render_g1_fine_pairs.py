"""Replay both deployed G1 controllers at predeclared extremes of a paired grid.

Pick the worst reset for each controller independently. A chapter holds both
cameras on the same finger, reset, solver sample and queue. The chart shows
the instantaneous trace. The footer gives the controller's own window score.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import audit_g1_fine_arena as arena
import audit_g1_fine_grip_surface as surface
import evaluate_g1_fine_traction as study
import g1_fine_film as film
import g1_finger_section as section
import g1_shell_loss as shell
import g1_wrist_mesh as wrist
import numpy as np
from fit_g1_fine_contact import read
from g1_lift_storage import bundle_identity
from PIL import Image

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import PUSH, RISE, SUPPORT, THRESHOLD_N
from embodiedforge.basketball.grip_history import START
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.hashing import file_sha256

# metric, larger-is-worse, title, full interval score, unit, instantaneous axis
CRITERIA = (
    ("shell_mm", False, "腕壳与球", "腕壳最小间距", "mm", "间距"),
    ("six_n", False, "六指托球", "最佳连续 150 ms 的六指下限", "N", "法向力"),
    ("pair_n", False, "两指推球", "连续 240 ms 的两指下限", "N", "法向力"),
    ("pair_travel_mm", True, "推球时的滑动", "两指中较长的承力滑移", "mm", "承力滑速"),
    (
        "guide_return_peak_n",
        True,
        "辅助手离球",
        "左手再次触球的峰值",
        "N",
        "全手法向力",
    ),
)
DIRECTION = ("左", "右")
DIGITS = dict(index="食指", middle="中指", ring="无名指")
LABEL = ("原策略", "新策略")
TINT = (film.APRICOT, film.MINT)
PHOTO = 896, 504


def extremes(scores):
    """Break exact ties in schedule order. Do not show empty recontact events."""
    left, right = scores
    if left.shape != right.shape or left.ndim != 2 or left.size == 0:
        raise ValueError("Expected two paired score grids")
    for metric, high, *_ in CRITERIA:
        selected = {}
        for source, grid in enumerate(scores):
            field = grid[metric]
            if not np.isfinite(field).all():
                raise ValueError("Nonfinite score")
            if metric == "guide_return_peak_n" and field.max() == 0:
                continue
            idx = np.argmax(field) if high else np.argmin(field)
            key = divmod(int(idx), grid.shape[1])
            selected.setdefault(key, []).append(source)
        for (i, j), sources in selected.items():
            yield metric, i, j, sources


def tips(trace):
    idx = [REGIONS.index(name) for name in SUPPORT]
    return trace.distal_n[:, :, idx]


def speed(trace):
    return 1000 * np.where(
        tips(trace)[:, 1, :2] > THRESHOLD_N,
        np.linalg.norm(trace.right_slip_m_s[:, :2], axis=2),
        0,
    )


def marker(trace, row, metric, f):
    """Return incoming sample, hand, and optional digit for a single event."""
    lag = int(row["queue"])
    expected = row[metric]
    digit = None
    if metric == "shell_mm":
        hand = int(row["right_shell_mm"] < row["left_shell_mm"])
        tick = round((row["shell_tick"] + lag) * f)
        return tick, hand, digit
    if metric == "six_n":
        start = round((row["six_start_tick"] + lag) * f)
        v = tips(trace)[start : start + 75 * f]
        k, hand, index = np.unravel_index(v.argmin(), v.shape)
        value = v[k, hand, index]
        tick = start + k
        digit = SUPPORT[index]
    elif metric in ("pair_n", "pair_travel_mm"):
        hand = 1
        start, stop = (RISE.start + lag) * f, (PUSH[1] + lag) * f
        if metric == "pair_n":
            v = tips(trace)[start:stop, 1, :2]
            k, index = np.unravel_index(v.argmin(), v.shape)
            value = v[k, index]
        else:
            v = speed(trace)[start:stop]
            distance = v.sum(axis=0) * (0.002 / f)
            index = distance.argmax()
            k = v[:, index].argmax()
            value = distance[index]
        tick = start + k
        digit = SUPPORT[index]
    elif metric == "guide_return_peak_n":
        hand = 0
        start = (START + lag) * f
        v = trace.regions[start : (CUP_END + lag) * f, 0].sum(axis=1)
        active = v > 1e-6
        released = np.maximum.accumulate(active) & ~active
        returning = np.maximum.accumulate(released) & active
        if not returning.any():
            raise ValueError("Missing return of the guide hand")
        k = np.argmax(np.where(returning, v, 0.0))
        tick, value = start + k, v[k]
    else:
        raise ValueError("Unknown hand event")
    np.testing.assert_allclose(value, expected, rtol=0, atol=2e-5)
    return int(tick), int(hand), digit


def recording(actors, key, slot, rows, motions, metric, sources, meshes):
    trial = surface.condition(key, slot)
    f = key[-1]
    shots, traces = zip(
        *(
            arena.checked_shot(a, key, slot, None, row, motion, return_trace=True)
            for a, row, motion in zip(actors, rows, motions, strict=True)
        ),
        strict=True,
    )
    ref = sources[0]
    t, hand, digit = marker(traces[ref], rows[ref], metric, f)
    # Take 36 milliseconds either side, including the true half-step minimum.
    first = max(0, t - 18 * f)
    last = t + 18 * f + 1
    w = slice(first, last)
    poses = np.stack([tr.states[w, :43] for tr in traces])
    local = None
    if metric == "shell_mm":
        centers = wrist.from_poses(actors[0].model(), poses)
        v, local = meshes[hand].nearest(centers[:, :, hand], trial["radius"], full=True)
        np.testing.assert_allclose(
            v[ref, t - first], rows[ref][metric], atol=2e-5, rtol=0
        )
    elif metric == "guide_return_peak_n":
        v = np.stack([tr.regions[w, 0].sum(1) for tr in traces])
    elif metric == "pair_travel_mm":
        v = np.stack([speed(tr)[w, SUPPORT.index(digit)] for tr in traces])
    else:
        v = np.stack([tips(tr)[w, hand, SUPPORT.index(digit)] for tr in traces])
    info = dict(
        metric=metric,
        key=key,
        slot=slot,
        sources=sources,
        scores=[float(row[metric]) for row in rows],
        hand=hand,
        digit=digit,
        first_sample=first,
        marker_sample=t,
        step_ms=2 / f,
        marker_ms=2 * t / f,
        measured=v[:, t - first].tolist(),
        trial=trial,
        shots=shots,
    )
    return info, SimpleNamespace(poses=poses, local=local, values=v)


def camera(view, record, data, k, i):
    digit, hand = record["digit"], record["hand"]
    side = SIDES[hand]
    pose = data.poses[k, i]
    if digit is not None:
        pair = ("middle", "ring") if digit == "ring" else ("index", "middle")
        rgb, points = section.frame(
            view, pose, side=side, digits=pair, angle=-7.0, distance=0.166, offset=0.009
        )
        p = section.profile(
            view.model, view.data, side, digit, samples=3, span_mm=0.15, loaded=False
        )
        if data.values[k, i] > THRESHOLD_N and p.collider_mm > 1e-6:
            raise ArithmeticError("Measured contact across a gap")
        return rgb, points[pair.index(digit)], p
    trial = record["trial"]
    angle = trial["spot"]["angle"]
    if data.local is not None:
        return section.wrist_frame(
            view, pose, side, data.local[k, i], angle, data.values[k, i]
        )
    target = pose[36:39].copy()
    target[2] -= 0.018
    cam = (angle - 127, 3, 0.66, target)
    rgb = view.frame(
        SimpleNamespace(states=data.poses), i, [k], camera=cam, draw_net=False
    )
    return rgb, None, None


def frame(view, info, data, i, number, total):
    metric = info["metric"]
    _, large, title, score, unit, axis = next(c for c in CRITERIA if c[0] == metric)
    digit = info["digit"]
    hand = DIRECTION[info["hand"]] + "手"
    if digit:
        hand += DIGITS[digit]
    trial = info["trial"]
    source = "两版" if len(info["sources"]) == 2 else LABEL[info["sources"][0]]
    focus = "最大" if large else "最低"
    times = (info["first_sample"] + np.arange(data.values.shape[1])) * info["step_ms"]
    hold = info["marker_sample"] == i + info["first_sample"]
    rate = "定格" if hold else "1/20 倍速"
    real_unit = "mm/s" if metric == "pair_travel_mm" else unit
    tag = "验证集" if info["key"][2] == "validation" else "训练和开发集"
    canvas, d = film.top(
        f"G1    /    PAIRED REPLAY     {number:02}   —   {total:02}",
        f"{title}    ·    {hand}",
        f"{source}{focus}值所在球     /     {rate}     {times[i]:.1f} ms",
        f"{tag}    /    延迟 {2 * trial['delay']} ms    /    步长 {info['step_ms']:g} ms",
    )
    for k, x in enumerate((52, 972)):
        rgb, point, p = camera(view, info, data, k, i)
        canvas.paste(Image.fromarray(rgb), (x, 144))
        tint = TINT[k]
        if point is not None:
            xx, yy = map(round, point)
            if not (18 <= xx < PHOTO[0] - 18 and 18 <= yy < PHOTO[1] - 18):
                raise ValueError(f"Hand feature outside camera at {metric} {xx} {yy}")
            px, py = x + xx, 144 + yy
            for w, color in ((6, film.BG), (3, tint)):
                d.ellipse((px - 16, py - 16, px + 16, py + 16), outline=color, width=w)
        label = (
            "空心"
            if info["shots"][k]["swish"]
            else ("命中" if info["shots"][k]["made"] else "未进")
        )
        d.rounded_rectangle((x + 18, 163, x + 240, 213), 10, fill=film.BG)
        film.text(d, x + 36, 188, LABEL[k] + "    /    " + label, 24, tint)
        if metric == "shell_mm":
            film.wrist_inset(d, x, p)
        elif p is not None:
            d.rounded_rectangle((x + 531, 534, x + 878, 629), 10, fill=film.BG)
            for name, value, h in (
                ("手模间距", p.visible_mm, 562),
                ("碰撞体间距", p.collider_mm, 601),
            ):
                film.text(d, x + 551, h, name, 22, film.FADED)
                measurement = f"{value:+.4f} mm" if value is not None else "—"
                film.number(d, x + 861, h, measurement, 23, film.WHITE, "rm")
        d.rectangle((x, 648, x + 896, 713), fill=film.CARD)
        film.text(d, x + 22, 680, "此刻" + axis, 26)
        film.number(
            d, x + 870, 680, f"{data.values[k, i]:.4f} {real_unit}", 31, tint, "rm"
        )
    film.text(d, 52, 758, score, 26)
    for k, y in enumerate((818, 883)):
        film.text(d, 52, y, LABEL[k], 24, TINT[k])
        film.number(d, 460, y, f"{info['scores'][k]:.4f} {unit}", 30, TINT[k], "rm")
    line = {"pair_n": THRESHOLD_N, "six_n": THRESHOLD_N, "shell_mm": 0}.get(metric)
    film.text(d, 610, 756, f"同步曲线    /    {axis}   ({real_unit})", 23, film.FADED)
    if line is not None:
        film.text(
            d, 1868, 756, f"虚线    {line:g} {real_unit}", 22, film.RED, anchor="rm"
        )
    film.trace_panel(
        d,
        (612, 796, 1862, 926),
        times,
        list(zip(data.values, TINT, strict=True)),
        i,
        digits=3 if data.values.max() < 1 else 2,
        ref=line,
    )
    note = {
        "shell_mm": "圆圈标出腕壳最近点。右下是该点剖面，橙色为球面，蓝色为腕壳。",
        "six_n": "同一时刻、同一根手指。左下数值按每版各自最稳的连续 150 毫秒计算。",
        "pair_n": "同一时刻、同一根手指。左下数值取右手食指和中指在整个推球窗口的最低值。",
        "pair_travel_mm": "只累计指尖受力超过 0.1 N 时的滑动。定格在滑移较长的手指承力滑速最高的时刻。",
        "guide_return_peak_n": "两条曲线记录左手总法向力。左下数值只统计左手第一次离球后再次接触的负荷。",
    }[metric]
    detail = f"{info['key'][0]}    /    {trial['spot']['name']}"
    film.bottom(d, note, detail)
    return canvas


def render(
    finger,
    before,
    after,
    first,
    second,
    output,
    *,
    plan,
    name="paired",
    preview=False,
    g1=None,
    ffmpeg="ffmpeg",
):
    keys = study.schedule(finger, plan, name)
    roots = (before, after)
    scans = (first, second)
    paths = [r / "frozen.json" for r in roots] + [s / "run.json" for s in scans]
    digests = list(map(file_sha256, paths))
    docs = [read(p) for p in paths[:2]]
    court = read(finger / "clearance/frozen.json")["deploy"]["court.xml"]
    values = []
    for root, scan, doc in zip(roots, scans, docs, strict=True):
        if (
            doc.get("simulation_only") is not True
            or doc["deploy"] != bundle_identity(root / "deploy")
            or doc["deploy"]["court.xml"] != court
        ):
            raise ValueError("Inconsistent paired replay controller")
        values.append(study.verify(scan, keys, doc["deploy"], None))
    actors = [Deployment(p / "deploy") for p in roots]
    meshes = shell.visible(None)
    sequence = []
    count = 0
    for metric, idx, slot, sources in extremes([z[0] for z in values]):
        scores, motion = zip(
            *((v[idx, slot], m[idx, slot]) for v, m in values), strict=True
        )
        info, data = recording(
            actors, keys[idx], slot, scores, motion, metric, sources, meshes
        )
        print(
            metric,
            idx,
            slot,
            info["digit"],
            info["marker_ms"],
            info["scores"],
            flush=True,
        )
        # One millisecond of motion per video frame. For 0.5 ms samples,
        # start on the parity of the selected extremum.
        marker = info["marker_sample"] - info["first_sample"]
        step = keys[idx][-1] // 2
        times = [
            (t, 88 if t == marker else 1)
            for t in range(marker % step, data.values.shape[1], step)
        ]
        last = count + sum(repeat for _, repeat in times)
        _, _, title, score, unit, _ = next(row for row in CRITERIA if row[0] == metric)
        label = "两版" if len(sources) == 2 else LABEL[sources[0]]
        info.update(
            index=idx,
            first=count,
            focus=count + marker // step,
            stop=last,
            title=f"{title}  ·  {label}",
            score=score,
            unit=unit,
            frames=times,
        )
        sequence.append((info, data, times))
        count = last
    if (
        digests != list(map(file_sha256, paths))
        or file_sha256(plan) != study.PLAN_SHA256
    ):
        raise ValueError("Paired replay inputs changed")
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        for j, (info, data, times) in enumerate(sequence, 1):
            with film.camera(g1, *PHOTO, radius=info["trial"]["radius"]) as view:
                for t, repeat in times:
                    if preview and repeat == 1 and t not in (times[0][0], times[-1][0]):
                        continue
                    image = frame(view, info, data, t, j, len(sequence))
                    if repeat > 1 or preview:
                        image.save(
                            output / f"{j:02}-{info['metric']}-{t}.jpg", quality=94
                        )
                    if not preview:
                        for _ in range(repeat):
                            yield image

    if preview:
        list(frames())
        return
    meta = dict(
        kind="g1-paired-extremes",
        study=name,
        plan=study.PLAN_SHA256,
        frozen=digests[:2],
        recordings=digests[2:],
        count=count,
        chapters=[row[0] for row in sequence],
    )
    film.encode(output, frames(), ffmpeg, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("finger", "before", "after", "first", "second", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument(
        "--study", choices=("complete", "paired"), dest="name", default="paired"
    )
    p.add_argument("--preview", action="store_true")
    p.add_argument("--g1", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    render(**vars(p.parse_args()))
