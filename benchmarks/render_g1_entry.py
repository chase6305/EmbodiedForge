"""Show a shallow edge shot and a matched control, plus each accepted update.

Use both deployed ONNX controllers in the arena. Intermediate training
snapshots replace just the final action query with a checkpoint evaluation.
Keep the target, reset, noise, calibrated aim and motor delay identical.
"""

import argparse
import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from evaluate_g1_drive_transfer import LABELS, replay_metrics
from fit_g1_entry import rank
from fit_g1_near_reach import report
from g1_entry_challenge import challenge_set
from g1_lift_storage import verify_samples
from g1_substep_release import validate_pulse
from PIL import Image, ImageDraw
from render_g1_near_reach import (
    CASE,
    FPS,
    SEED,
    SIZE,
    Observed,
    edge_case,
    evidence,
    parameters,
    rollout,
    sequence,
    shot_frames,
)
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.adaptive import ENTRY_BAND_MM
from embodiedforge.basketball.finger_loads import finger_loads, guide_handoff
from embodiedforge.basketball.hand_geometry import has_middle_capsule, inscribed
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.render import encode_frames
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PRIMARY = 7364
STEP_FRAMES = 32
CARD_FRAMES = 5 * FPS


def verify(root):
    info = json.loads((root / "run.json").read_bytes())
    if info["kind"] != "g1-shallow-entry" or tuple(info["band_mm"]) != ENTRY_BAND_MM:
        raise ValueError("Expected a shallow-entry calibration")

    def read(name, key):
        path = root / name
        verify_samples(path, key)
        return np.load(path, allow_pickle=False)

    data = read("training.npy", info["releases_sha256"])
    n = len(data)
    valid = info["validation"]
    v = valid["current"]["count"] if valid else 0
    candidates = info["candidates"]
    if (
        [r["training"] for r in info["cases"]] != [True] * n + [False] * v
        or data.shape != (n, 1 + len(candidates))
        or report(data[:, 0], data[:, 0]) != info["teacher"]
    ):
        raise ValueError("Inconsistent training examples")
    if valid:
        held = read("validation.npy", valid["releases_sha256"])
        if held.shape != (v, 2) or any(
            report(held[:, i], held[:, 0]) != valid[k]
            for i, k in enumerate(("previous", "current"))
        ):
            raise ValueError("Incorrect validation forecasts")
    eligible = []
    for i, row in enumerate(candidates):
        trained = report(data[:, i + 1], data[:, 0])
        if trained != row["training"]:
            raise ValueError("Different training forecast")
        key = rank(trained, info["teacher"], row["command_bounds"])
        if key is not None:
            eligible.append((key, i))
    j = info["selected"]
    if not eligible or min(eligible)[1] != j:
        raise ValueError("Different entry calibration")
    rec = candidates[j]
    waves = read(f"waves-{j}.npy", rec["waves_sha256"])
    updates = [r["update"] for r in rec["history"]]
    if updates != list(range(len(waves))) or waves[0].any():
        raise ValueError("Missing training updates")
    for wave in waves:
        validate_pulse(wave)
    if "guide_release" in rec:
        from g1_entry_guide import verify as verify_guide

        verify_guide(root, info)
    return info, waves


@torch.no_grad()
def verify_proposal(before, after, info, waves, model):
    """Rebuild the chosen action from both stored arm updates."""
    from embodiedforge.basketball.policy import checkpoint

    path = after / "checkpoint.json"
    if (
        before.source_sha256 != info["teacher_sha256"]
        or file_sha256(path) != info["checkpoint_sha256"]
    ):
        raise ValueError("Different guide parent or output")
    proposal = deepcopy(before)
    proposal.install_entry_wave(waves[-1, :, 22:])
    tables = []
    if "guide_release" in info["candidates"][info["selected"]]:
        from g1_entry_guide import fold
        from g1_entry_guide import verify as verify_guide

        tables = verify_guide(after, info, actor=proposal)
        fold(proposal, tables[-1][-1])
    if (
        checkpoint(proposal, model) != json.loads(path.read_bytes())
        or proposal.command_margin(model) != info["command_bounds"]
    ):
        raise ValueError("Arm updates do not reproduce the selected checkpoint")
    return tables


class Snapshot(Observed):
    """Roll out the same pickup graph, then a stored training update."""

    policy = None

    def __call__(self, obs):
        self.observation = obs.copy()
        return (
            self.policy(torch.from_numpy(obs[None].astype(np.float64)))
            .float()
            .numpy()[0]
        )


def measure(shot, trial, diff):
    return dict(
        **evidence(shot, trial),
        stream_max_error=diff,
        entry_deg=shot.metrics["free_entry_deg"],
        effort=shot.metrics["peak_demand_fraction"],
        fingers=finger_loads(
            shot.hand_region_loads_n, shot.metrics["release_s"], trial["delay"]
        ),
        guide=guide_handoff(shot.hand_region_loads_n, trial["delay"]),
    )


@torch.no_grad()
def collect(before, after, primary=PRIMARY, control=CASE, *, challenge=False):
    if primary == control:
        raise ValueError("Use a different control shot")
    torch.set_num_threads(1)
    info, waves = verify(after / "train")
    actors = []
    for path, source in ((before, "teacher_sha256"), (after, "checkpoint_sha256")):
        actor = Observed(path / "deploy")
        model = actor.model()
        net = read_policy(model, path / "train").eval().requires_grad_(False)
        if (
            net.source_sha256 != info[source]
            or actor.manifest["checkpoint_sha256"] != info[source]
            or actor.manifest["court_sha256"] != info["court_sha256"]
        ):
            raise ValueError("Different policy or arena for entry comparison")
        actors.append((actor, net))
    if actors[0][0].manifest["policy_sha256"] != info["teacher_policy_sha256"]:
        raise ValueError("Wrong baseline ONNX")
    np.testing.assert_array_equal(actors[1][1].entry_wave.numpy(), waves[-1, :, 22:])
    guide = bool(verify_proposal(actors[0][1], after / "train", info, waves, model))
    snapshot = Snapshot(before / "deploy")
    snapshot.policy = deepcopy(actors[0][1])
    movies, progress = [], []
    if challenge:
        audit, trials = challenge_set(after, actors)
    else:
        audit = dict(seed=SEED)
        trials = [
            (i, dict(trial=edge_case(i, SEED, 1, 1, 120, 1.5, 0.04)))
            for i in (primary, control)
        ]
    for index, pair in trials:
        trial = pair["trial"]
        spot, cfg = parameters(trial)
        end = grip_history.START + trial["delay"] + 1
        results, rows = [], []
        for actor, net in actors:
            shot, diff = rollout(actor, spot, court="arena", **cfg)
            if challenge:
                label = LABELS[len(results)]
                if replay_metrics(shot, diff, audit["metrics_version"]) != pair[label]:
                    raise ValueError("Different shallow arena replay")
            x = torch.from_numpy(actor.observation[None].astype(np.float64))
            aim = net.corrected_aim(x)
            margin = net.entry_margin(x)
            rows.append(
                dict(
                    **measure(shot, trial, diff),
                    sha256=actor.manifest["policy_sha256"],
                    proposal_m=aim[0].tolist(),
                    applied_m=net.applied_aim(aim)[0].tolist(),
                    margin_mm=float(margin.item()),
                )
            )
            results.append(shot)
        np.testing.assert_array_equal(*(a.observation for a, _ in actors))
        np.testing.assert_array_equal(*(s.states[:end] for s in results))
        for key in ("proposal_m", "applied_m", "margin_mm"):
            np.testing.assert_array_equal(*(r[key] for r in rows))
        gain = float(net.entry_amount(margin).item())
        if not gain:
            # The entry pulse is inactive here. A separately trained left
            # arm has an affine range gate which remains active on this shot.
            if guide:
                fixed = np.r_[0:15, 22:29]
                np.testing.assert_array_equal(*(s.commands[:, fixed] for s in results))
            else:
                np.testing.assert_array_equal(*(s.commands for s in results))
                np.testing.assert_array_equal(*(s.states for s in results))
        movies.append(
            (
                results,
                dict(
                    trial=trial,
                    **({"trial_index": index} if challenge else {"pad_index": index}),
                    outcomes=rows,
                    entry_amount=gain,
                    **({"guide_release": True} if guide else {}),
                    middle_capsule=has_middle_capsule(model),
                    inscribed=inscribed(model),
                ),
            )
        )
        if not challenge and index == primary:
            for step, wave in enumerate(waves):
                snapshot.policy.install_entry_wave(wave[:, 22:])
                shot, diff = rollout(snapshot, spot, court="arena", **cfg)
                np.testing.assert_array_equal(
                    snapshot.observation, actors[0][0].observation
                )
                np.testing.assert_array_equal(
                    shot.states[:end], results[0].states[:end]
                )
                progress.append(dict(update=step, **measure(shot, trial, diff)))
    j = info["selected"]
    return movies, dict(
        kind="g1-entry-challenge" if challenge else "g1-entry-film",
        **audit,
        fit_sha256=file_sha256(after / "train/run.json"),
        selected=j,
        court_sha256=info["court_sha256"],
        history=info["candidates"][j]["history"],
        **({"guide_release": True} if guide else {}),
        progress=progress,
        teacher=info["teacher"],
        trained=info["candidates"][j]["training"],
        validation=info["validation"],
        comparisons=[m[1] for m in movies],
    )


def graph(draw, x, y, title, values, unit, step, color):
    """Same axes for every frame. Future values are revealed on acceptance."""
    text(draw, (x, y), title, 30, PALE)
    text(draw, (x + 790, y), f"{values[step]:.2f}{unit}", 38, color, "mono", "rm")
    lo, hi = min(0, min(values)), max(0.01, max(values))
    if lo == hi:
        hi = lo + 1

    def xy(i, v):
        return (
            x + 40 + int(i * 717 / max(1, len(values) - 1)),
            y + 242 - int(160 * (v - lo) / (hi - lo)),
        )

    draw.rounded_rectangle((x, y + 51, x + 790, y + 277), 12, fill="#102332")
    for v in np.linspace(lo, hi, 5):
        draw.line((x + 23, xy(0, v)[1], x + 767, xy(0, v)[1]), SLATE, 2)
    draw.line((x + 23, xy(0, 0)[1], x + 767, xy(0, 0)[1]), SOFT, 1)
    pts = [xy(i, v) for i, v in enumerate(values[: step + 1])]
    if step:
        draw.line(pts, color, 5, joint="curve")
    for i, (a, b) in enumerate(pts):
        r = 10 if i == step else 5
        draw.ellipse((a - r, b - r, a + r, b + r), fill=color, outline=PALE, width=2)
    for i in range(len(values)):
        text(
            draw,
            (xy(i, 0)[0], y + 309),
            str(i),
            21,
            PALE if i == step else SOFT,
            "mono",
            "mm",
        )


def learning(info, step):
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    item = info["comparisons"][0]
    curves = info["progress"]
    history = info["history"]
    text(draw, (85, 77), "训练回放", 48)
    text(
        draw,
        (354, 80),
        f"右臂出手   ·   第 {step} / {len(curves) - 1} 次更新",
        31,
        MINT,
    )
    text(
        draw,
        (1825, 80),
        f"同一开发样本    #{item['pad_index']:05d}",
        30,
        SOFT,
        anchor="rm",
    )
    draw.line((85, 132, 1825, 132), SLATE, 2)
    graph(
        draw,
        90,
        197,
        f"训练目标值（{history[0]['shots']} 球）",
        [z["loss"] for z in history],
        "",
        step,
        AMBER,
    )
    graph(
        draw,
        1035,
        197,
        "过圈间隙下界",
        [z["clearance_lower_mm"] for z in curves],
        " mm",
        step,
        MINT,
    )
    graph(
        draw,
        90,
        610,
        "按离手状态预测的入圈角",
        [z["entry_deg"] for z in curves],
        "°",
        step,
        MINT,
    )
    graph(
        draw,
        1035,
        610,
        "右手双指推力下限",
        [z["fingers"]["min_weaker_finger_n"] for z in curves],
        " N",
        step,
        "#7ccafa",
    )
    draw.line((85, 970, 1825, 970), SLATE, 2)
    text(
        draw,
        (85, 1022),
        (
            "此段单独复测右臂更新。完整策略另含左手撤球训练。横轴为右臂已接受的更新次数。"
            if info.get("guide_release")
            else "左上取自训练日志。其余三项把每轮保存的动作放回同一球场重投，横轴为已接受的更新次数。"
        ),
        26,
        SOFT,
    )
    return img


def challenge_card(info):
    """Keep actual scoring separate from both aim errors and flight predictions."""
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    text(draw, (89, 96), "偏重球的低弧线测试", 49)
    text(
        draw,
        (91, 178),
        "按实际球场判定命中和触圈。两侧初始条件、测量噪声和举球动作完全相同。",
        29,
        SOFT,
    )
    pos = (115, 612, 855, 1038, 1280, 1534, 1792)
    heads = (
        "距离与策略",
        "命中",
        "动作合格且空心",
        "碰圈",
        "间隙下界",
        "双指推力下限",
        "辅手回碰",
    )
    for i, (x, label) in enumerate(zip(pos, heads, strict=True)):
        text(draw, (x, 296), label, 26, SOFT, anchor="rm" if i else "lm")
    for j, (distance, row) in enumerate(
        zip(("2.00–2.04 m", "2.52–2.82 m"), info["groups"], strict=True)
    ):
        for i, key in enumerate(LABELS):
            y = 396 + 256 * j + 111 * i
            color = (AMBER, MINT)[i]
            draw.rounded_rectangle(
                (88, y - 48, 1825, y + 48), 13, fill="#123737" if i else "#102332"
            )
            text(draw, (115, y), distance + ("    调整前", "    调整后")[i], 29, color)
            p = row[key]
            values = (
                f"{p['made']}/{row['count']}",
                str(p["valid_swishes"]),
                str(p["touches"]),
                f"{p['lower_mm']:.2f} mm",
                f"{p['min_pair_n']:.2f} N",
                str(p["recontacts"]),
            )
            for x, value in zip(pos[1:], values, strict=True):
                text(draw, (x, y), value, 32, color, "mono", "rm")
    text(
        draw,
        (90, 911),
        "第一球取近距离组调整前的最小间隙，第二球取较远组调整后的最小间隙。两组各自单独排序。",
        27,
        PALE,
    )
    text(
        draw,
        (90, 978),
        "间隙下界覆盖物理步之间的运动。双指取推球时段内食指和中指中较小的力。回碰按球数统计。",
        26,
        SOFT,
    )
    return img


def card(info):
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    text(draw, (89, 110), "低弧线样本复查", 52)
    text(
        draw,
        (91, 202),
        "只统计举球时预测间隙低于 8 毫米的轨迹。训练和留出样本按物理参数组分开。",
        30,
        SOFT,
    )
    pos = (115, 600, 900, 1220, 1535, 1778)
    for x, title in zip(
        pos,
        ("阶段", "球数", "预测触圈", "平均偏差", "双指推力下限", "辅手回碰"),
        strict=True,
    ):
        text(draw, (x, 326), title, 28, SOFT, anchor="lm" if x == pos[0] else "rm")
    valid = info["validation"]
    table = [("训练前", info["teacher"]), ("训练后", info["trained"])]
    if valid:
        table.extend(
            [("留出 · 调整前", valid["previous"]), ("留出 · 调整后", valid["current"])]
        )
    for i, (label, row) in enumerate(table):
        y = 431 + 125 * i
        color = (AMBER, MINT)[i % 2]
        draw.rounded_rectangle(
            (88, y - 51, 1825, y + 51), 13, fill="#123737" if i % 2 else "#102332"
        )
        text(draw, (115, y), label, 30, color)
        values = (
            str(row["count"]),
            str(row["predicted_touches"]),
            f"{row['mean_error_mm']:.2f} mm",
            f"{row['min_pair_n']:.2f} N",
            str(row["recontacts"]),
        )
        for x, s in zip(pos[1:], values, strict=True):
            text(draw, (x, y), s, 34, color, "mono", "rm")
    text(
        draw,
        (90, 960),
        "表中触圈和落点偏差按离手后的自由飞行估算。辅手回碰计有过左手再次接触的球数。",
        27,
        SOFT,
    )
    text(
        draw,
        (90, 1014),
        "前面的两次对照使用完整球场和部署模型，实际碰圈与命中以球场回放为准。",
        27,
        SOFT,
    )
    return img


def actions(item):
    """Freeze closest approach at both times when they differ sufficiently."""
    a, b = (r["closest_tick"] for r in item["outcomes"])
    for mode, t, stride, hold in sequence(item):
        if mode == "net" and t == b and abs(a - b) >= 8:
            hold = 50
        yield mode, t, stride, hold


def render(
    before,
    after,
    output,
    *,
    primary=PRIMARY,
    control=CASE,
    g1=None,
    preview=False,
    challenge=False,
):
    movies, info = collect(before, after, primary, control, challenge=challenge)
    output.mkdir(parents=True, exist_ok=False)
    board = challenge_card(info) if challenge else card(info)
    board.save(output / "comparison.png")
    chapters = []

    def frames():
        elapsed = 0
        for j, (shots, item) in enumerate(movies):
            elapsed = yield from shot_frames(
                shots,
                item,
                actions(item),
                output,
                chapters,
                g1,
                preview,
                elapsed=elapsed,
                prefix="control-" if j else "",
                **(
                    {"trial_index": item["trial_index"]}
                    if challenge
                    else {"pad_index": item["pad_index"]}
                ),
            )
            if j == 0:
                for step in range(len(info["progress"])):
                    page = learning(info, step)
                    hold = STEP_FRAMES if step < len(info["progress"]) - 1 else 2 * FPS
                    chapters.append(
                        dict(kind="update", step=step, frame=elapsed, hold=hold)
                    )
                    elapsed += hold
                    if preview:
                        if step == len(info["progress"]) - 1:
                            page.save(output / "updates.png")
                    else:
                        for _ in range(hold):
                            yield page
        chapters.append(dict(kind="summary", frame=elapsed, hold=CARD_FRAMES))
        if not preview:
            for _ in range(CARD_FRAMES):
                yield board

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    info.update(
        fps=FPS,
        frames=chapters[-1]["frame"] + CARD_FRAMES,
        chapters=chapters,
        video_sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "run.json", info)
    print(chapters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--primary", type=int, default=PRIMARY)
    parser.add_argument("--control", type=int, default=CASE)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--challenge",
        action="store_true",
        help="Rank and replay the two shallow arena groups",
    )
    render(**vars(parser.parse_args()))
