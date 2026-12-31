"""Assemble the verified G1 shooting films and paired trials for offline review."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

from record_g1_training import chain
from render_g1_progress import STAGES

from embodiedforge.runtime.hashing import file_sha256

# Display order is independent of training order. Chapter offsets are relative
# to source chapters, in video frames, not simulation steps.
FILMS = (
    (
        "push/film",
        "双指训练实录",
        "手部特写与整场结果交替。每段重放保存的训练权重，球场上叠加了 16 次独立仿真。",
        [
            (0, 53, "原始受力"),
            (3, 80, "16 球失手"),
            (7, 80, "恢复 8 球"),
            (10, 53, "双指受力"),
            (11, 80, "恢复 16 球"),
        ],
    ),
    (
        "grip/shapes",
        "手模与碰撞体",
        "左画面为外观，右画面为同视角的碰撞体。橙点标记左手接触，绿点标记右手接触。圆点按实测法向力筛选。",
        [
            (0, 1, "起手"),
            (2, 73, "左手扶球"),
            (3, 62, "最后接触"),
            (5, 4, "双指推球"),
            (6, 14, "食指拨球"),
            (7, 20, "离手"),
        ],
    ),
    (
        "grip/clean",
        "完整投篮",
        "双指策略在带网场地的回放。多球画面是独立投篮的叠加，单球画面保留了球网的实际运动。",
        [
            (0, 0, "完整动作"),
            (2, 0, "托球"),
            (3, 0, "右手慢放"),
            (5, 0, "飞行"),
            (6, 0, "入网"),
            (7, 0, "原速"),
        ],
    ),
    (
        "push/progress",
        "16 个点同屏",
        "选取双指训练的 11 份权重逐一回放。投篮位置始终相同，可以逐格比较。",
        [
            (0, 0, "初始"),
            (2, 0, "失手"),
            (4, 0, "食指接近"),
            (7, 0, "双指分担"),
            (10, 0, "训练结束"),
        ],
    ),
    (
        "grip/fingers",
        "优化前后对照",
        "同一投篮条件下，左边是双指训练前的 ONNX，右边是双指策略。曲线为右手各指法向力。",
        [
            (0, 0, "2.53 米"),
            (1, 65, "近投定格"),
            (4, 0, "3.12 米"),
            (5, 64, "远投定格"),
        ],
    ),
    (
        "grip/feet",
        "出手后站稳",
        "3.12 米的第 114 号样本。两边出手和手部受力相同，右侧启用了出手后的腿部反馈。",
        [(0, 0, "起手"), (1, 67, "右脚失载"), (3, 0, "收势")],
    ),
    (
        "arc/film",
        "早期弧线训练",
        "这是更早的瞄准阶段。观察球的轨迹与落点，手部仍使用双指优化前的动作。",
        [
            (1, 0, "初始"),
            (4, 0, "瞄准"),
            (6, 0, "多点"),
            (7, 0, "托球"),
            (10, 0, "飞行"),
            (11, 0, "入网"),
        ],
    ),
)


RELEASE_FILMS = (
    (
        "release/film",
        "减力与瞄准训练",
        "从已学会双指推球的策略开始。片中选取 8 份权重，交替回放同一出手动作与 16 个球场的结果。最后三段用 ONNX。",
        [
            (0, 53, "本轮起点"),
            (4, 53, "减力第 12 步"),
            (6, 53, "减力第 43 步"),
            (10, 53, "重拟合"),
            (14, 53, "校准后"),
            (16, 0, "导出回放"),
        ],
    ),
    (
        "release/shapes",
        "手指与真实碰撞体",
        "弧顶右侧投篮。左为可见手模，右为本次仿真实际使用的碰撞体。482 毫秒时左小指仍承力 1.47 N，手模与球相隔约 0.034 毫米。负间隙表示软接触下的重叠。",
        [
            (0, 0, "托球"),
            (2, 46, "左手扶球"),
            (3, 60, "最后承力"),
            (4, 0, "左手撤开"),
            (5, 4, "双指推球"),
            (6, 14, "食指拨球"),
            (7, 0, "离手"),
        ],
    ),
    (
        "release/clean",
        "减力后完整投篮",
        "单球为 ONNX 带网回放。多球画面叠加了 16 次独立仿真。慢放保留 2 毫秒一帧的手部动作。",
        [
            (0, 0, "完整动作"),
            (2, 0, "托球"),
            (3, 0, "右手慢放"),
            (5, 0, "飞行"),
            (6, 0, "入网"),
            (7, 0, "原速"),
        ],
    ),
    (
        "release/fingers",
        "三组随机投篮",
        "左侧是原双指策略，右侧是减力和校准后。第 538 号是本轮 1,024 组测试中右侧过圈偏差最大的一球。两边使用相同的球、驱动和关节噪声。",
        [
            (0, 0, "2.59 米"),
            (1, 33, "推球定格"),
            (4, 0, "第 538 号"),
            (5, 66, "双指受力"),
            (7, 79, "过圈"),
            (8, 0, "3.14 米"),
            (9, 65, "远投定格"),
        ],
    ),
)


GUIDE_FILMS = (
    (
        "guide/film",
        "左手撤离训练",
        "同一记 3.15 米投篮的 6 个权重快照。对比 11.20 秒和 26.26 秒，左小指仍在承力，外观间隙从 +0.034 毫米变为 −0.108 毫米。正数表示分离，负数表示软接触重叠。",
        [
            (0, 58, "校准前"),
            (6, 58, "撤离训练前"),
            (9, 58, "第 1 步"),
            (12, 58, "第 4 步"),
            (15, 58, "撤离训练后"),
            (18, 58, "部署回放"),
            (20, 0, "原速"),
        ],
    ),
    (
        "guide/shapes",
        "左手撤开与右手拨球",
        "同一时刻，左边为原始手模，右边为仿真碰撞体。482 毫秒时左小指仍承力 1.63 N，随后左手撤开。右手中指和食指分担推力，最后由食指拨出。",
        RELEASE_FILMS[1][3],
    ),
    (
        "guide/clean",
        "扶球调整后完整投篮",
        "单球使用带动态球网的 ONNX 回放。多球画面叠加了 16 次独立仿真。",
        RELEASE_FILMS[2][3],
    ),
)
BALANCE_FILM = (
    "balance/feet",
    "近投支撑修正",
    "第 119 号投篮，左边左脚失载 2 毫秒。右边的腿部补偿在球离手后开始，双脚全程最低受力为 23.5 N。两边手部受力逐步一致。",
    [(0, 0, "起势"), (1, 41, "失载时刻"), (2, 20, "支撑恢复"), (3, 66, "飞行")],
)
SURFACE_FILMS = (
    (
        "surface/film",
        "指尖内收后重新训练",
        "每轮先看右手，再看同一组 16 球。比较 2.98 秒和 33.14 秒的同尺度落点图，平均过圈偏差从 13.73 降到 1.30 毫米。34.40 秒起回放导出的策略。",
        [
            (0, 53, "初始推球"),
            (1, 51, "初始落点"),
            (4, 53, "减力第 21 步"),
            (6, 53, "重新瞄准"),
            (8, 53, "驱动扰动"),
            (12, 53, "校准后"),
            (14, 53, "左手撤离"),
            (15, 54, "最终落点"),
            (16, 0, "导出回放"),
        ],
    ),
    (
        "surface/section",
        "虚抓与指尖截面",
        "圈出同一指尖。定格时白线是手模，蓝线是碰撞体，橙线是球面。小指分离后卸力，食指贴球时仍可发力。上下左右采用同一毫米比例。",
        [
            (0, 0, "左小指"),
            (2, 0, "小指截面"),
            (4, 52, "过圈"),
            (5, 0, "右食指"),
            (7, 0, "食指截面"),
            (9, 52, "过圈"),
        ],
    ),
    (
        "surface/shapes",
        "手模与内收后的碰撞体",
        "同一次弧顶右侧投篮。左边是外观，右边透视碰撞体。482 毫秒时左手小指仍有 1.66 N 的力，之后由右手双指推球，最后食指拨出。",
        RELEASE_FILMS[1][3],
    ),
)
PRECISION_FILM = (
    "surface/progress",
    "16 点同屏与指尖受力",
    "每格独立仿真。500 毫秒时看右手中指和食指的法向力，球过圈后看各点的偏差。相同纵轴展示全部 24 份快照，亮色为当前进度。",
    [
        (0, 60, "起始受力"),
        (0, 164, "初始偏差"),
        (1, 164, "偏差增大"),
        (3, 164, "反馈拟合"),
        (6, 164, "重新校准"),
        (7, 60, "最终受力"),
        (7, 164, "最终偏差"),
    ],
)
STEADY_FILMS = (
    (
        "steady/clean",
        "完整投篮与入网慢放",
        "从双手托球开始。先看全身与多球，再跟随托球、出手和入网。多球镜头合成了 16 次独立仿真。",
        RELEASE_FILMS[2][3],
    ),
    (
        "steady/feet",
        "慢响应下的远投支撑",
        "两次慢响应远投曾在出手后短暂失去左脚支撑。右边只改变腿部目标，逐步核对了相同的手部受力和篮球飞行轨迹。",
        [
            (0, 0, "第 37 号"),
            (1, 49, "588 毫秒"),
            (2, 20, "支撑恢复"),
            (4, 0, "第 45 号"),
            (5, 48, "590 毫秒"),
            (6, 20, "支撑恢复"),
        ],
    ),
)
FREE_START_FILMS = (
    (
        "catch/film",
        "接球后的投篮训练",
        "先看右手特写，再看 16 个点位的落点。对照 1.06 秒与 31.16 秒的同一出手时刻，食指分担了更多推力。34.40 秒起播放导出策略。",
        [
            (0, 53, "迁移后"),
            (1, 51, "初始落点"),
            (2, 53, "驱动反馈"),
            (8, 53, "左手撤离"),
            (11, 51, "偏差回升"),
            (12, 53, "调整受力"),
            (14, 53, "重训后"),
            (15, 54, "校准后落点"),
            (16, 0, "导出回放"),
        ],
    ),
    (
        "catch/progress",
        "接球训练的 16 个点位",
        "同屏比较 8 份权重，折线记录全部 35 份快照。比较第 20、21 和 34 号，重新分配右手力量后，平均过圈偏差先上升再下降。",
        [
            (0, 60, "初始受力"),
            (0, 164, "初始偏差"),
            (1, 164, "驱动反馈"),
            (4, 164, "第 20 号"),
            (5, 164, "第 21 号"),
            (7, 60, "最终受力"),
            (7, 164, "第 34 号"),
        ],
    ),
    (
        "settle/contact",
        "双手接球与指尖截面",
        "球从静止开始下落，右手先承力，2 毫秒后左手接上。下方白线是手模，蓝线是最近的指尖碰撞球。负间隙表示软接触重叠。此段用接球重训后的第一版策略。",
        [
            (0, 0, "初始间隙"),
            (2, 0, "右手初触"),
            (3, 0, "左手初触"),
            (4, 36, "托稳"),
            (6, 35, "出手"),
            (7, 76, "入网"),
            (8, 0, "原速"),
        ],
    ),
    (
        "ready/shapes",
        "接球到出手的碰撞体",
        "外观与半透明篮球下的碰撞体同步。两侧使用同一组姿态、同一个视角，彩点标出法向力至少为 0.1 牛的接触位置。",
        [
            (0, 1, "零载荷"),
            (2, 1, "右手初触"),
            (3, 1, "左手初触"),
            (7, 62, "最后扶球"),
            (9, 5, "双指推球"),
            (10, 14, "食指拨球"),
            (11, 0, "离球"),
        ],
    ),
    (
        "ready/clean",
        "接球、投篮与入网",
        "接球并调整腿部支撑后，使用 ONNX 控制器完成投篮。单球镜头保留动态球网，多球画面叠加了 16 次独立仿真。",
        [
            (0, 0, "全身"),
            (1, 0, "多点"),
            (2, 0, "接球"),
            (3, 0, "右手出手"),
            (5, 0, "飞行"),
            (6, 0, "入网"),
            (7, 0, "原速"),
        ],
    ),
    (
        "ready/feet",
        "远投后的左脚支撑",
        "独立复测中，第 352 号和 736 号投篮的左脚曾短暂失载。右侧只改变离手后的腿部目标。两边手部受力逐步相同。",
        [
            (0, 0, "第 352 号"),
            (1, 70, "626 毫秒"),
            (2, 18, "恢复支撑"),
            (4, 0, "第 736 号"),
            (5, 66, "608 毫秒"),
            (6, 18, "恢复支撑"),
        ],
    ),
)
PARENTS = {
    "release": ("pressure", "physical"),
    "guide": ("calibration",),
    "surface": ("pressure", "physical", "calibration"),
    "settle": ("physical", "calibration"),
    "catch": ("pressure",),
}


def parents(folder):
    return [folder / name for name in PARENTS.get(folder.name, ())]


def read(path):
    return json.loads(path.read_bytes())


def check(actual, expected, subject):
    if actual != expected:
        raise ValueError(f"Mismatch for {subject}")


def actors(root, stages):
    result = {}
    prior = None
    for name in stages:
        folder = root / name
        earlier = parents(folder)
        trace = chain(folder / "train", earlier)
        if name == "arms":
            # Both effort paths start from the same wrist checkpoint.
            prior = file_sha256(root / "wrist/train/checkpoint.json")
        if name == "guide":
            # The larger residual fit branches before the earlier MLP.
            prior = file_sha256(root / "release/physical/checkpoint.json")
        if name in ("surface", "settle"):
            key = "transfer" if name == "surface" else "opening"
            fitted = read(folder / "fit/run.json")
            check(fitted["initial_sha256"], prior, key)
            prior = file_sha256(folder / "fit/checkpoint.json")
            check(fitted["checkpoint_sha256"], prior, "transferred weights")
            base = read(folder / "base/manifest.json")
            check(base["checkpoint_sha256"], prior, "transferred actor")
            result[key] = file_sha256(folder / "base/policy.onnx")
            check(result[key], base["policy_sha256"], "transferred actor")
            check(result[key], read(folder / "transfer/run.json")["policy_sha256"], key)
            if name == "settle":
                opening = read(folder / "opening.json")
                check(opening["motion"], fitted["motion"], "initial motion")
                check(opening["matches_preset"], True, "free start")
                check(opening["gradient"]["passed"], True, "free-start gradient")
        manifest = read(folder / "deploy/manifest.json")
        check(
            read((earlier or [folder / "train"])[0] / "run.json")["initial_sha256"],
            prior,
            f"{name} parent",
        )
        prior = trace[-1].digest
        check(prior, manifest["checkpoint_sha256"], name)
        digest = file_sha256(folder / "deploy/policy.onnx")
        check(digest, manifest["policy_sha256"], name)
        run = read(folder / "arena/run.json")
        check(digest, run["policy_sha256"], name)
        court = file_sha256(folder / "deploy/court.xml")
        check(court, manifest["court_sha256"], name)
        check(court, run["court_sha256"], name)
        if name in (
            "surface",
            "steady",
            "settle",
            "catch",
            "ready",
            "wrist",
            "aimed",
            "arms",
            "power",
            "plant",
        ):
            kind = "surface" if name in ("surface", "steady") else "settle"
            source = root / kind
            check(
                court,
                read(source / "fit/run.json")["court_sha256"],
                "fitted court",
            )
            check(court, file_sha256(source / "fit/court.xml"), "fit source")
            check(court, file_sha256(source / "base/court.xml"), "transferred court")
        result[name] = digest
    return result


def wrist_film(root, policies):
    info = read(root / "wrist/film/run.json")
    for stage, actor in zip(("ready", "wrist"), info["actors"], strict=True):
        check(actor["policy"], policies[stage], "wrist comparison policy")
        check(
            actor["source"],
            file_sha256(root / stage / "drives/shots.jsonl"),
            "reduced torque",
        )
    left, right = info["exported"]
    check(left["limit_nm"], right["limit_nm"], "wrist limit")
    marks = [(0, 0, "投篮准备")]
    for i, c in enumerate(info["chapters"]):
        if c["name"] == "demand":
            marks.append((i, c["last"] - c["first"], "对比峰值"))
        if c["name"] == "flight":
            marks.append((i, 0, "离手后"))
        if c["name"] == "wrist":
            step = info["training"][c["snapshot"]]["updates"]
            marks.append(
                (i, c["last"] - c["first"], f"第 {step} 步" if step else "初始权重")
            )
    note = (
        f"第 {info['index']} 号远投。手臂出力降到 90% 时，右腕偏航力矩上限为 {left['limit_nm']:.3f} N·m。"
        f"训练前后，需求峰值分别为 {left['peak_nm']:.3f} 和 {right['peak_nm']:.3f} N·m。"
        "先播放两版导出策略，再把右侧切换到各次训练保存的权重。"
    )
    return ("wrist/film", "右腕出力与限幅", note, marks)


def calibrated_film(root, stage):
    """Point at the exact grid frames and label the actual updates."""
    prefix = stage + "/progress"
    film = read(root / prefix / "run.json")
    trace = read(root / prefix / "progress.json")["snapshots"]
    dual = stage == "power"
    marks = [(0, 60, "出手"), (0, 164, "初始")]
    for i in (2, 3, 4, 5, 7) if dual else (2, 3, 4, 5):
        row = trace[film["chapters"][i]["index"]]
        label = "双臂" if row["stage"] == "drive-arm-effort" else "瞄准"
        marks.append((i, 164, f"{label} {row['updates']}"))
    return (
        prefix,
        "双臂训练与瞄准" if dual else "右腕调整后重新瞄准",
        (
            "从同一份右腕权重出发，先调整双臂出力和脚底支撑，再校正瞄准。"
            if dual
            else "从右腕出力调整后的权重出发，仅校正瞄准。"
        )
        + "每段在相同的 16 个投篮点回放一个真实训练快照。下方图表保留中间结果。",
        marks,
    )


def effort_film(root, policies):
    info = read(root / "power/effort/run.json")
    check(info["kind"], "g1-arm-effort", "paired film")
    marks = []
    for n, (case, mode) in enumerate(zip(info["cases"], ("fast", "slow"), strict=True)):
        check(case["response"], mode, "motor response")
        check(
            case["actors"],
            [policies["aimed"], policies["power"]],
            "drive comparison policy",
        )
        path = root / "power" / ("reduced-" + mode) / "pairs.jsonl"
        check(case["source"], file_sha256(path), "effort comparison")
        with path.open(encoding="utf-8") as stream:
            row = max(
                enumerate(map(json.loads, stream)),
                key=lambda r: r[1]["previous"]["peak_demand_fraction"],
            )
        check(row[0], case["index"], "peak sample")
        check(row[1]["trial"], case["trial"], "peak scenario")
        check(case["joint"], row[1]["previous"]["peak_demand_joint"], "peak joint")
        j = n * 4
        peak = info["chapters"][j + 1]
        check(peak["response"], mode, "effort chapter")
        check(peak["last"], case["exported"][0]["tick"], "peak time")
        label = "快" if n == 0 else "慢"
        marks.extend(
            [
                (j, 0, label + "响应"),
                (j + 1, peak["last"] - peak["first"], label + "响应峰值"),
                (j + 3, 85, label + "响应入网"),
            ]
        )
    return (
        "power/effort",
        "肩腕限幅对照",
        "手臂力矩上限降至 90%。各组取右腕版需求最高的一球，右侧为双臂版在同一条件下的回放。两版都做过瞄准校正。圆圈标出所测关节，红线为力矩上限。",
        marks,
    )


def patch_film(root, policies):
    folder = root / "power/section"
    film = read(folder / "run.json")
    check(film["kind"], "g1-local-finger-section", "local sections")
    check(film["prior_sha256"], policies["balance"], "original hand model")
    check(
        film["padmatch_sha256"],
        file_sha256(root / "balance/padmatch/pairs.jsonl"),
        "original contact test",
    )
    check(
        film["matched_sha256"],
        file_sha256(root / "power/matched/pairs.jsonl"),
        "new contact test",
    )
    check(
        film["patch_audit_sha256"],
        file_sha256(root / "balance/phases-padmatch.json"),
        "ray measurements",
    )
    marks = [
        (i, 0, c["label"].split(" · ")[0])
        for i, c in enumerate(film["chapters"])
        if c["label"].endswith("截面")
    ]
    check(len(marks), len(film["cases"]), "finger close-ups")
    return (
        "power/section",
        "逐指检查虚抓",
        "左侧从托球起步，右侧从接球起步。选择旧版各指沿法向间隙最大的一帧，再量接触点周围 5 毫米内手模到球面的最近间隙。看小指留缝时是否仍有力。",
        marks,
    )


def plant_film(root):
    film = read(root / "plant/feet/run.json")
    marks = []
    for i, c in enumerate(film["chapters"]):
        if c["last"] != c["event"]:
            continue
        label = f"第 {c['updates']} 步" if c["updates"] is not None else "部署对照"
        marks.append((i, c["event"] - c["first"], label))
    sample = film["chapters"][0]["index"]
    return (
        "plant/feet",
        "离手后的支撑训练",
        f"复测第 {sample} 号投篮。先看两版 ONNX 回放，再用训练前的权重对照 6 份更新后的权重。初始状态、噪声、驱动与脚下地面相同。",
        marks,
    )


def films(root, policies):
    ordered = FILMS
    if "release" in policies:
        ordered = (
            *RELEASE_FILMS[:3],
            FILMS[0],
            FILMS[3],
            RELEASE_FILMS[3],
            FILMS[1],
            FILMS[2],
            *FILMS[4:],
        )
    if "guide" in policies:
        ordered = (*GUIDE_FILMS, *ordered)
    if "balance" in policies:
        ordered = (*ordered[:3], BALANCE_FILM, *ordered[3:])
    if "surface" in policies:
        ordered = (*SURFACE_FILMS, *ordered)
    if "steady" in policies:
        ordered = (*ordered[:3], *STEADY_FILMS, *ordered[3:])
    if "surface" in policies and (root / "surface/progress/run.json").is_file():
        ordered = (*ordered[:1], PRECISION_FILM, *ordered[1:])
    if "ready" in policies:
        ordered = (*FREE_START_FILMS, *ordered)
    if "wrist" in policies:
        ordered = (wrist_film(root, policies), *ordered)
    if "aimed" in policies:
        ordered = (calibrated_film(root, "aimed"), *ordered)
    if "power" in policies:
        clean = (
            "power/clean",
            "双臂版完整投篮",
            "最新 ONNX 控制器。从双手尚未承力到接球、出手和入网。单球镜头含动态球网，多球为 16 次独立仿真叠加。",
            next(v[3] for v in FREE_START_FILMS if v[0] == "ready/clean"),
        )
        ordered = (
            calibrated_film(root, "power"),
            clean,
            *(
                [patch_film(root, policies)]
                if (root / "power/section/run.json").exists()
                else []
            ),
            effort_film(root, policies),
            *ordered,
        )
    if "plant" in policies:
        final = (
            "plant/clean",
            "接球投篮 · 最终版",
            "从双手分离到接住球、出手与入网。近距离投篮只在球离手后调整支撑，结尾包含原速镜头。",
            clean[3],
        )
        earlier = (
            "power/clean",
            "微调支撑前的投篮",
            "双臂训练与瞄准校正后的投篮。这里还未调整近距离投篮离手后的腿部支撑。",
            clean[3],
        )
        ordered = (
            ordered[0],
            final,
            *ordered[2:4],
            plant_film(root),
            earlier,
            *ordered[4:],
        )
    for path, title, note, chapters in ordered:
        stage = path.split("/")[0]
        folder = root / path
        meta = read(folder / "run.json")
        check(file_sha256(folder / "replay.mp4"), meta["video_sha256"], path)
        if not (folder / "poster.jpg").is_file():
            raise FileNotFoundError(folder / "poster.jpg")
        if "policy_sha256" in meta:
            check(meta["policy_sha256"], policies[stage], path)
        if "evaluation_sha256" in meta:
            check(
                file_sha256(root / stage / "arena/run.json"),
                meta["evaluation_sha256"],
                path,
            )
        if "progress_sha256" in meta:
            log = (
                root
                / stage
                / ("progress.json" if stage == "grip" else "progress/progress.json")
            )
            check(file_sha256(log), meta["progress_sha256"], path)
        if "pairs_sha256" in meta:
            prior, source = ("final", "paired") if meta["fingers"] else ("push", "post")
            if stage == "release":
                prior, source = "grip", "blind"
            elif stage == "balance":
                prior, source = "guide", "post"
            elif stage == "steady":
                prior, source = "surface", "slow"
            elif stage == "ready":
                prior, source = "catch", "holdout"
            elif stage == "plant":
                prior, source = "power", "recheck"
            check(meta["policies"], [policies[prior], policies[stage]], path)
            check(
                file_sha256(root / stage / source / "pairs.jsonl"),
                meta["pairs_sha256"],
                path,
            )
        if path == "surface/section":
            check(meta["prior_sha256"], policies["balance"], "original fingertip actor")
            check(
                meta["matched_sha256"],
                file_sha256(root / "surface/matched/pairs.jsonl"),
                path,
            )
            check(
                meta["post_sha256"],
                file_sha256(root / "balance/post/pairs.jsonl"),
                path,
            )
        if "points_sha256" in meta:
            check(
                file_sha256(root / stage / "points/points.csv"),
                meta["points_sha256"],
                path,
            )
            check(
                file_sha256(root / stage / "arena/replays.npz"),
                meta["recording_sha256"],
                path,
            )
        starts = [c["start_frame"] for c in meta["chapters"]] + [meta["frames"]]
        marks = []
        for i, delta, text in chapters:
            if not 0 <= delta < starts[i + 1] - starts[i]:
                raise ValueError(f"Invalid chapter for {path}")
            marks.append([starts[i] + delta, text])
        yield dict(
            path=path,
            title=title,
            note=note,
            fps=meta["fps"],
            frames=meta["frames"],
            marks=marks,
        )


def history(folder):
    earlier = parents(folder)
    if folder.name == "power":
        earlier = [folder.parent / "arms/train"]
    if folder.name == "catch":
        settle = folder.parent / "settle"
        earlier = [*parents(settle), settle / "train", *earlier]
    snapshots = chain(folder / "train", earlier)
    log = read(folder / "progress/progress.json")
    check(
        log["training_sha256"], file_sha256(folder / "train/run.json"), "training log"
    )
    check(
        log.get("earlier_sha256", []),
        [file_sha256(p / "run.json") for p in earlier],
        "earlier logs",
    )
    entries = log["snapshots"]
    links, focus, wrist, feet = {}, {}, {}, {}
    if folder.name == "plant":
        film = read(folder / "feet/run.json")
        for i, (snap, t) in enumerate(zip(snapshots, film["training"], strict=True)):
            check(
                (t["index"], t["updates"], t["checkpoint_sha256"]),
                (i, snap.updates, snap.digest),
                "stance history",
            )
            feet[i] = dict(
                sample=t["sample"],
                tick=t["tick"],
                right=t["right_n"],
                minimum=t["minimum_n"],
            )
        for c in film["chapters"]:
            if c["event"] != c["last"]:
                continue
            i = c["snapshot"] or 0
            check(c["index"], feet[i]["sample"], "stance case")
            check(c["event"], feet[i]["tick"], "stance tick")
            if i:
                check(c["updates"], snapshots[i].updates, "stance step")
            links[i] = dict(feet=c["start_frame"] + c["event"] - c["first"])
    for name in ("progress", "film"):
        if name == "film" and folder.name in ("aimed", "power", "plant"):
            continue
        if name == "progress" and not (folder / name / "run.json").is_file():
            continue
        film = read(folder / name / "run.json")
        for c in film["chapters"]:
            if name == "progress":
                index = c["index"]
                check(c["sha256"], snapshots[index].digest, name)
            elif c["name"] == "wrist":
                index = c["snapshot"]
                trace = film["training"][index]
                check(c["checkpoint_sha256"], snapshots[index].digest, name)
                check(trace["sha256"], snapshots[index].digest, "wrist trace")
                check(trace["updates"], snapshots[index].updates, "wrist updates")
                check(trace["tick"], c["last"], "peak tick")
                wrist[index] = dict(
                    peak=trace["peak_nm"],
                    sample=film["index"],
                    offset=c["last"] - c["first"],
                    clipped=trace["clipped_ms"],
                )
            elif c["name"] in ("push", "guide_load") and c.get("snapshot") is not None:
                index = c["snapshot"]
                check(c["checkpoint_sha256"], snapshots[index].digest, name)
            else:
                continue
            links.setdefault(index, {})[name] = c["start_frame"]
            if c.get("measurement"):
                focus[index] = c["measurement"]
    for i, (s, row) in enumerate(zip(snapshots, entries, strict=True)):
        check(
            (row["index"], row["checkpoint_sha256"], row["stage"], row["updates"]),
            (i, s.digest, s.stage, s.updates),
            "training history",
        )
        yield dict(
            index=i,
            file=s.file.relative_to(folder.parent).as_posix(),
            label=STAGES[s.stage],
            step=s.updates,
            links=links.get(i, {}),
            focus=focus.get(i),
            wrist=wrist.get(i),
            feet=feet.get(i),
            valid=row["summary"]["valid_swishes"],
            made=row["summary"]["made"],
            peak=row["digits"]["right_peak_digit_n"]["max"],
            both=row["digits"]["last_60_pair_ms"]["min"],
            radial=row["summary"]["mean_radial_cm"],
        )


def pairs(folder, policies, previous="final", current="grip"):
    report = read(folder / "summary.json")
    log = folder / "pairs.jsonl"
    check(file_sha256(log), report["pairs_sha256"], "pair log")
    rows = []
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            case = json.loads(line)
            values = [case["trial"]["spot"]["distance"]]
            for key in ("previous", "current"):
                digits = case["digits"][key]
                score = case[key]
                values.extend(
                    (
                        int(score["swish"] and score["motion_valid"]),
                        digits["right_peak_digit_n"],
                        digits["last_60_pair_ms"],
                        score["radial_cm"],
                    )
                )
            values.extend(case[k]["foot_min_n"] for k in ("previous", "current"))
            if "hand_mesh" in case:
                for key in ("previous", "current"):
                    hands = case["hand_mesh"][key].values()
                    values.extend(
                        [
                            sum(s["positive_gap_steps"] for s in hands),
                            sum(s["loaded_steps"] for s in hands),
                        ]
                    )
                if current in ("wrist", "aimed", "power"):
                    values.extend(
                        case[key]["peak_demand_fraction"]
                        for key in ("previous", "current")
                    )
            if current == "power" and "reduced" in folder.name:
                check(len(values), 11, "effort columns")
                check(
                    case["trial"]["dynamics"]["torque_scale"], 0.9, "arm effort limit"
                )
                values.extend(
                    int(case[k]["longest_saturation_ms"] > 0)
                    for k in ("previous", "current")
                )
            rows.append(values)
    check(len(rows), report["trials"], "trial count")
    for key, name, start in (("previous", previous, 1), ("current", current, 5)):
        summary = report[key]
        check(summary["policy_sha256"], policies[name], "paired policy")
        if current == "power" and "reduced" in folder.name:
            col = 11 if key == "previous" else 12
            check(
                sum(r[col] for r in rows),
                summary["shots_with_saturation"],
                "saturation count",
            )
        check(
            sum(row[start] for row in rows), summary["valid_swishes"], "valid swishes"
        )
        for j, metric in enumerate(
            ("right_peak_digit_n", "last_60_pair_ms"), start=start + 1
        ):
            values = [row[j] for row in rows]
            stats = summary["digits"][metric]
            if not math.isclose(sum(values) / len(values), stats["mean"], abs_tol=1e-8):
                raise ValueError("Mean digit measurement disagrees with trial log")
            check((min(values), max(values)), (stats["min"], stats["max"]), metric)
    return rows


def archive(root, kind):
    (package,) = root.glob(f"EmbodiedForge-G1-{kind}-*.zip")
    digest, name = package.with_suffix(".zip.sha256").read_text().strip().split()
    check((digest, name), (file_sha256(package), package.name), "offline archive")
    return name


def contact_comparison(root, policies, *, patches=False):
    folder = root / ("power/patches" if patches else "steady/geometry")
    source = read(folder / "summary.json")
    for logs in source["sources"].values():
        for key, digest in logs.items():
            check(file_sha256(root / key / "pairs.jsonl"), digest, key)
    group = dict(
        pairs=pairs(folder, policies, "balance", "power" if patches else "steady")
    )
    attach_phases(group, root, policies, "power" if patches else "surface", "matched")
    if patches:
        path = "balance/phases-padmatch.json"
        original = read(root / path)
        check(original["policy_sha256"], policies["balance"], "original hand")
        check(
            original["pairs_sha256"],
            file_sha256(root / "balance/padmatch/pairs.jsonl"),
            "original trials",
        )
        group.update(
            priorRays=ray_totals(root, original, "balance", "padmatch"),
            priorRayFile=path,
        )
    return group


def ray_totals(root, measured, stage, sample):
    expected = read(root / stage / sample / "summary.json")["current"]["hand_mesh"]
    stats = measured["patch_rays"]
    for side in ("left", "right"):
        check(
            {k: v["samples"] for k, v in stats[side].items()},
            expected[side]["patch_steps"],
            "finger counts",
        )
    return {
        key: sum(v[key] for hand in stats.values() for v in hand.values())
        for key in ("samples", "positive")
    }


def attach_phases(group, root, policies, stage, sample):
    path = f"{stage}/phases-{sample}.json"
    measured = read(root / path)
    check(measured["policy_sha256"], policies[stage], "phase actor")
    check(
        measured["pairs_sha256"],
        file_sha256(root / stage / sample / "pairs.jsonl"),
        "measured contacts",
    )
    check(measured["trials"], len(group["pairs"]), "phase trial count")
    for column, name in ((13, "positive_gap_steps"), (14, "loaded_steps")):
        count = sum(d[name] for d in measured["phases"].values())
        check(sum(row[column] for row in group["pairs"]), count, name)
    group.update(phases=measured["phases"], phaseFile=path)
    if "patch_rays" in measured:
        group["rays"] = ray_totals(root, measured, stage, sample)
    if "start" in measured:
        start = measured["start"]
        for field in ("shots_clear_at_reset", "shots_unloaded_at_reset"):
            check(start[field], measured["trials"], "free start")
        group["start"] = start


def verify_opening(root, policies):
    """Check shared trial inputs and measured outputs across all hand refinements."""
    approach = root / "settle/approach"
    report = read(approach / "summary.json")
    path = approach / "captures.jsonl"
    check(report["captures_sha256"], file_sha256(path), "approach records")
    for tag, name in (("held", "steady"), ("raised", "steady"), ("opened", "opening")):
        check(report[tag]["policy_sha256"], policies[name], tag)
    with ExitStack() as stack:

        def stream(path):
            return stack.enter_context(path.open(encoding="utf-8"))

        streams = [stream(path)]
        for name in ("settle", "catch", "ready"):
            paired = root / name / "matched"
            info = read(paired / "summary.json")
            for field in ("trials", "seed", "mujoco", "court"):
                check(info[field], report[field], name)
            log = paired / "pairs.jsonl"
            check(info["pairs_sha256"], file_sha256(log), name)
            check(info["current"]["policy_sha256"], policies[name], name)
            streams.append(stream(log))
        count = 0
        for batch in zip(*streams, strict=True):
            capture, *links = map(json.loads, batch)
            opened = capture["opened"]
            before = {
                **opened["metrics"],
                "stream_max_state_error": opened["stream_max_state_error"],
            }
            for link in links:
                check(link["trial"], capture["trial"], "paired inputs")
                check(link["previous"], before, "paired initial shot")
                before = link["current"]
            count += 1
        check(count, report["trials"], "matched trials")
    return report["opened"]["start"]


def build(root):
    stages = ["arc", "final", "push", "grip"]
    views = ["grip/inspect", "push/inspect", "grip/support"]
    for name, key in (
        ("release", "fingers"),
        ("guide", "film"),
        ("balance", "feet"),
        ("surface", "film"),
        ("steady", "feet"),
    ):
        if not (root / name / key / "run.json").is_file():
            break
        views.append(
            name + ("/support" if name in ("balance", "steady") else "/inspect")
        )
        stages.append(name)
    if "steady" in stages and (root / "ready/feet/run.json").is_file():
        stages.extend(("settle", "catch", "ready"))
        views.append("ready/inspect")
        if (root / "wrist/film/run.json").is_file():
            stages.append("wrist")
            if (root / "aimed/progress/run.json").is_file():
                stages.append("aimed")
                if (root / "power/effort/run.json").is_file():
                    stages.extend(("arms", "power"))
                    views.append("power/inspect")
                    if (root / "plant/feet/run.json").exists():
                        stages.append("plant")
                        views.append("plant/support")
    policies = actors(root, stages)
    for view in views:
        info = read(root / view / "run.json")
        check(file_sha256(root / view / "index.html"), info["sha256"], view)
    name = archive(root, "Grip")
    for link in ("grip/offline.md", "grip/latency.json", "grip/points/summary.json"):
        if not (root / link).is_file():
            raise FileNotFoundError(link)
    data = dict(
        films=list(films(root, policies)),
        history=list(history(root / "push")),
        pairs=pairs(root / "grip/holdout", policies),
        policy=policies["grip"],
        package=name,
    )
    for name, previous, report in (
        ("release", "grip", "blind"),
        ("guide", "release", "blind"),
        ("balance", "guide", "post"),
        ("surface", "transfer", "blind"),
        ("steady", "surface", "holdout"),
        ("settle", "opening", "matched"),
        ("catch", "settle", "matched"),
        ("ready", "catch", "holdout"),
        ("wrist", "ready", "holdout"),
        ("aimed", "wrist", "holdout"),
        ("power", "aimed", "holdout"),
        ("plant", "power", "holdout"),
    ):
        if name not in stages:
            continue
        data[name] = dict(
            pairs=pairs(root / name / report, policies, previous, name),
            policy=policies[name],
            latency=(root / name / "latency.json").is_file(),
        )
        if name in ("surface", "steady", "ready", "wrist", "aimed", "power", "plant"):
            attach_phases(data[name], root, policies, name, report)
        if name not in ("balance", "steady", "settle", "ready"):
            data[name]["history"] = list(history(root / name))
        if any(root.glob(f"EmbodiedForge-G1-{name.title()}-*.zip")):
            data[name]["package"] = archive(root, name.title())
            if not (root / name / "offline.md").is_file():
                raise FileNotFoundError(root / name / "offline.md")
    if "steady" in stages:
        data["geometry"] = contact_comparison(root, policies)
    if "ready" in stages:
        data["settle"]["start"] = verify_opening(root, policies)
    for stage, previous in (("steady", "surface"), ("ready", "catch")):
        if stage not in stages:
            continue
        for mode in ("slow", "fast"):
            folder = root / stage / mode
            scores = pairs(folder, policies, previous, stage)
            description = read(folder / "summary.json")
            check(description["response"], mode, "response")
            check(description["stance"]["verified"], len(scores), "post-release check")
            key = mode if stage == "steady" else "ready_" + mode
            data[key] = dict(pairs=scores)
    if "power" in stages:
        if (root / "power/section/run.json").exists():
            data["power_patches"] = contact_comparison(root, policies, patches=True)
        for name, mode in (
            ("reduced", None),
            ("reduced-fast", "fast"),
            ("reduced-slow", "slow"),
            ("blind", None),
        ):
            folder = root / "power" / name
            report = read(folder / "summary.json")
            check(report["response"], mode, "drive response")
            if name.startswith("reduced"):
                check(report["torque_scale"], 0.9, "reduced arm limits")
            data["power_" + (mode or name)] = dict(
                pairs=pairs(folder, policies, "aimed", "power")
            )
    if "plant" in stages:
        for test in ("recheck", "holdout", "fast", "slow", "reduced"):
            folder = root / "plant" / test
            info = read(folder / "summary.json")
            check(
                info["stance"]["verified"],
                info["trials"],
                "verified post-release controls",
            )
            if test in ("fast", "slow", "reduced"):
                check(info["torque_scale"], 0.9, "arm torque limit")
            if test in ("fast", "slow"):
                check(info["response"], test, "response")
            key = "plant" if test == "holdout" else "plant_" + test
            if key != "plant":
                data[key] = dict(pairs=pairs(folder, policies, "power", "plant"))
            data[key]["stance"] = info["stance"]
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    template = Path(__file__).with_name("g1_training.html").read_text(encoding="utf-8")
    check(template.count("__G1_DATA__"), 1, "page data slot")
    page = template.replace("__G1_DATA__", payload.replace("<", r"\u003c"))
    (root / "index.html").write_text(page, encoding="utf-8")
    return len(data["films"]), len(data["history"]), len(data["pairs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(build(parser.parse_args().root))
