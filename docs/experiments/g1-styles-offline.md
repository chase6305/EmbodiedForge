# G1 多种投篮方式离线仿真

在 Linux x86-64、CPython 3.12、glibc 2.28 或更新版本下，解压后进入包含 `SHA256SUMS` 的目录。需要 Python 的 venv 和 pip。包内有 D21 仿真模型、出手修正、可选保护策略和离线依赖。运行时不连接机器人。默认动作的手指姿态固定，掌面仍有间隙。

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r pin-runtime.txt
.venv/bin/python -m pip check
unset PYTHONPATH EMBODIEDFORGE_G1_XML
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python audit_g1_shot_styles.py deploy left-high --grid models/high.npz --left --net --clocks 4 --queues 0
.venv/bin/python audit_g1_shot_styles.py deploy right-spin --grid models/spin.npz --guard models/spin-guard.npz --net --clocks 2 --queues 3
.venv/bin/python audit_g1_bank.py deploy bank
```

输出目录必须是新路径。每个目录都有逐球记录 `shots.jsonl` 和哈希清单 `run.json`。省略 `--grid` 和 `--guard` 使用标准动作。低弧线用 `models/direct.npz`。打板按站位选择左右手，`bank_made` 和 `bank_made_2400ms` 分别记录 1.9 秒和 2.4 秒判定。

可选的 `--guard` 必须和 `--grid` 配对。它可能退回标准动作，查看 `shot.fallback` 确认是否切换，此时 `requested_shot` 为相同工况下原请求的结果。仍可能发生饱和或足底短暂失载。用以下命令对照 500 Hz 同步和异步推理，主机调度延迟会影响结果。

```bash
.venv/bin/python g1_paced.py --bundle deploy --spot Free-Throw --grid models/direct.npz --substeps 2 --delay-ticks 3
.venv/bin/python g1_paced.py --bundle deploy --bank --spot R-Elbow --substeps 2
```

基础动作与运行环境见包内 `D21.md`。许可证及资源声明见 `notices`。视频和训练代码另行提供。

## 复查低弧线右脚失载

以下可选实验固定左手问题站位，比较原版与两种减幅方案。24 组编码器噪声分别在 1 和 0.5 毫秒步长下运行。生成的实验模型只能单独使用，不能搭配原版保护文件。

```bash
.venv/bin/python audit_g1_stance.py deploy models/direct.npz stance
.venv/bin/python audit_g1_shot_styles.py deploy left-reduced --grid stance/direct65.npz --left --net --clocks 4 --queues 0
```

检查 `stance/shots.jsonl` 的 `shot.min_foot_load_n` 和 `shot.free_entry_deg`。减幅会改变入筐角。单一站位的诊断不能代表其他工况。

## 可选的双指与肩腕仿真

仅当打包时使用 `python3 benchmarks/package_g1_styles.py "$out" --wrist`，离线包内才有 `models/wrist.npz` 和 `models/queue.npz`。按前文完成离线安装后，在解压目录执行以下命令，对照 3.2 米右手高弧线投篮。第 102 号回放参与过训练，用于复现视频中的超限问题。

```bash
for mode in queue protected balance; do
  .venv/bin/python fit_g1_wrist_feedback.py deploy models models/queue.npz "$mode.jsonl" \
    --evaluate models/wrist.npz --suite fresh --index 102 --mode "$mode"
done
.venv/bin/python - <<'PY'
import json
from pathlib import Path

for mode in ("queue", "protected", "balance"):
    result = json.loads(Path(mode + ".jsonl").read_text())["r"]
    print(mode, result["made"], result["saturated_ms"], result["peak_digit_n"])
PY
```

输出依次为方案、是否命中、原 29 个电机的限幅总时长（毫秒）和单指峰值（牛顿）。`queue` 为上一版双指延迟补偿，`protected` 加入了腕部修正、触觉反馈和肩腕保护，`balance` 还加入了远距离手指分力。切到第 182 号可看左手后旋。使用 `--suite unseen --index 0` 可以运行未参与训练的工况。去掉 `--index` 会跑完整一组。此离线包仅用于仿真回放，训练所需的采样数据和 SciPy 另行准备。

新回放中的两投分别用 `--suite unseen --mode balance --index 194` 和 `--suite unseen --mode balance --index 200`。每次使用新的输出路径。以下命令复测低弧线投篮的离球后支撑，输出中的 `r.min_foot_load_n` 是两脚中最低的法向力，单位为牛顿。

```bash
for mode in balance support; do
  .venv/bin/python fit_g1_wrist_feedback.py deploy models models/queue.npz "stance-$mode.jsonl" \
    --evaluate models/wrist.npz --suite stance --index 3 --mode "$mode"
done
```

`support` 在低弧线投篮中增加一次对侧髋关节侧倾修正，在发出第 284 个控制周期的指令后生效，峰值为 6 毫弧度。回放会检查修正与球接触是否重叠。它依赖已知的固定延迟和预设离球时序。需要复测读数丢失时，可使用 `--suite sensors --mode protected --sensor recover --index 0`。读数异常仅模拟一个已标记的 40 毫秒均值丢失，以及增益、偏置和噪声扰动。所有模式均只用于 MuJoCo 仿真。

### 在本机测量指令延迟

```bash
.venv/bin/python pace_g1_wrist.py deploy models models/queue.npz models/wrist.npz clock.jsonl --index 1
.venv/bin/python pace_g1_wrist.py deploy models models/queue.npz models/wrist.npz no-net.jsonl --index 1 --no-net
```

默认带柔性球网，`--no-net` 使用原始无网场景。去掉 `--index` 可跑第一个 3.2 米工况的四种投法、左右手和两种步长。每投先执行同步参考仿真，再按主机时钟以 500 Hz 发指令，使用一个异步推理线程。程序比较手臂指令和仿真状态的校验和，逐项核对手指目标、转角和力矩。每条记录中的 `readout_ns` 包括指尖历史汇总和本周期的控制计算。`compute_overruns` 统计控制计算超过 2 毫秒的周期数。`late_commands` 还计入主机唤醒、此前物理求解和记录造成的积压。`late_through_release` 只统计截至离球的迟发指令。主机迟发不会改变模拟时间或预设队列，这项检查不能验证机器人实时性。

需要评估过网结果又想让柔性球网退出计时循环时，可以执行以下命令。

```bash
.venv/bin/python pace_g1_wrist.py deploy models models/queue.npz models/wrist.npz deferred.jsonl --defer-net --index 1
```

`--defer-net` 先按主机时钟跑无网仿真，再单独重算带网场景。只有手臂指令校验和、手指目标、离球时刻、命中、碰框和碰板结果一致，且机器人全程、球首次触网前的姿态与速度及手指角度、力矩的绝对误差不超过 10⁻⁷ 时才输出该条记录。未触网则检查整段球路。球触网后允许球路发生变化。`arena` 存放带网结果和误差，`deferred_ns` 是附加仿真耗时。该模式需要额外的离线计算，不适合依赖实时球网反力的任务。
