# G1 多种投篮方式离线仿真

在 Linux x86-64、CPython 3.12、glibc 2.28 或更新版本下，解压后进入包含 `SHA256SUMS` 的目录。需要 Python 的 venv 和 pip。包内有 D21 仿真模型、出手修正、可选保护策略和离线依赖。运行时不连接机器人。手指姿态固定，掌面仍有间隙。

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
