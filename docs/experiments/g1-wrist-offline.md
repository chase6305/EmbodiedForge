# G1 腕壳避球与逐指承力回放

解压完整目录，用支持 H.264 的浏览器打开 `index.html`。页面从本地读取录像与报告，播放无需 Python 环境。原始视频在 `training/replay.mp4`。

## 先看三个细节

- 选择“外壳优化”。切换训练保存点，对照腕壳网格、保护体与球的距离。正值表示分离，负值表示几何重叠。保护体法向力为零时，可见网格仍有可能穿入篮球。
- 选择“压力留出”。对照两版在同一初始条件下的右腕接触，再看“指尖受力”。选右手食指并逐步拖动，检查食指从悬空到接触再到离球的过程。画面标出整指的力，下方读数只取指尖。中指仍然承力时，食指可以短暂悬空。
- 选择“过圈”。过圈余量采用球场实测轨迹。训练保存点、开发组、留出组和标准点位对应不同样本。视频按每秒 50 帧编码，包括定格和慢放。侧栏的毫秒值是物理时间。

## 读取记录

| 文件 | 能核对的内容 |
| --- | --- |
| `reports/frozen.json`、`deploy/manifest.json` | 评估前锁定的权重、场景、输入约定与三个接球计算图 |
| `reports/staged/run.json`、`reports/staged/wave.npy` | APG 保存点、方向导数检查和最终手臂关节修正 |
| `reports/geometry.json`、`reports/previous.json` | 橡胶手碰撞体拟合与上一版控制器的标识 |
| `reports/development/` | 压力集之外的针对性开发样本和逐球预测 |
| `reports/validation/`、`reports/stress_validation/` | `scores.npy` 保存配对仿真数据，`run.json` 的 `arena` 单独汇总完整球场抽查 |
| `points/points.csv`、`points/summary.json` | 逐接触点的承力部位、法向力、手部最小间隙与接触点到可见手部表面的距离 |
| `reports/shots.json`、`reports/hands.csv` | 16 个标准站位的逐球记录和每 2 毫秒的手部法向力 |
| `arena/summary.json`、`arena/replays.npz` | 标准球场回放的统计与完整状态 |
| `pickup-graphs.json` | 同一命令流的逐步一致性和控制端耗时 |

`scores.npy` 的双列按原版、新版排列。`active` 标识腕部修正是否触发。球离手后外推的过圈余量属于预测，不能直接当作完整球场命中率。CSV 中 `_tip_n` 结尾的列已包含在对应的整指力中。承力阈值为 0.1 牛，未达到阈值的接触仍保留原始读数。

## 离线复测

需要 Linux x86_64、CPython 3.12、venv、pip 和兼容的系统动态库。在解压后包含 `SHA256SUMS` 的目录中运行。复测使用随包提供的 CPU 运行时。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r pin-runtime.txt wheels/embodiedforge-*.whl
.venv/bin/python -m pip check
.venv/bin/python -I g1_cupped.py . --spot all --sliding --hand-csv replay.csv > replay.json
.venv/bin/python -I -m embodiedforge basketball audit --bundle deploy --evaluation arena
```

再试右肘位的 20 毫秒电机延迟，并单独测量推理耗时。每次输出 CSV 使用新的文件名。

```bash
.venv/bin/python -I g1_cupped.py . --spot R-Elbow --delay-ticks 10 --mass 0.63 --friction 0.75 --hand-csv delayed.csv > delayed.json
.venv/bin/python -I profile_g1.py --bundle deploy --court arena --repeats 1 --motor-delay 10
```

控制器按第 36、52、132、212 步的关节历史作出决策，对应指令从第 44、60、140、220 步开始生效，再叠加设定的电机延迟。控制周期为 2 毫秒，耗时随设备和负载变化。区分单次控制计算与包含物理仿真的整步时间。

本包仅用于 MuJoCo 仿真。G1 有 29 个驱动关节，橡胶手固定在腕部。手指无法独立弯曲，接触参数未经实物标定。包内不连接真实机器人。
