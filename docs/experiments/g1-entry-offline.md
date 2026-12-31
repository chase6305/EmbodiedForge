# G1 投篮和手部接触的离线复测

解压整个目录，保留相对路径。这里的控制器只用于 MuJoCo 仿真。模型有 29 个驱动关节，橡胶手固定在腕部，靠双臂、手腕和躯干调节球的位置与指力。每球从手和球分开时开始。接触参数尚未用实物标定，没有连接机器人。

## 看同一球的双手

直接打开 `contact/index.html`。视频从 `clean/replay.mp4` 读取，选择时刻、左手或右手，再点一根手指查看曲线。也可单独打开以下文件。

| 相对路径 | 观察内容 |
|---|---|
| `clean/replay.mp4` | 标准投篮、双手同步慢放、过圈和 16 个独立站位 |
| `comparison/replay.mp4` | 低弧线校准前后的同一球，以及各轮出手变化 |
| `challenge/replay.mp4` | 偏重球和驱动延迟下的篮圈间隙和推球动作 |
| `contact/contact.csv` | 同步慢放中每个手部区域的法向力、碰撞体距离和可见手模距离 |
| `reports/shots.json` | 标准站位的投篮结果、举球单指区间、双指出手与指垫滑动 |
| `reports/*.csv` | 标准站位两手各部位的完整受力记录，每球 950 步 |

接触列按当前步开始时的姿态记录。正间隙表示分离，负值表示软接触重叠，是否承力还取决于相对速度。区域内有多个接触面时，区域力相加，距离和局部力取承力最大的接触面。无载时选最近的碰撞体。手模法线被遮挡时，CSV 将该距离留空。整手最近距离不代表每一根手指贴球。

举球阶段的单指承力指一根手指的法向力大于 0.1 牛且同侧其余部位合计不超过 0.1 牛。`rise.single_intervals` 按手指分段，区间包含起点，排除终点。`_tip_n` 列是整根手指力的子集。多指相加时勿重复计算。

## 离线运行

随包提供 Linux x86_64 的 CPython 3.12 安装包。需要本地有 Python 3.12、venv、pip 及兼容 manylinux 的系统库。安装和运行都可以断网。无需训练依赖、外部网格或显卡。在解压后含 `SHA256SUMS` 的目录执行。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r pin-runtime.txt wheels/embodiedforge-*.whl
.venv/bin/python -m pip check
.venv/bin/python -I g1_cupped.py . --spot all --sliding --hand-csv replay.csv > replay.json
.venv/bin/python -I -m embodiedforge basketball audit --bundle deploy --evaluation arena
```

仅重放右肘区时用 `--spot R-Elbow`。改变球重、摩擦和电机延迟可以复查单次投篮。以下示例中的 10 步延迟对应 20 毫秒。程序会拒绝覆盖现有手部 CSV，复测时请换文件名。

```bash
.venv/bin/python -I g1_cupped.py . --spot R-Elbow --delay-ticks 10 --mass 0.63 --friction 0.75 --hand-csv delayed.csv
.venv/bin/python -I profile_g1.py --bundle deploy --court arena --repeats 1 --motor-delay 10
```

`deploy/manifest.json` 标明策略、物理场景和编码器读取约定。动作间隔 2 毫秒，第 36、132、212 步完成三次读取，反馈分别从第 44、140、220 步生效。第 36–43 步的指令已提前排队。设置电机延迟时，外部执行队列统一延后。投篮目标在复位时给定。球心、指力和滑动记录用于事后分析。

`arena` 保存标准位置的参考轨迹与部署轨迹。`audit` 比较实际 ONNX 指令、球、关节与球网状态。`profile_g1.py` 测量本机执行时间，控制时序和仿真步长都不构成硬实时保证。`reports` 内不同实验组按各自的仿真参数解读，开发边界条件与独立留出样本应分别统计。
