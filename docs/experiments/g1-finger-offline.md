# G1 投篮、指尖承力与收臂回稳

解压后用支持 H.264 的浏览器打开 `index.html`。录像、图表和三维视图均可离线查看。控制器只用于 MuJoCo 仿真，手指为固定手型。掌面和拇指有间隙，主要由指尖托球。

## 查看录像

- 默认停在 15.42 秒。左手已经卸力，右手食指与中指分别承受约 22.54 N 和 21.46 N。按方向键逐帧查看，按住 Shift 每次跳 10 帧。点“离手”查看 16.34 秒的出手。
- 点“看贴球”跳到 10.34 秒。掌面离球最近时左侧约 4.03 mm，右侧约 4.04 mm。选择手指后，点击“在三维剖面中查看”，对照碰撞体和可见手模。正间隙表示分离，负值表示仿真表面重叠。处于遮挡或没有载荷时，部分读数不适用。
- 在“右手承力 · APG”中点“右中指离球”，查看同一时刻的训练前后对比。选择“剖面量距”查看球面与指面，点击训练曲线可重放不同的更新。训练片按电机时刻标注。切到“四球复核”，第一球包含 20 ms 延迟，从起手计时，374 ms 对应训练片的 354 ms。
- 在“收臂回稳”中对照持续举臂与收回双臂。14.40 秒和 34.00 秒展示两个距离的末段。速度统计取每次投篮最后半秒内的峰值。这里的 4.6 秒包括 1.9 秒控制序列和 2.7 秒末姿保持。

## 核对数据

| 路径 | 内容 |
| --- | --- |
| `deploy/`、`frozen.json` | 最终仿真控制器、四个 ONNX 图、收臂参数和球场 |
| `arena/`、`shots/`、`all-spots/` | 标准站位的篮网球场复测、慢放和 16 球连续录像 |
| `sensors/hands.csv`、`sensors/shots.json` | 前 1.9 秒每 2 ms 的法向力，以及含延长保持的汇总。整指力包括指尖力 |
| `inspect/`、`points/`、`surface/`、`grasp/` | 三维查看器、接触点、滑动速度、掌面和拇指间隙 |
| `reports/geometry.json` | 橡胶手的接触几何检查 |
| `throw/entry/train/`、`throw/entry/deploy/` | 出手训练权重和加入收臂之前的控制器 |
| `throw/pair/`、`throw/comparison/` | 指尖训练输入、逐步权重、训练录像及四球对比 |
| `history/`、`comparison/` | 收臂训练记录、参数和举臂对照录像 |
| `throw/entry/validation/`、`paired/` | 独立扰动的接触和动作检查，以及和上一版同条件的逐项对照 |
| `validation-arena/` | 含所有未通过条件的抽样实投，逐球记录篮圈和篮网接触 |
| `settling/` | 相同起手和延迟下的站稳配对结果，局部模型不含篮圈 |
| `substeps/` | 保持控制频率不变，按 2、1 和 0.5 ms 求解的标准球场复测 |

接球时，在电机步 30 至 164 内，左右手的食指、中指与无名指需连续 150 ms 同时超过 0.1 N。推球时，右手食指和中指在步 140 至 259 均需超过 0.1 N。指尖承力、过圈、站稳与电机需求分别统计。独立扰动检查使用自由飞行预测，不能用作命中率。标准回放采用 2 ms 仿真步长。更细步长时有部分关节需求超过电机上限，详见 `substeps/run.json`。

## 离线运行

需 Linux x86_64、CPython 3.12、venv、pip 和兼容的系统运行库。进入解压后含 `SHA256SUMS` 的目录，使用新的输出文件名进行复测。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r pin-runtime.txt wheels/embodiedforge-*.whl
.venv/bin/python -m pip check
.venv/bin/python -I g1_cupped.py . --spot all --sliding --settle --hand-csv replay.csv > replay.json
.venv/bin/python -I -m embodiedforge basketball audit --bundle deploy --evaluation arena
.venv/bin/python -I g1_cupped.py . --spot R-Elbow --delay-ticks 10 --mass 0.63 --friction 0.75 --settle --hand-csv delayed.csv > delayed.json
.venv/bin/python -I profile_g1.py --bundle deploy --repeats 2 --court arena > profile.json
```

相同数值环境下可用 `cmp sensors/hands.csv replay.csv` 比较手部数据。策略分别在第 36、52、132、212 步读完编码器窗口，在第 44、60、140、220 步开始相应控制。收臂从第 386 步开始，全部指令经过同一延迟队列。耗时测量随系统负载变化，不能保证真机实时性。

## 检查控制时序

同步重放会在编码器读完时直接运行推理，最后一张图可能占用超过一个控制周期。下列命令使用单独的推理线程。主线程每 2 ms 取样并发送目标，工作线程只接收已经采完的观测。四次决策各有 8 个周期的提前量。首次需要新指令时若结果仍未就绪，仿真会抛出 `TimeoutError` 并中止这球。主机过载、暂停或调试断点都可能影响结果。

```bash
.venv/bin/python -I g1_paced.py --bundle deploy --spot all > timing.json
.venv/bin/python -I g1_paced.py --bundle deploy --spot R-Elbow --delay-ticks 10 > timing-delayed.json
```

脚本先预热，再逐球核对同步与提前计算模式的 950 条指令和包括末姿保持的 2,300 步仿真状态。只有前 1.9 秒按主机时钟运行。用 `graphs_late` 检查计算结果是否在预定生效时刻前完成，用 `scheduled_to_write.above_2ms` 检查包括操作系统唤醒在内的整周期写入超时。两者都依赖实际运行环境。
