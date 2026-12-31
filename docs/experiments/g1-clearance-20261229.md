# G1 投篮的腕壳避让与指尖承力

[篮球入口](../basketball.md) · [前一版的双脚支撑](g1-balance-20261229.md) · [默认控制器离线说明](g1-finger-offline.md)

## 从哪里看

以仓库中的 `runs/g1-contact-20261227/finger_contact/` 为起点。页面直接读取相邻录像，不需要服务器。

| 文件 | 用途 |
| --- | --- |
| `margin/review.html` | 并排观察主版 D17 和提前避让版 D18。选章节停在关键帧，左右键跳过重复定格。点曲线或拖动滑块查看实测值 |
| `margin/learning/replay.mp4` | 34.60 秒，1920 × 1080，50 帧每秒，静音。训练段对照同一窗口更新前后，其余段对照两个冻结控制器 |
| `clearance/review.html` | D17 的 47.36 秒训练过程、10 张剖面、29 条早期验证预警及受力曲线 |
| `clearance/deploy/`、`margin/deploy/` | 各自独立的四个 ONNX 图、场景、清单及收臂表，必须成套使用 |
| `clearance/fixed6/` | 主版固定 6 ms 指令延迟试验，含分组、原始测量、实体篮圈复测与本机计时 |

建议先看并排录像。**7.50 秒**右腕壳最小间距从 −0.095 mm 变为 +0.087 mm。**11.90 秒**左腕护罩的峰值力从 2.416 N 降到零，可见外壳仍最多重叠 0.108 mm。**16.30 秒**显示另一球两版均发生腕部接触。**25.10 秒**六指法向力之和仍超过 37 N，右食指却从 0.103 N 降到 0.092 N。**29.50 秒**是新增的擦圈案例。镜头只选择了部分案例，不能用视频内的比例估算总体表现。

## 如何判断虚抓

仿真使用 G1 的固定橡胶手型。对每个承力指尖，分别核对可见网格、分段碰撞体和接触法向力。剖面沿碰撞体法线取局部距离。腕壳曲线搜索整块腕壳到球面的最近点。负号表示几何重叠，正号表示分离。软接触允许小幅压入。护罩没有承力时，外壳仍可能穿过球面。

主版实测如下。每个承力采样对应某一物理步上的一个指尖，同一球有多个采样。

| 回放组 | 球数 | 承力指尖采样 | 外观有正间隙 | 碰撞体有正间隙 | 外观最大压入 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 个标准站位 × 两个步长 | 32 | 111,415 | 0 | 0 | 1.180 mm |
| 训练及开发中选出的极端条件 | 21 | 76,958 | 0 | 0 | 1.462 mm |
| 早期验证预警及极端条件 | 39 | 159,302 | 0 | 0 | 1.496 mm |

合计 347,675 个承力指尖采样。标准站位中右掌最近约 5.40 mm，右拇指约 5.09 mm。左掌与左拇指最近为 5.45 和 5.22 mm。主要靠两手指尖托球，尚无独立指关节控制。D17、D18 在这 32 次标准回放的初态、逐步状态和指令摘要一致。未据此推断其他扰动下的指尖间距。

六指检查在扣除指令延迟后的 60 至 330 ms 之间，寻找连续 150 ms，要求每个物理步上两手食指、中指和无名指的法向力都严格高于 0.1 N。右手双指检查从抬球到推球末段，逐步检测食指和中指，包括动作交接。报告的 `index_n`、`middle_n` 分别按手指名称取最低值。物理场景按中指、食指、无名指存放，计算时须重排到传感器顺序。已校正本轮三个版本的球场记录，并用逐指载荷不相等的测试和轨迹回放核对。取两指最小值的判定和录像不受原有字段顺序影响。

## 训练与推理

使用 MuJoCo 的接触动力学、局部导数和动作轨迹梯度优化控制器。只用训练分区的窗口求更新。部署由编码器历史和目标驱动，无需运行反向传播或传入真实队列长度。未引入 DexSim 依赖。以下结果只覆盖 MuJoCo 仿真，未在实机标定或部署。

- D17 在 D16 的收臂、站稳策略上加入两阶段腕部间距预测、六指托球反馈、右手负载修正、左手卸力和出手瞄准校准。最早两次决策使用 30 和 45 个编码器窗口均值。后续抬球和出手分别使用 120 和 195 个均值。各阶段只读当时已经采到的角度。D17 的托球训练案例中，六指连续承力从 17.5 ms 增至 156.5 ms。
- D18 根据 D17 验证中暴露的腕壳问题，在两个预测阶段增加 0.90 mm 避让阈值。这是预测反馈参数，不是扩张手模。使用 51 个训练窗口做 4 次 APG 更新，训练窗口内最高电机需求由 102.196% 降至 99.287%。两个物理步长共 4 项方向导数检查，最大相对误差 1.17 × 10⁻⁶。只在接触集合稳定的局部比较中心差分。
- D17 从保存的阶段记录重建，D18 从训练窗口重跑。二者均核对了检查点和部署文件的 SHA-256。D17 的多阶段复训入口保留，本轮没有再将整条长训练从头重复一遍。D18 的历史、输入和复训核对分别见 `history/`、`inputs/` 和 `reproduction/training.json`。

控制指令每 2 ms 一次。D17 和 D18 分别由 `--variant clearance` 和 `--variant margin` 显式选择，物理步长 1 ms 用 `--substeps 2`，0.5 ms 用 `--substeps 4`。保留 2 ms 的 `arm_return` 路径。各步长独立积分与测量，没有用视频插帧代替物理子步。

## 验证结果

常规球场使用实体篮圈和篮板，不含球网。每个控制器均复测 1,600 个扰动初态和两种步长，含 1.9 秒动作和 2.7 秒末姿保持。D17、D18 均为 3,200 次空心命中且最终站稳，电机饱和次数为零。平均过圈径向误差分别为 8.129 和 8.125 mm。另有 32 次标准站位回放，两版均空心。压力筛查采用更极端的配置、不同的观测窗口和自由飞行估计，统计需分开看。

| 样本和控制器 | 轨迹数 | 腕壳重叠 | 护罩承力 | 六指不足 | 双指不足 | 电机超限 | 弧线风险 | 任一预警 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 早期验证 D16 | 14,336 | 451 | 235 | 13 | 3 | 48 | 7 | 520 |
| 早期验证 D17 | 14,336 | 18 | 7 | 7 | 2 | 1 | 2 | 29 |
| 同批诊断 D18 | 14,336 | 10 | 4 | 7 | 2 | 1 | 1 | 20 |
| 独立复测 D17 | 7,168 | 6 | 0 | 2 | 0 | 0 | 1 | 9 |
| 独立复测 D18 | 7,168 | 2 | 0 | 3 | 0 | 0 | 1 | 6 |

每个配置 28 次复位、两个物理步长。末列对同一轨迹的 11 项检查去重，两种步长分别计数。早期验证的 256 个配置在 D17 冻结后测试，之后参与了 D18 的设计。独立复测使用另 128 个配置，两个版本冻结之后才跑。D18 在独立复测中消除了 5 条原有预警，又增加 2 条。默认路径未更改。

D17 的 29 条预警经实体篮圈回放全部命中，27 条空心。最深腕壳重叠 0.304 mm，最长连续重叠 90 ms，两者来自不同轨迹。D18 同批的 20 条和独立复测的 6 条共 26 条预警全部命中，24 条空心。是否进球不能单独判断持球动作可靠。

训练和开发合计 56,560 条，两版均没有触发这 11 项检查。D17 重新仿真全部样本。D18 在训练开发和早期验证上分别有 5,076 和 2,475 条需要从复位重算。其余轨迹用相同场景和收臂表，逐级验证四个 ONNX 输出逐元素相等后复用 D17 的结果。独立复测完整重跑。D17 的最小腕壳间距为 0.015 mm，最高需求 99.986%，仍接近边界。D18 的最高需求 99.728%，平均自由飞行误差从 3.178 增至 3.316 mm。

## 指令延迟

三组配置无交集。固定延迟实验在运行前写入 `clearance/fixed6/plan.json`，最后一组为另外留出的 128 个配置。只改变仿真中执行指令的时刻，保留物理参数、目标和原始批次中的编码器噪声。

| D17 条件 | 原队列 0–20 ms | 上限 8 ms | 固定 6 ms |
| --- | ---: | ---: | ---: |
| 早期验证 14,336 条 | 29 | 2 | 3 |
| 独立复测 7,168 条 | 9 | 0 | 0 |
| 另留的 7,168 条 | 21 | 未测 | 1 |

D18 在前两组设 8 ms 上限也分别为 2 和 0 条。两版都保留了零延迟时右腕俯仰需求超限的一球，并在另一球新增六指承力不足。上限只截短较长的队列，固定延迟还会推迟较短队列的指令。

主版固定 6 ms 时，在 28,672 条轨迹中未观察到腕壳重叠或护罩承力。原有 59 条预警消失，新增 4 条，均在 0.5 ms 步长。两球六指连续承力分别只有 148 和 85.5 ms，一球由空心变擦圈，另一球右食指最小力 0.0967 N。4 球均实际命中。最后一球把队列逐个设为 0 至 10 条指令，0.5 ms 步长下仅 6 和 8 ms 出现双指不足，累计分别为 1.5 和 5.5 ms，1 ms 步长未复现。`fixed6/court/reserve/run.json` 给出整个复测过程。该结果不代表真实通信可以满足 6 ms。

## 本机时序

每次测量都先预热，并比较单工作线程异步 ONNX 和同步推理。每行含 16 个站位 × 两个步长，共 128 次推理与 30,400 次写入。所有推理均早于首次使用时间，逐步状态和指令相同。下表的写入用时从计划时刻算起，含主机唤醒延迟，末姿保持段单独验证，没有按墙钟等待。

| 控制器和模拟延迟 | 最小推理余量 | 写入超过 2 ms | 最慢写入 |
| --- | ---: | ---: | ---: |
| D17，8 ms | 9.398 ms | 29 | 3.935 ms |
| D18，8 ms | 8.570 ms | 171 | 4.601 ms |
| D17，6 ms | 9.552 ms | 178 | 4.560 ms |

不同时间的主机负载不同，不能据此比较策略速度，也没有硬实时保证。

## 复现和离线部署

以下命令在仓库根目录和具备 G1 场景资源的 Python 环境中运行。本次实际使用 MuJoCo 3.11.0、ONNX Runtime 1.24.4、NumPy 2.5.2。训练还需要 PyTorch 和仓库训练依赖。录像需要 EGL、FFmpeg 和中文字体。命令使用独立输出目录，不覆盖冻结版本。

```bash
export PYTHONPATH="$PWD/src:$PWD/benchmarks:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
F=runs/g1-contact-20261227/finger_contact
C="$F/clearance"
M="$F/margin"
O=$(mktemp -d)
for variant in clearance margin
do
  for f in 2 4
  do
    python benchmarks/evaluate_g1_fine_contact.py "$F" "$O/$variant-$f" --variant "$variant" --substeps "$f"
    python examples/g1_paced.py --bundle "$F/$variant/deploy" --court original --spot all --substeps "$f" --delay-ticks 4 > "$O/pace-$variant-$f.json"
  done
done
python benchmarks/fit_g1_fine_grip.py "$F" "$O/rebuilt" --rebuild
python benchmarks/fit_g1_fine_margin.py "$F" "$O/refit" --workers 1
python benchmarks/compare_g1_fine_balance.py "$M" "$C" "$O/matched"
python benchmarks/compare_g1_fine_grip.py "$C" "$F/balance" "$C/pressure/balance" "$C/pressure/validation" "$O/early"
python benchmarks/compare_g1_fine_margin.py "$F" "$M" "$O/new" --compare "$M/pressure/fresh" --study fresh
```

完整复训 D17 使用 `python benchmarks/fit_g1_fine_grip.py "$F" "$O/train" --cache "$O/grids" --workers 1`。这会生成中间扫描，耗时和存储高于从历史重建。若要复算训练开发和验证轨迹，使用 `g1_fine_grip_cases.py` 的 `--study development` 或 `--study validation`。归档保留得分及原始扫描清单。重新检查出手状态或使用 `--reuse` 需要重新生成完整 `launch.npy`。

```bash
python benchmarks/g1_fine_grip_cases.py "$F" "$C" "$O/scan" --study validation --workers 1
python benchmarks/audit_g1_fine_grip_surface.py "$C" "$O/mesh" --study validation --scan "$O/scan"
python benchmarks/compare_g1_fine_margin.py "$F" "$M" "$O/changed" --study validation --reuse "$O/scan" --workers 1
python benchmarks/compare_g1_grip_latency.py "$C" "$O/reserve" --study reserve --fixed-ticks 3 --workers 1
python benchmarks/audit_g1_queue_sweep.py "$C" "$O/reserve" "$O/sweep"
python benchmarks/record_g1_fine_margin.py "$F" "$M" "$O/record"
MUJOCO_GL=egl python benchmarks/render_g1_fine_margin.py "$O/record" "$O/film"
python benchmarks/g1_margin_review.py "$M" "$M/verify-player.html"
cmp "$M/verify-player.html" "$M/review.html"
```

新生成的播放器必须和 `learning/` 同级，输出文件名不能已存在。另两组固定延迟复验将 `--study` 设为 `validation` 或 `fresh`。去掉 `--fixed-ticks 3` 可重测 8 ms 上限。完整站稳回放使用 `audit_g1_fine_balance.py`，分别选择 `nominal`、`comparison`、`fresh`、`independent`、`blind`。常规球场的 `fresh` 与队列试验的同名分组是两套不同的抽样，不能混用。
