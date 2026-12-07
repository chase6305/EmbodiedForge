# 用 Uni-SuperMimic 训练和评测 G1

在 EmbodiedForge 仓库根目录运行 `./supermimic uni`，也可以用已安装的 `embodiedforge uni-supermimic`。训练调用 Motphys 的可微世界模型、想象轨迹策略更新和 critic。评测从每个片段的第零帧开始，在物理仿真中执行策略，并保存每条动作的回报、步数和失败状态。[固定版本的 Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic/tree/25065f6e9b877fac683ecb1498e579c79edd119b)

## 准备独立 SDK

以下命令使用 Linux、Python 3.12 和 uv。训练和评测需要 G1 网格。机器上已有固定版本的 checkout 和独立环境时，在各命令中加 `--root /path/to/Uni-SuperMimic` 即可。SDK 使用 UniLab 1.6.4 和 MuJoCo 4.0.1。上游准备工具会从 URDF 重新生成 G1 MJCF。入口分别记录代码提交和实际使用的模型文件 SHA-256，续训及评测会核对训练记录中的模型哈希。

```bash
sdk=.cache/external/uni-supermimic
git clone https://github.com/Motphys/Uni-SuperMimic.git "$sdk"
git -C "$sdk" checkout 25065f6e9b877fac683ecb1498e579c79edd119b
(cd "$sdk" && uv sync --locked --python 3.12 --no-group dev)
(cd "$sdk" && .venv/bin/python tools/prepare_supermimic_assets.py --robot-only)
```

要使用上游默认的 40 条 LAFAN1 CSV，可在准备资产时去掉 `--robot-only`，随后省略训练命令中的 `--library`。UniLab 首次初始化也可能下载框架资产。LAFAN1 动作和 G1 资产沿用各自的使用条款。

## 复用已有的 G1 动作

```bash
./supermimic uni pack --motions /path/to/g1-npz --output runs/uni-library
```

输入目录内的全部 `*.npz` 按文件名排序。输入需为已经重采样到 **50 Hz** 的 G1 动作，每条至少两帧。必需字段为 `fps`、`joint_names`、`joint_pos`、`joint_vel`、`body_names`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w`。姿态使用 **wxyz**，骨盆位置、线速度、角速度均在世界系。Cuboi 路线的已转换动作符合此布局。通用 GMR 回放需先做对应的 G1 转换。

打包器按名称定位骨盆、排列 29 个关节，逐片段写入 71 列的 fp16 参考状态。训练和评测复用同一份 `library.pt`。构建时输出目录所在磁盘需要容纳临时参考数据和最终文件，约为 `总帧数 × 71 × 2 字节 × 2`。只在完整生成后发布动作库。上游紧凑格式会把原始数值量化到 fp16，跟踪时按所选帧计算刚体运动学。

## 训练、续训与评测

```bash
./supermimic uni train --library runs/uni-library/library.pt \
    --backend mjwarp --num-envs 512 --hours 5 --checkpoint-every 250 \
    --output runs/uni-five-hours

./supermimic uni train --resume runs/uni-five-hours/last.pt \
    --hours 1 --output runs/uni-continued

./supermimic uni eval --checkpoint runs/uni-continued/last.pt \
    --output runs/uni-evaluation
```

- 标准配置使用上游 MLP 网络，默认后端为 mjwarp，需要 CUDA。可指定 `--backend mujoco` 或 `motrix`。在共享机器上按可用显存设置 `--num-envs`。MuJoCo 的主机仿真线程池遵循 Linux 进程的 CPU affinity。
- `--hours` 计算本次学习循环的墙钟时间，包含 replay 预填充。到期后在下一个成功写入的检查点停止。环境准备、末尾保存和评测单独计时。定时训练默认最多每 250 步保存一次，并保留最近 3 份编号策略和可续训的 `last.pt`。`--keep-checkpoints N` 可以调整保留数量。
- `--iterations` 指累计迭代目标。与 `--hours` 同时给出时，先满足的结束条件生效。续训读取源运行的 `run_config.json`、模型和优化器，并在新目录写入结果。默认 MLP 续训时回放缓冲区会重新填充。请保留源运行记录及其中引用的动作库路径。
- `eval` 使用模型旁边的 `run_config.json` 恢复动作集和策略契约。可用 `--num-envs` 减少同时评测的环境数，仍会覆盖全部片段。每次命令需要新的 `--output` 目录。`run.json` 记录子进程最终状态，`command.log` 记录 SDK 输出，`result.json` 保存结果。训练还生成上游兼容的检查点和 `train_log.csv`。
- 验证安装可用 `./supermimic uni train --profile smoke --library runs/uni-library/library.pt --output runs/uni-smoke`。该配置默认使用 MuJoCo、8 个环境和 4 次迭代。模型的跟踪能力以逐动作评测为准。

## 策略结构与动作课程

`--actor` 和 `--curriculum` 可以独立选择。默认组合是 `mlp / standard`。对照实验可以固定动作库、后端、种子、环境数和迭代目标，每次只换其中一个选项。

| 选择 | 训练行为 |
| --- | --- |
| `--actor mlp` | 使用上游默认 MLP 策略。 |
| `--actor mlp-compact` | 将目标编码器与动作解码器的隐藏宽度从 2048/1024/512/256 减为 1024/512/256/128。潜变量仍为 32 维，世界模型和 critic 沿用原设置。 |
| `--actor joint` | 使用上游 Joint Attention 策略，以注意力融合参考帧和历史帧。标准配置使用 192 维 token、4 个头、384 维前馈层，保留当前动作库和基线学习率。 |
| `--curriculum standard` | 使用上游默认的按起始时间段采样的训练流程。 |
| `--curriculum coverage-frontier` | 部分环境从动作首帧跑考核。每轮给轮转动作留出名额，其余名额分给近期失败率最高的动作。练习环境可从失败位置前一秒到片段结尾的区间重新开始。 |
| `--curriculum exam-rewind` | 使用同样的考核分配，从最近一次全片考核失败前 0.24–2 秒抽取练习起点。通过考核后移除该片段的失误记录。 |

以 40 条动作、512 个环境为例，coverage-frontier 在第 500 次更新后启用 20 个考核环境。每 125 次更新分配 6 个轮转名额和 14 个高失败率名额，同轮动作互异。7 轮分配可覆盖整库，环境在重置时采用新分配。只有一个考核环境时，按轮次交替进行覆盖和难例练习。想象轨迹从考核环境采样的比例在 1,000 次更新内升至 25%。检查点恢复策略和优化器，新建环境会重新收集失败统计并开始新一轮覆盖。该课程在启用考核时会切换部分环境的采样策略，采集阶段使用 eager 执行。世界模型、策略和优化器更新保留上游的图优化。

轮转与难例混合分配是 EmbodiedForge 的扩展。考核环境、分片段失败率的指数移动平均、失败位置和练习起点采样沿用固定版本的上游实现。评测从所选动作库中每条动作的零帧开始。

新训练可用 `--lr-decay-iters N` 指定上游余弦学习率衰减周期。G1 默认周期为 12,000 次更新。初始学习率为 0.0004 时，第 4,000 次更新的学习率约为 0.000303。周期设为 6,000 时，同一步约为 0.000109。续训从原快照恢复周期。

`exam-rewind` 面向动作中的局部失误。比如在一条四分钟的动作第 40 秒跌倒，这一方案在第 38.00–39.76 秒开始练习。练习中途的跌倒不会覆盖全片考核记录，同一步内多次考核失败取最早的失败帧。采样窗口在片头截断，考核、常规练习和缺少失败记录时的行为沿用覆盖课程。

```bash
./supermimic uni train --actor joint --curriculum coverage-frontier \
    --library runs/uni-library/library.pt --backend mjwarp --num-envs 512 \
    --seed 0 --iterations 4000 --output runs/uni-joint-frontier
```

评测记录包含动作输入、机器人 MJCF 和环境契约的指纹。可在主环境中对两份成功评测做逐片段比较。输出会列出从失败变为完成的动作、从完成变为失败的动作，以及每条动作的归一化回报差值。两组汇总分数相近时，也能看到具体取舍。

```bash
./supermimic uni compare --baseline runs/eval-mlp --candidate runs/eval-joint \
    --output runs/compare-joint
```

## 40 条 G1 动作的对照实验

实验使用 RTX 5090 D v2 和同一份 441,140 帧的紧凑动作库。每个组合都从头训练，学习器与环境的种子均为 0。训练参数为 `--backend mjwarp --num-envs 512 --iterations 4000 --checkpoint-every 1000 --seed 0`，世界模型和策略批量均为 2048，想象轨迹长度为 32。每组都对最后一步的策略做 40 条动作的从头评测。

完整跟踪数统计到片尾仍未触发失败的动作数。平均归一化回报给每条动作相同权重，按帧加权回报给长动作更高权重。训练吞吐取最后 1,000 次迭代内各日志区间的中位数。这些结果只覆盖一个训练种子和训练库内的动作。

| 策略 | 课程 | 完整跟踪 | 平均归一化回报 | 按帧加权回报 | 训练迭代/秒 |
| --- | --- | ---: | ---: | ---: | ---: |
| MLP | `standard` | 34/40 | 0.5502 | 0.5575 | 10.60 |
| MLP | `coverage-frontier` | 29/40 | 0.5139 | 0.5286 | 10.26 |
| MLP | `exam-rewind` | 30/40 | 0.4966 | 0.5105 | 10.37 |
| Joint Attention | `standard` | 31/40 | 0.5413 | 0.5620 | 8.40 |
| Joint Attention | `coverage-frontier` | 32/40 | 0.5410 | 0.5538 | 8.23 |
| Joint Attention | `exam-rewind` | 23/40 | 0.4739 | 0.4960 | 8.23 |

标准 MLP 完成 34 条，平均归一化回报与训练吞吐均为本次最高，继续作为默认组合。标准 Joint Attention 的按帧加权回报最高，编号检查点由 78.4 MiB 减至 21.4 MiB。与标准 MLP 逐条比较，标准 Joint Attention 新完成 2 条、丢失 5 条，其中新完成的动作包括 `jumps1_subject2`。两种课程均保留为实验选项。回退课程在 MLP 上比覆盖课程多完成 1 条，在 Joint Attention 上少完成 9 条。[全部 240 条逐动作评测和对照结果](experiments/uni-supermimic-g1-20261204.json)

同一台机器以单线程、热文件缓存分别启动两个 CPU 进程。创建 40 条动作的 `MotionLib` 时，CSV 用时 4.73 秒，紧凑库用时 0.0096 秒。包含首次参考状态和目标查询的进程峰值 RSS 分别为 2.09 GiB 和 0.94 GiB。计时从机器人运动学初始化后开始，紧凑库按需计算刚体运动学。两条输入路线的预处理不同。另以同源 NPZ 验证打包结果，全部 31,320,940 个 fp16 数值、片段名称、起点和长度均与上游打包器一致。

本次实测了短墙钟预算到期存档、续训和检查点保留。五小时连续运行尚未实测。

紧凑 MLP 的两个训练种子、CPU 推理、低姿态窗口和跨参与者评测结果见[策略压缩与跨参与者验证](experiments/uni-supermimic-g1-refinement-20261204.md)。

## 精简策略文件与异库评测

`export` 从训练检查点提取实际用于评测的策略权重和输入归一化统计，写入 `policy.pt`，并附带原任务快照。SDK 可直接读取该文件做推理。继续训练请使用原运行的 `last.pt`。

```bash
./supermimic uni export --checkpoint runs/uni-trained/ckpt_004000.pt --output runs/uni-policy
./supermimic uni eval --checkpoint runs/uni-policy/policy.pt \
    --library runs/heldout-library/library.pt --output runs/uni-heldout-eval
```

评测的 `--library` 只替换本次运行的动作输入。默认评测读取训练快照中的原库。比较不同策略时应使用同一评测库，`compare` 会校验其实际指纹。MLP 的单线程 CPU 推理耗时可在 SDK 环境中用 `python benchmarks/uni_supermimic_mlp_inference.py PATH_TO_CHECKPOINT [OTHER_CHECKPOINT ...]` 测量。

导出和评测均记录 `actor_state_sha256`，覆盖实际部署的权重和归一化缓冲区。原检查点和精简文件可以具有同一个策略指纹。`compare` 在两份评测都含该字段时报告 `same_actor_state`。

评测还记录每条参考动作的总步数。结果中 `tracking.frame_fraction` 是所有已跟踪步数占全部参考步数的比例，`tracking.mean_clip_fraction` 是逐动作完成比例的平均值。即使两次运行完整通过的条数相同，`compare` 也能报告具体动作提前或延后了多少步失败。50 步对应一秒。

`eval --seed 0` 固定 Torch 和环境重置的随机种子，默认值为 0。评测同时记录实际仿真环境数，`compare` 会检查种子和环境数。GPU 接触仿真重复运行时可能产生不同的跟踪步数和回报。评估小幅差异时可重复运行同一检查点，比较失败时，报错会列出不一致的协议字段。旧记录缺少种子或环境数时可以重新评测。

排查跌倒可在 `eval` 增加 `--failure-details`。输出中的 `failure_details.per_clip` 给出每次硬终止发生的局部参考帧、重置前模拟骨盆和参考骨盆的高度与竖直朝向分量，以及超过当次阈值的项目。

要看偏差如何形成，可以使用 `--failure-history 64`。它会附带终止步及之前最多 63 步的局部帧号、参考与模拟骨盆高度、竖直朝向。50 Hz 下可回看约 1.28 秒。历史按环境行循环保存，换入下一条动作会重新计数。

核对导出的一致性时，可让源检查点和导出的策略在单线程 CPU 上运行相同的小型评测库。下例的 CPU 编号需位于本机允许的 affinity 范围内。

```bash
CUDA_VISIBLE_DEVICES="" taskset -c 5 ./supermimic uni eval --backend mujoco --seed 0 \
    --checkpoint runs/uni-policy/policy.pt --library runs/audit-library/library.pt \
    --output runs/uni-policy-audit
```

### 低姿态和大倾角动作的训练样本

`pack --recovery-windows` 保留每条完整动作，再为持续至少 8 帧的低姿态或大倾角事件追加连续片段。判定条件为骨盆高度低于 0.45 米，或骨盆竖轴与世界竖轴夹角超过 60°。在事件进入和退出处各取前 50 帧至后 100 帧，合并同一动作中相交的窗口。每个新增片段的来源和左闭右开帧区间均写入打包结果。

```bash
./supermimic uni pack --motions /path/to/train-npz --recovery-windows --output runs/recovery-training
./supermimic uni train --library runs/recovery-training/library.pt --num-envs 512 \
    --iterations 4000 --seed 0 --output runs/recovery-policy
./supermimic uni eval --checkpoint runs/recovery-policy/last.pt \
    --library runs/original-eval-library/library.pt --output runs/recovery-eval
```

用只含原始完整动作的库做评测，可避免将额外生成的短片段计入完整跟踪数。按参与者留出验证时，先划分源 NPZ，再分别打包训练库和评测库。

### 镜像训练与参与者划分

`pack --mirror` 为每条 G1 参考动作生成一份关于世界 XZ 平面反射的 `__mirror` 片段。它交换左右肢体，同步变换骨盆位置、朝向、线速度、角速度以及 29 个关节的位置和速度。镜像使动作库帧数增加一倍。与 `--recovery-windows` 联用时，也会提取镜像动作的低姿态窗口。

可以直接用文件名划分训练库和评测库。`--include` 接受多个候选模式，`--exclude` 排除其中匹配的文件，两步都在镜像和窗口增强之前进行。每个模式单独传一次参数，打包记录中的 `selected_sources` 列出实际选中的文件。

```bash
./supermimic uni pack --motions /path/to/g1-npz --exclude '*_subject4.npz' \
    --mirror --output runs/train-without-subject4
./supermimic uni pack --motions /path/to/g1-npz --include '*_subject4.npz' \
    --output runs/test-subject4
```

### 导出多个训练时刻的平均策略

对指定检查点和同一训练目录内较早保存的编号检查点，可用 `export --average-from N` 逐参数取等权平均。范围从第 N 次更新（含）到指定检查点。目录中至少需要一份符合范围的较早存档。每项取该时刻实际部署的策略，输入归一化统计及固定缓冲区取最后一个检查点。输出记录列出参与平均的文件、迭代和 SHA-256。平均策略的参数量与单个模型相同。

```bash
./supermimic uni export --checkpoint runs/compact-continued/ckpt_008000.pt \
    --average-from 6000 --output runs/compact-mean
./supermimic uni eval --checkpoint runs/compact-mean/policy.pt \
    --library runs/uni-library/library.pt --num-envs 40 --seed 0 --output runs/eval-compact-mean
```

[续训、镜像和检查点平均的全库与跨参与者结果](experiments/uni-supermimic-g1-compact-followup-20261204.md) 中还给出了舞蹈失误处的物理状态和分段回放命令。

权重平均依赖同一次训练的参数对应关系。分别从头训练的不同种子应保存在各自的目录。续训示例只会读取新目录内实际保留下来的编号检查点。

### 从实测失误位置续训

先让待续训的策略在自己的训练动作库上从头评测，再将评测目录传给 `--practice-from-eval`。下面的两个训练组可以从同一份 `last.pt` 起跑，普通对照组省略 `--practice-from-eval`。

```bash
./supermimic uni eval --checkpoint runs/compact-continued/last.pt \
    --seed 0 --num-envs 40 --output runs/compact-training-eval
./supermimic uni train --resume runs/compact-continued/last.pt \
    --practice-from-eval runs/compact-training-eval --iterations 12000 \
    --checkpoint-every 1000 --output runs/compact-failure-practice
```

默认每次训练重置有 12.5% 的机会选中专项练习。先等概率选择一条曾失败的动作，再从失败前 12 至 100 帧内均匀取一个起点，相当于 50 Hz 下的 0.24 至 2 秒。越过片头的窗口在第零帧截断。其余重置使用 SDK 的常规采样，整段评测仍从第零帧开始。

训练会核对 SDK 版本、机器人、任务、动作库、迭代数和部署权重指纹。跨参与者实验应在训练参与者的动作上采集失误帧，留出动作单独评测。这个采样器使用 SDK 的 frontier 重置接口，适用于没有考核环境的训练配置。

运行快照会保存选中的动作、失败帧和练习比例。再次续训时可沿用这些窗口，或只给出 `--practice-fraction 0.05` 调整比例，设为 `0` 即恢复常规采样。传入当前策略的一份新评测可以更新窗口。

[两个种子的完整训练、局部失误回放与留出参与者实验](experiments/uni-supermimic-g1-failure-practice-20261207.md)。
