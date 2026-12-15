# 可微控制中的对抗域随机化

在仓库根目录安装训练依赖后，运行 CPU 示例。每次运行输出 JSON，可用不同的 `--seed` 重复比较。

```bash
python -m pip install -e '.[train]'
python examples/grad_advdr.py --seed 0 --updates 200 --worlds 64 --horizon 16
```

示例用受限电机驱动带黏性阻力的小车，从静止开始跟踪单位速度。每步以 0.1 秒的步长更新速度，损失为速度误差平方加 0.002 倍的控制量平方，沿时间和环境取均值。每次更新从相同初态开始，策略默认只观察速度误差。

| 方法 | 训练时的物理参数 |
| --- | --- |
| nominal | 固定在各区间中点 |
| uniform | 所有环境每轮独立均匀采样 |
| adv | 前 20% 更新均匀采样，之后默认一半环境保留参数并每两轮执行一次梯度上升，其余持续均匀采样 |

三组使用相同策略初始化、更新次数和每轮仿真步数。质量范围为 [0.5, 1.8]，阻力系数为 [0.1, 1.0]，电机增益为 [0.65, 1.35]。评估时每个参数取含端点的 5 个等距值，组成 125 个组合。`nominal_loss`、`grid_mean_loss` 和 `grid_max_loss` 分别表示中点、网格平均和网格最大损失，越低越好。网格最大值只代表采样点。调整 `--adv-frac`、`--alpha` 和 `--interval` 时建议同时比较三项指标。

## 小车使用上一步的观测

```bash
python examples/grad_advdr.py --seed 60 --rms --corners --observation history
```

| `--observation` | 策略输入 | 策略参数量 |
| --- | --- | ---: |
| `error`（默认） | 当前速度误差 | 49 |
| `delta` | 当前速度误差、上一步的速度变化 | 65 |
| `history` | 当前速度误差、上一步的速度变化、上一步动作除以 4 | 81 |

速度变化和动作帮助策略判断小车对控制的响应。每次从静止开始时历史量都为零。计算当前动作时只能使用已经发生的状态变化和动作，策略看不到质量、阻力和增益。三种模式都保留跨步梯度。切换观测会改变第一层参数量与初始化，比较采样方法时应固定观测模式、损失函数、顶点覆盖设置和种子。

除原有 125 点网格外，评估还把每个参数区间均分成 8 段并取各段中点，组合成 512 个内部点。这些点与原网格及固定训练顶点均不重合。`interior_mean_loss` 和 `interior_max_loss` 分别报告内部点上的平均损失和最大损失。它们不参与策略更新。两个网格均只覆盖给定参数范围。

## 水平双关节机械臂

```bash
python examples/grad_advdr.py --task arm --observation history --seed 80 --updates 160 --horizon 24 --rms
python examples/grad_advdr.py --task arm --observation history --seed 80 --updates 160 --horizon 24 --rms --corners
```

两根均匀连杆各长 0.5 m、质量 1 kg，在水平面内转动。末端带点质量，两关节各有 0.04 kg·m² 的等效转子惯量。模型包含关节间的惯性耦合、科里奥利力、离心力和黏性阻尼。它不模拟接触、关节限位或竖直平面内的重力负载。

| 参数 | 随机范围 | 作用 |
| --- | --- | --- |
| `payload` | 0–0.8 kg | 末端负载，改变惯性矩阵和速度耦合项 |
| `damping` | 0.1–0.8 N·m·s/rad | 两个关节共用的黏性阻尼系数 |
| `gain` | 0.7–1.3 | 同时缩放肩、肘两个关节的驱动力矩 |

肩、肘关节从零角度静止出发，目标角度分别为 0.6 和 −0.9 rad。策略输出经 tanh 限幅后分别乘以 4 和 2 N·m，再乘以驱动增益。每 0.04 秒先更新角速度，再以新角速度更新关节角度。每个关节的损失为角度误差平方加 0.01 倍角速度平方和 0.002 倍归一化动作平方，先对两关节和时间步取平均，再按所选目标汇总各环境。

基础观测 `error` 包含两个目标角度误差和两个角速度除以 4 的值。`delta` 增加上一时刻两个关节的角速度变化，`history` 再增加两个上一步归一化动作。所有模式均不直接观察物理参数。网格、内部点和训练分组规则与小车相同。两项任务使用不同单位与损失，数值只适合在同一任务内比较。

## 机械臂按压弹性墙

```bash
python examples/grad_advdr.py --task press --seed 100 --updates 120 --horizon 32 --rms --corners
```

机械臂从伸直、静止状态出发，末端与墙相距 15 mm，目标是保持 2 N 法向力。三个随机参数为末端负载（0–0.8 kg）、墙体刚度（120–320 N/m）和驱动增益（0.7–1.3）。两个关节的阻尼均固定为 0.45 N·m·s/rad。

令间隙为墙面位置减去末端的 y 坐标。非负间隙下接触力为零，负间隙下力的大小为刚度乘以压入深度。墙对末端的反力沿负 y 方向，通过末端雅可比矩阵的转置映射为关节力矩。模型仅考虑末端和无摩擦弹性墙的接触，不包含连杆碰撞、摩擦、刚性冲击或传感器噪声。接触切换处不光滑，有限差分验证针对没有跨越切换点的扰动。

基础观测包含间隙除以 20 mm、相对力误差和两个关节角速度除以 4 的值。`delta` 与 `history` 的附加输入沿用机械臂设置。策略输出在 tanh 前加上 `atanh(0.5)`，使零输出在单位增益下提供 2 和 1 N·m 的驱动力矩。每步推进 0.02 秒，损失为相对力误差平方、正间隙除以 20 mm 后的平方及两个关节角速度平方和的 0.01 倍之和。预接触阶段也计入损失。

以下指标使用原有 125 个评估点，末段指最后四分之一时域，向下取整且至少一步。

| JSON 字段 | 含义 |
| --- | --- |
| `grid_peak_force` | 全部评估点与时间步上的最大法向力（N） |
| `grid_tail_force_mae` | 末段法向力与 2 N 目标之间的平均绝对误差（N） |
| `grid_tail_contact` | 末段所有环境与时间步中法向力大于零的比例 |

使用 `--force-integral` 为按压任务增加一维观测。接触期间，每一步累加相对误差 `(1 - F / 2) × 0.02`，限幅至 [−0.1, 0.1] 后除以 0.1 输入策略。每个环境独立维护积分，失去接触和开始新轨迹时归零。开启后策略第一层增加 16 个参数。比较采样方法时保持该选项一致。

```bash
python examples/grad_advdr.py --task press --seed 100 --updates 120 --horizon 32 --rms --corners --force-integral
```

## 沿墙滑动与摩擦

```bash
python examples/grad_advdr.py --task slide --seed 120 --updates 120 --horizon 32 --rms --corners --force-integral --residual
```

机械臂从关节角度 [−0.6, 1.2] rad、零速度出发。目标是沿 x 轴负方向以 0.12 m/s 滑动，同时维持 2 N 法向力。初始末端距墙 15 mm。沿用按压任务的负载、刚度和增益范围，并随机化摩擦系数 μ ∈ [0.1, 0.9]。每个环境的切向摩擦力为 `−μ F tanh(vx / 0.04)`，其中 F 是法向力，vx 是末端切向速度。摩擦力始终与滑动方向相反，离墙后为零。这是平滑的滑动摩擦近似，不能模拟静摩擦锁止。

策略多观察一维相对速度误差 `vx / (−0.12) − 1`。每步损失在按压任务基础上增加相对速度误差平方的 0.25 倍。速度误差在脱离期间也计入。四个物理参数对应 625 个网格点、4096 个内部点。启用 `--corners` 会占用 16 个非对抗环境，总环境数保持不变。

`--residual` 只用于滑动任务。控制器根据关节角度、速度和法向力计算切向指令 `6 × (−0.12 − vx) − 0.5 F` 和法向指令 `2 − 9 vy`。摩擦补偿固定使用 0.5，控制器不读取实际摩擦系数。两项指令通过末端雅可比矩阵转置映射到关节力矩，再分别除以 4 和 2，叠加 0.35 倍网络输出，最后经 tanh 限幅。关闭该选项时沿用按压任务的固定偏置。两种控制方式均可单独开关力误差积分。

- `grid_tail_speed_mae` 表示末段切向速度的平均绝对误差（m/s）。
- `grid_contact_loss` 表示曾从正法向力变为零的网格环境比例。同一环境多次脱离只计一次。从未接触的环境不计为脱离，需同时查看 `grid_tail_contact` 和力误差。

## 突发外力后的滑动恢复

以下两条命令使用相同的评估扰动。第一条测量原策略，第二条同时启用随机扰动训练和分离时的额外阻尼。单独使用其中一个选项可以分别检验效果。

```bash
python examples/grad_advdr.py --task slide --seed 160 --horizon 32 --updates 120 --rms --corners --force-integral --residual --eval-pulse 14
python examples/grad_advdr.py --task slide --seed 160 --horizon 32 --updates 120 --rms --corners --force-integral --residual --eval-pulse 14 --train-pulses --recovery-damping 35
```

- `--train-pulses` 在每次训练更新中给各环境独立设置 50% 的扰动概率。触发时在时域中间三分之一随机选择一步，沿负 y 方向施加 6–12 N 的均匀随机末端外力，持续 0.02 秒。外力作用于已选定动作的动力学更新，策略不读取扰动计划。采样使用独立随机数生成器，训练的 rollout 数量不变。
- `--pulse-range 6 18` 设置训练脉冲的力度范围（N），两端相同可固定力度。默认从 6 到 12 N 均匀采样。`--pulse-steps 8 24` 设置训练脉冲的步号范围，包含 8，排除 24。默认取轨迹中间三分之一段。两项都要求开启 `--train-pulses`，不改变每个环境的受扰概率和评估脉冲。若训练已覆盖 18 N，评估时的 18 N 只说明范围边缘的恢复表现。
- `--recovery-weight 1` 只在受扰世界中为训练损失添加两项。第一项为脉冲生效后 16 步内正间隙除以 0.02 m 的均值，第二项为窗口末三步的力和速度跟踪损失均值。两项之和乘以指定权重，再与原轨迹平均损失相加。轨迹提前结束时窗口在末尾截断，每一项按有效步数归一化。此项需配合 `--train-pulses`，默认关闭。时间标签只用于计算训练损失。
- `--recontact-force 4` 在滑动中添加上限为 4 N 的法向力指令，需配合 `--residual`。每个环境在首次测得正接触力后才允许补偿，下一条轨迹重新开始计数。已接触时补偿为零。脱离时用当前间隙减去向墙运动 5 ms 的预计位移，剩余距离在 0 至 1 mm 间线性加力，更远时达到设定上限。该值约束的是额外指令，实际接触力还受惯性、刚度和电机饱和影响。控制器看不到下一次脉冲。比较时请同时查看 `pulse_zero_force_s`、`pulse_peak_force` 和 `pulse_terminal_rate`。
- `--recovery-damping K` 在残差控制器的法向指令上增加 `K × max(0, −vy − 0.05)`，K 的单位为 N·s/m。它只响应超过 0.05 m/s 的离墙速度，无需知道外力是否触发。默认 K 为零。
- `--eval-pulse 14` 在 625 个网格环境中额外执行一次评估，在时域中点施加单步 14 N 外力。该幅度超出训练扰动范围。原网格与内部点的指标仍按无扰动轨迹计算。两个扰动选项均仅用于 `slide`，时域至少 6 步。

从受到外力影响的第一步开始，若法向力在 2 ± 0.4 N 内且切向速度在 −0.12 ± 0.04 m/s 内连续保持三步，记为恢复。该定义不要求先脱离墙面，也不保证此后持续稳定。

| JSON 字段 | 含义 |
| --- | --- |
| `pulse_zero_force_s` | 每个环境在观察窗口内的累计零接触时长，再对全部环境取平均，单位为秒。持续接触的环境计 0，多次中断的步数累加。 |
| `pulse_recovery_rate` | 观察窗口内满足恢复条件的环境比例 |
| `pulse_terminal_rate` | 观察窗口最后三步均满足力和速度容差的环境比例 |
| `pulse_capped_time_s` | 从外力施加到首次满足连续三步条件的平均时间。未恢复的环境按整个窗口时长计入，32 步实验的上限为 0.32 秒 |
| `pulse_separation_rate` | 窗口内至少一步法向力为零的环境比例，包含外力施加前已离墙的情况 |
| `pulse_peak_force` | 窗口内最大接触力（N） |
| `pulse_force_mae`、`pulse_speed_mae` | 窗口内的法向力和切向速度平均绝对误差 |
| `pulse_grid_max_loss` | 带扰动的完整轨迹在网格上的最大损失，包含扰动前的部分 |

### 兼顾滑动精度和受扰恢复

```bash
python examples/grad_advdr.py --task slide --seed 180 --horizon 32 --updates 120 --rms --corners --force-integral --residual --eval-pulse 14 --train-pulses --recovery-damping 35 --normal-speed --pulse-weight 0.25
```

`--normal-speed` 把当前末端沿墙面法向的有符号速度除以 0.2 m/s，作为最后一维观测。正值表示靠近墙面，负值表示离开。速度由当前关节位置和角速度计算，策略看不到下一步的扰动。该选项在 `slide` 中可独立使用，给策略第一层增加 16 个参数。

`--pulse-weight 0.25` 将受扰和无扰环境分别汇总，训练目标为 0.25 倍受扰组损失加 0.75 倍无扰组损失。配合 `--rms` 时先在每组内取均方根，否则取算术平均。该选项需要 `--train-pulses`，权重须在 0 和 1 之间。若某轮只有一组环境，该组使用全部权重。省略该选项时仍将所有环境合并计算一次损失。

权重不改变每个环境 50% 的受扰概率，也不改变对抗环境的数量。分组仅用于训练。可对同一种子依次移除 `--pulse-weight 0.25` 和 `--normal-speed`，对比恢复率、无扰末段力误差与两种工况下的网格最大损失。

### 细分接触积分

`press`、`slide` 和滑动基准都支持 `--substeps N`，默认 1。控制周期仍为 20 ms，每个周期执行 N 次半隐式欧拉积分，策略输出和外力大小保持不变。默认电机命令也保持不变。每个子步按当前姿态重算雅可比、接触力与摩擦。单次脉冲仍持续一个控制周期，例如 18 N 对应 0.36 N·s。历史观测中的速度变化覆盖整个控制周期。

`pulse_zero_force_s`、`pulse_separation_rate` 和 `pulse_peak_force` 使用脉冲后的物理子步采样，捕获两次控制之间的短暂中断或力峰值。力与速度误差、连续三步恢复判断、无扰评估和训练损失仍按控制周期计算。增大 N 会增加运行时间和反向传播所需内存。比较训练配方时应固定 N。

`--fast-recovery` 需要正的 `--recontact-force` 和至少两个积分子步。它使法向修正在每个物理子步根据当时的间隙和速度重新计算。首次接触后，向外速度从 0.05 增至 0.15 m/s 时，速度触发的修正从零线性增加到上限。与间隙触发项取较大值，仍受同一上限和电机饱和限制。修正使用施加本子步外力前的状态，不读取计划的脉冲。学习策略和其余反馈仍按 50 Hz 保持。20 个子步时需要 1 kHz 传感与执行能力。该设置假设零额外通信延迟，不能直接推断硬件效果。

### 冻结基础动作，只学习脱离后的修正

单独训练一种方法时，可以在滑动任务中加入 `--recovery-from base.pt` 读取同配置的基础策略，配合 `--train-pulses --residual` 使用。修正网络输出层从零开始，接收基础观测和一个表示恢复阶段的标量。第一次测到正接触力前，该标量为零。之后每次在控制时刻测到零接触力时设为 1，重新接触后每个控制周期衰减 1/16。没有发生中断时，修正保持为零。

基础策略的参数被冻结，状态对动作的梯度仍通过基础策略传播。初始策略优先读取检查点中的平均权重。请为新训练指定不同的 `--checkpoint` 文件，保存后其中包含两套权重。已训练过修正网络的检查点可用 `--resume` 继续训练，不能再次嵌套作为基础策略。

### 配对复测不同力度与时刻

[64 个种子的对比与数据包](experiments/grad-advdr-recovery-20261214.md) 覆盖 18 种扰动。120 轮时，使用 `--adv-frac 0.25 --clean-tail-weight 2 --average-last 40 --small-residual-init` 将 Grad-AdvDR 在标准九种条件下的末段稳定率从 83.67% 提高到 90.52%。这项指标要求窗口结束时仍达标，与前文单次脉冲的曾恢复率口径不同。

在仓库根目录运行下列命令。每个种子分别训练一次 Uniform-DR 和 Grad-AdvDR，两个策略使用相同的初始权重、脉冲计划和训练预算。每个训练完成的策略都在全部九种条件下评估，无需逐个条件重新训练。

```bash
python -m benchmarks.grad_advdr_recovery --first-seed 200 --seeds 2 --output runs/grad-advdr/pairs.jsonl
```

默认训练 120 轮，每轮 64 个环境、32 步。沿用滑动任务的残差控制、力误差积分、法向速度观测、额外阻尼 35 N·s/m、RMS、16 个顶点、随机脉冲和 0.25 受扰组权重。训练时刻和力度均不随评估改变。基准单独使用 `seed + 2` 进行对抗重采样，确保两组普通环境在整个训练过程中保持对齐。原示例的单随机源设置仍可复现前文结果。

评估在从零计数的第 8、16、24 步分别施加 8、14、18 N 脉冲，每次从相同初始状态重新开始。每条轨迹含脉冲前的全部步骤和从脉冲生效开始的 16 步（0.32 秒），总长分别为 24、32、40 步。每种条件均包含相同的 625 个网格点。只在相同时刻的两种策略之间比较整条轨迹的损失，以免混入总时长差异。

输出必须是新文件，每完成一个种子就写入一行 JSON。每行包含训练配置、Torch 版本和 `uniform`、`adv` 的成对记录。每条记录的 `clean` 是原有无扰评估，`cases` 是逐条件指标。连同末段误差和峰值力，建议检查以下三项。

- `mean_recovery` 是九个条件下曾经连续三步达标的平均比例。
- `mean_terminal` 是九个条件下最后三步均达标的平均比例。该值小于等于 `mean_recovery`，可以暴露恢复后又偏离目标的情况。
- `worst_terminal` 是该种子九个条件中最低的末段达标率。不同种子的最差条件可能不同。

基准加上 `--check-interior` 时，每份策略还会在另一组 256 个参数组合上复测。各轴取四等分区间的中点，避开原网格的所有坐标。脉冲改为第 12、20、28 步的 10、16、20 N，仍观察 16 步。结果保存在 `interior` 下，汇总使用 `interior_pulse_*` 和 `interior_terminal_*` 字段，单独报告。这组受扰评估与无扰的 4096 点内部网格不同。

示例和基准都支持下列训练选项，默认关闭，可单独使用。

- `--small-residual-init` 在保留隐藏层初始化的同时，把输出层初始权重缩小到原来的 10%，输出偏置清零。策略先从接近已有反馈控制器的动作开始学习。要求开启 `--residual`，基准已开启。
- `--clean-tail-weight 2` 对训练中未受扰的环境，从第 `horizon // 2` 步开始，额外加两倍的力与速度跟踪损失。仍按完整步数归一化，间隙和关节速度惩罚不变。要求开启 `--train-pulses`，基准已开启。评估始终使用原损失。
- `--average-last 40` 对最后 40 次优化之后的策略权重做在线算术平均，训练中的策略、梯度与对抗物理参数均不使用平均值。额外保存一份网络，不增加训练 rollout。

用下列命令汇总一个或多个批次。不同文件需要使用相同的训练配置和 Torch 版本，种子不能重复。

```bash
python -m benchmarks.grad_advdr_summary runs/grad-advdr/pairs.jsonl
```

新版汇总同时列出至少一次零接触的比例 `pulse_separation_rate` 和平均累计时长 `pulse_zero_force_s`。与缺少时长字段的旧数据比较时，只计算双方共有的指标。

先对每个种子的九个条件等权平均，再按种子计算 Grad-AdvDR 减去 Uniform-DR 的差值。`paired_se` 是种子差值的样本标准差除以种子数的平方根，只有一个种子时为 `null`。同一个策略的网格点和脉冲条件不计为独立训练样本。`adv_higher` 和 `adv_lower` 分别统计数值升高和降低的种子数。损失和误差越低越好，恢复率和末段达标率越高越好。`terminal_16_14N` 等字段保留每个条件的结果。

如果需要比较训练配方，可在候选文件后加 `--baseline` 和对照文件列表。工具按种子编号配对，要求两边的种子集合、Torch 版本与评估套件完全一致。`changes.adv` 和 `changes.uniform` 分别报告同一方法下候选减去对照的差值。两边可以采用不同的训练预算，解读时应核对 `config` 与 `baseline_config`。

```bash
python -m benchmarks.grad_advdr_recovery --first-seed 200 --seeds 2 --adv-frac 0.25 --clean-tail-weight 2 --average-last 40 --small-residual-init --output runs/grad-advdr/candidate.jsonl
python -m benchmarks.grad_advdr_summary runs/grad-advdr/candidate.jsonl --baseline runs/grad-advdr/pairs.jsonl
```

## 提高高损失环境的权重

添加 `--rms` 后，三组训练都先对时间步取平均，得到每个环境的非负损失，再对环境取均方根。评估指标保持原样。对于非零的均方根损失，每个环境的梯度权重与该环境的损失成正比，因此策略会更关注跟踪误差大的环境。这个选择可能牺牲标称表现，默认仍使用算术平均。仅在损失非负时使用此方法，直接对有正负号的回报取均方根会改变优化方向。

用同一个种子分别运行以下两条命令，可以在固定采样方式时比较损失函数，也可以在固定损失函数时比较采样方式。

```bash
python examples/grad_advdr.py --seed 8
python examples/grad_advdr.py --seed 8 --rms
```

## 只训练一种方法并保存进度

`--mode` 可以选择 `nominal`、`uniform` 或 `adv`，默认 `all` 仍按原顺序训练三种方法。使用 `--lr` 调整 Adam 学习率，默认 0.015。下面例子只训练对抗组，每 20 轮保存一次。进度发往标准错误，标准输出保留最终 JSON。

```bash
args=(--mode adv --task slide --residual --normal-speed --force-integral
      --train-pulses --pulse-weight 0.25 --recovery-damping 35
      --clean-tail-weight 2 --small-residual-init --average-last 40
      --adv-frac 0.25 --rms --corners --recontact-force 4 --substeps 4
      --updates 120 --horizon 32 --eval-pulse 18
      --checkpoint runs/grad-advdr/slide.pt --save-every 20)
python examples/grad_advdr.py "${args[@]}"
```

中断后在原命令末尾加 `--resume`。保存路径必须属于同一个训练任务。首次运行不会覆盖已有文件。每次写入同目录下的临时文件，成功后再替换检查点。续训需保持模式和训练配置一致，可改变保存间隔。若已完成全部轮次，会直接评估保存的策略。只加载可信的本地检查点。

示例保存原始策略、Adam 状态、平均策略及其计数、脉冲采样器和域随机化控制器。保存点在一轮完整更新之后，当前轨迹不会跨轮延续。独立接入时，`controller.state_dict()` 和 `controller.load_state_dict(state)` 只负责物理参数批次、调度计数和传入的随机数生成器。恢复时要求环境数、控制器选项、参数顺序、上下界和生成器配置一致。使用全局随机源或跨轮保留模拟器状态的应用还需自行保存这些状态。

### 用相同窗口回放滑动策略

```bash
python -m benchmarks.grad_advdr_replay runs/grad-advdr/slide.pt \
  --steps 16 48 --window 16 --newtons 18 --horizon 96
```

可以在选项前依次传入多份可信的滑动任务检查点。每份输出一行 JSON，记录已训练轮数、无扰动网格损失以及每个扰动时刻的恢复指标。回放优先使用保存的平均权重。修正网络的检查点已包含冻结的基础策略，移动文件后可独立回放。

这里的 `--horizon` 只决定无扰动轨迹长度。每次扰动都从初始状态独立运行，步号从 0 开始，窗口包含施加脉冲的那一步。示例的两次扰动都观察 320 毫秒。跨策略对比应保持物理子步数一致。

加上 `--breakdown` 后，`by_parameter` 会按负载、接触刚度、电机增益和摩擦系数分别分组。每一组固定一个参数，遍历其余三个参数的 125 个组合。四种分组复用同一批轨迹，无需额外仿真。

## 接入其他可微训练循环

在 [示例](../examples/grad_advdr.py) 中，`Cart`、`PlanarArm`、`WallPress` 和 `WallSlide` 实现了 [控制器](../src/embodiedforge/learning/adversarial_dr.py) 的两个接口。

- `physics_param_bounds()` 只返回要随机化的参数。每对上下界是同形状、同浮点类型的有限张量，不含环境维，所有参数位于同一设备。上下界相等的分量保持固定。
- `set_physics_params(params)` 绑定形状为 `(worlds, *shape)` 的张量，保留计算图，传入 `None` 时恢复默认值。训练回调应把这些张量视为只读。跨更新延续状态时，调用方负责截断历史计算图，并确认切换参数符合任务语义。

```python
from embodiedforge.learning.adversarial_dr import AdversarialDRCfg, GradAdvDRController

cfg = AdversarialDRCfg(warmup_updates=40, adv_frac=0.5, alpha=0.05)
controller = GradAdvDRController(env, worlds, cfg)
for _ in range(200):
    metrics = controller.run_update(update)
env.set_physics_params(None)
```

`update()` 完成一次可微 rollout、一次损失反传及策略优化，返回指标字典。优化器只管理策略。若跳过策略更新，返回 `{"skipped_update": 1.0}`。请确保目标损失的梯度能传到每个物理参数，避免额外的价值网络损失污染参数梯度。若物理参数完全断开，控制器在回调返回后报错，此时策略可能已更新。现有 Go1、H1 PPO 采样不保留动力学计算图，不能直接使用此控制器。关闭域随机化时直接调用 `update()`。

每次对抗更新按梯度符号移动参数，步长为 `alpha` 倍的区间宽度，之后投影回区间。非有限或绝对值不超过 `eps` 的梯度分量不参与移动。至少有一个有效分量时，`adv_steps_taken` 加一，即使投影后仍停在边界。默认每 4 次有效更新随机重采样 25% 的对抗环境，数量向上取整，同一环境的所有参数一起重采样。对抗轮的 `adv/<参数名>/mean`、`q25`、`q75` 汇总更新后对抗组内的所有分量。统计量合并后一次传回主机。默认 `stats_every=1`，设为正整数 N 时从首个对抗轮起每 N 个对抗轮统计一次。示例使用 `stats_every=0` 关闭分布统计，仍记录有效步数和活跃分量数。有效分量计数仍需设备同步。

## 覆盖极端参数组合

```bash
python examples/grad_advdr.py --seed 40 --rms --corners
```

`--corners` 在三参数任务中为两种随机化方法各保留最后 8 个环境，覆盖该任务三个物理参数上下界的全部组合，预热期也生效。默认 64 个环境时，预热后对抗组为 32 个梯度更新环境、24 个均匀采样环境和 8 个固定顶点环境。此时 JSON 中的 `uniform` 表示 56 个均匀采样环境加 8 个顶点，`nominal` 仍全部使用中点。该选项要求非对抗环境至少有 8 个，默认关闭。

`worst_params` 给出评估网格上损失最大的参数组合。开启顶点覆盖后，评估网格包含训练时明确使用的全部顶点，不能将结果解释为对未见顶点的泛化能力。顶点数量随维度指数增长，因此此选项只适合这类低维参数空间。

## 对齐均匀采样序列

对照实验可以用 `generator=torch.Generator().manual_seed(seed)` 生成每轮物理参数，另传 `reseed_generator=torch.Generator().manual_seed(seed + 2)` 专门负责对抗组的重采样值和索引。两个生成器应相互独立，并与物理参数位于同一设备。在环境数、参数顺序、形状、类型和更新次数一致时，更改重采样频率不会影响普通环境的随机序列。独立模式只为需要替换的环境生成新值。省略 `reseed_generator` 时沿用原有随机序列。
