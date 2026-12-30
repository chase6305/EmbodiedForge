# G1 原地投篮的可微训练与仿真部署

[训练与部署](training-deployment.md) · [七个核心物理后端](differentiable.md) · [流式推理代码](../examples/g1_basketball.py) · [右手压腕、接触和远投复测](experiments/g1-arc-20261225.md)

目标是让一台浮动基座的 29 关节 G1 完成接球、举球和出手，覆盖 2.00 到 3.20 米的 16 个站位。每次投篮独立运行，球初速度为零。策略只能给位置伺服器发送关节目标，手和球的接触决定离手时刻、速度和后旋。最终评估直接用 ONNX Runtime 驱动完整的 MuJoCo 球场。

**使用范围仅限仿真。** 这是依据视频中可见的距离、站位和动作目标设计的独立实验。原视频没有提供机器人型号、关节记录、相机标定或物理参数。这里选用 G1，除右肘区的 −16° 外，其余方位角按画面布局近似。初始姿态按站位预先朝向篮圈。±62° 表示站位展开范围，策略实际学习的是距离和较小的对准误差。合成镜头将 16 次独立仿真叠加，机器人之间没有相互作用。

## 选择投篮动作

[左右手、高低弧线、加强后旋与打板](experiments/g1-styles-20261230.md)提供离线对照页、APG 训练视频、出手修正模型和逐球验证记录。可切换出手侧，对照指尖受力、掌面间隙和球路。可选保护会将部分请求切回标准动作，仍可能发生力矩饱和或短暂失载。

首次查看请按 [D21 回放说明](experiments/g1-shot-20261230.md#从仓库打开-d21-回放)解压视频和交互页面。下文的 `runs/` 路径对应本地生成的实验。

看这次投篮、手部近景和训练过程，打开 `runs/g1-contact-20261227/finger_contact/shot/review.html`。展开“十指接触时序”，可以对照同一初态训练前后的受力、卸力和手模间隙。看“卸力慢放”的 1.12 秒和“半径偏差”的 9.60 秒，分别检查手指已经卸力却贴着球，以及人为放大碰撞体后隔空受力的例子。“APG 训练”展示同一训练窗口逐次更新后的动作。复测条件和部署步骤见[六指托球、出手滑移与带网回放](experiments/g1-shot-20261230.md)。

要看手腕碰球和指尖承力，打开 `runs/g1-contact-20261227/finger_contact/margin/review.html`。7.50 秒看右腕避让，11.90 秒看护罩卸力后残余的外壳重叠，25.10 秒看右食指跌破承力线。主版训练过程在 `finger_contact/clearance/review.html`。参见[手腕避让、指尖剖面和指令延迟](experiments/g1-clearance-20261229.md)。

推荐从 `runs/g1-contact-20261227/finger_contact/arm_return/review.html` 查看投篮和收臂。10.34 秒看左右掌面离球多远，15.42 秒看右食指和中指承力。“右手承力 · APG”可逐次重放训练更新，“收臂回稳”对照举臂与收臂。参见[掌面、指尖与收臂复测](experiments/g1-palm-20261229.md)和[离线部署与时序检查](experiments/g1-finger-offline.md)。

要逐指查看法向力、可见手模和碰撞体间隙，打开 `runs/g1-contact-20261227/finger_contact/finer/review.html`。同一站位可对照 2、1 和 0.5 ms 的原生采样。模型选择、支撑异常与复验命令见[三种仿真步长](experiments/g1-fine-20261229.md)。

要逐帧对照右腕力矩和脚底接触，打开 `runs/g1-contact-20261227/finger_contact/balance/review.html`。点击“同一时刻对照”可切换相同初态的训练前后动作。参见[细步长右腕发力和双脚支撑](experiments/g1-balance-20261229.md)。

想核对上一轮的“虚抓”，打开 `runs/g1-contact-20261227/continuous_hold/entry/review.html`，选“看贴球”查看掌面和拇指间隙，切换到“APG 训练过程”看同一球的右食指如何从悬空变为承力。[连续指尖承力与掌面间隙](experiments/g1-hold-20261229.md)区分手模间隙、承重和滑动，附[离线仿真步骤](experiments/g1-hold-offline.md)。

要判断手腕是否穿球、食指是否悬空，可打开 `runs/g1-contact-20261227/wrist_surface/entry/review.html`。在 12.04 和 20.72 秒对照同一球的腕壳间隙，再从 44.20 秒逐步检查食指承力和离球。[腕壳避球与指尖接触](experiments/g1-wrist-20261229.md)记录了 72 次 APG 更新、四次反馈决策和配对复测。

看右食指和中指如何一起托球，可打开 `runs/g1-contact-20261227/finger_balance/entry/transfer/replay.mp4`，在 3.80 秒对照两版同一物理步。相邻的 `training/replay.mp4` 在 41.70 秒展示双指承力，在 47.76 秒展示球与篮圈的余量。前一轮 `arm_handoff/entry/training/replay.mp4` 还保留训练中途擦圈和后续修正。[全手接触与双臂联训](experiments/g1-rubber-20261228.md)给出逐指力、两种间隙、失效样本和复训步骤。离线查看见[投篮回放指南](experiments/g1-rubber-offline.md)。

看完整投篮可打开 `runs/g1-contact-20261227/shared_cap_balanced_stance/near/entry/clean/replay.mp4`。7.60 秒起，同一球的左手扶球和右手推球并排慢放。在[逐帧手部读数](experiments/g1-contact-20261227.md#完整投篮中复测低弧线调整)中，从右手单指受力切到左手卸力，可检查每根手指何时接触、何时离球。

要查看一根手指与球面的距离，可在慢放中点对应的指力数字。[同一帧的手模和碰撞体间隙](experiments/g1-contact-20261227.md#核对同一根手指的间隙与受力)解释了为什么右食指可能悬空而中指仍在托球。解压 `runs/g1-contact-20261227/EmbodiedForge-G1-Entry-linux-x86_64-py312.zip` 可[离线重放](experiments/g1-entry-offline.md)。`examples/g1_cupped.py` 加 `--hand-csv hands.csv` 可以导出每步的指力、掌面受力、物理时间和对应的电机指令序号。

[新一轮接球训练](experiments/g1-contact-20261227.md#复训腕壳避碰和六指承力)的录像在 `runs/g1-contact-20261227/rise_transfer/training/replay.mp4`。4.22 秒看腕壳避碰，29 秒比较同一根手指的承力。该起手单独验证，录像里的训练统计和完整投篮的得分分别计算。

[六指托球、双指推球和 ONNX 回放](experiments/g1-contact-20261227.md)提供 2 毫秒对齐的手部受力和接触截面。[复训脚本](../examples/train_g1_response.py)加 `--three-stage --videos` 可学习提前托球、校准举球反馈、训练推球与瞄准，并导出流式策略。该版本在 104、264 和 424 毫秒读取关节角历史，最后一次才使用篮筐相对位置。默认 `predictive` 版只执行后两次决策。加 `--steady-grip` 延长六个指尖共同承力的区间，或用 `--quick-grip` 将首次读取从 104 毫秒提前至 72 毫秒。加 `--low-slip` 可以在 72 毫秒版本上继续优化球皮与指尖的相对滑动。这些选项都会启用三次决策。`--videos` 会从保存的权重重新仿真各阶段。`--boundary` 还会交叉检查 16 种指垫参数下的连续承力和滑动。

要复查手指与球面的接触，可先看[短胶囊和逐指测量](experiments/g1-contact-20261227.md#从指尖球改为短胶囊)。`--sustained-catch` 优化六指连续托球。`--soft-release` 会先运行双指预压，将中指指端改为内接短胶囊，重新模拟全部起手，再优化左手卸力和右手推球。两项可组合。`--foot-load` 单独校正离手后的脚底承重。加 `--videos` 后，`handoff/replay.mp4` 展示相同起手的训练过程，`finger_roll/replay.mp4` 展示导出策略的手模截面。后者的紫线表示同一姿态下的旧球形碰撞体。要比较两套独立策略的完整仿真，可加 `--depth-reference <旧运行目录>` 生成 `depth/index.html`。

想看每次更新如何改变出手，可打开[固定 500 Hz 控制的接触训练](experiments/g1-contact-20261227.md#保持电机频率细分接触仿真)。`--balanced-release` 继续优化左手撤离和双指承力。`--substep-release --foot-load --videos` 同时训练细分步长下的右臂、瞄准和腿部支撑，保留原部署并单独导出新策略。训练片重放开发样本，最终测试使用独立种子。

[举球换指的训练慢放](experiments/g1-contact-20261227.md#检查举球时的单指支撑)并排显示起手相同的两条轨迹。2.90 秒看中指与球面的剖面，9.16 秒看延迟 20 毫秒时的受力。这段录像单独评估出手前的换指动作。

[腕板与指尖训练回放](experiments/g1-contact-20261227.md#起手避碰和六指连续承力)可以看见第 36 步读数后的优化如何改变手腕和食指承力。`--mixed-rise` 混合三个物理步长，`--prepared-support` 还会重测后两次编码器输入，重新训练出手和瞄准。`--videos` 保存每次更新的重投结果。

[接球时的第一点受力](experiments/g1-contact-20261227.md#比较接球前后两个物理步)可在 `runs/g1-contact-20261227/rise_reserve/catch_inspect/index.html` 旋转查看。选第二球和“侧看间隙”，对照 32 和 32.5 毫秒的右中指。剖面读数会区分手模、碰撞体和实际指尖力。

[带载滑动和换指对照](experiments/g1-contact-20261227.md#复查换指时的滑动和腕部余量)可看 `runs/g1-contact-20261227/rise_reserve/tail_training/replay.mp4`。23.10 秒看左手分担载荷，30.82 秒看右食指仍有间隙的一球。[完整球场中的低弧线调整](experiments/g1-contact-20261227.md#完整投篮中复测低弧线调整)另有独立的部署权重和复测结果。

[换指训练慢放](experiments/g1-contact-20261227.md#在换指时维持另一根手指承力)同时显示手模间隙、碰撞体与指尖法向力。打开 `runs/g1-contact-20261227/rise_ready/tail_training/replay.mp4`，19.48 秒看左中指接替，27.54 秒看右手未承力的食指。加 `--finger-exchange` 在前段六指承力不变的条件下优化后段，随后重新测量关节历史并标定出手。`--support-reserve` 在较早的起手阶段为手腕预留力矩余量。

[弧线与指尖推力](experiments/g1-contact-20261227.md#弧线与指尖推力)用 `--shallow-entry` 学习低弧线时的右臂调整。想看完整投篮和手指慢放，可打开 `runs/g1-contact-20261227/balanced_entry/challenge/replay.mp4`。投篮回放使用同一组起手、目标和测量噪声，左侧为近投校准，右侧进一步调整弧线。

[近距离出手校准](experiments/g1-contact-20261227.md#近距离出手校准)通过 `--near-reach` 生成一套保留原控制频率的独立 ONNX 策略。`--substep-corners` 检查三个物理步长下的双指承力、脚底负荷和电机请求。两项都可由[复训脚本](../examples/train_g1_response.py)单独启用。

用 `python examples/g1_cupped.py <运行目录> --spot all` 逐球复测，输出 `six_tips` 只统计指尖碰撞体。`longest_ms` 代表每根指尖都超过 0.1 牛时的最长连续时间。`outside_tip_samples` 统计整根手指超过阈值、指尖却未超过的指尖采样数。需要同时检查接触是否真实和投篮是否命中。

对 `adaptive` 策略，`handoff` 在投篮结束后根据独立回放统计。使用 `--spot all --delay-ticks 10 --sliding` 可以复测 20 毫秒驱动延迟下的 16 个站位，并附上接触期间的滑动。下列窗口都按实际电机延迟向后平移，每步 2 毫秒。受力按手指分区合计，包含同一手指上的指节。运行中的策略只读取关节角历史和目标。

| 输出字段 | 读法 |
|---|---|
| `push_pair_ms`、`min_weaker_finger_n` | 第 231 到 259 步，右食指和中指都达到 0.1 牛的累计时长，以及这 29 步内较弱一指的最低受力。满窗为 58 毫秒 |
| `guide_little_only_ms` | 第 220 到 303 步，左小指超过 0.1 牛且同手其他部位合计不超过 0.1 牛的累计时长 |
| `guide_little_impulse_mns`、`peak_guide_little_n` | 同一窗口内左小指法向力的时间积分和峰值，单位分别为毫牛秒和牛 |
| `guide_recontacts`、`last_guide_tick` | 左手已经承力、整手卸力至少一步后再次承力的次数，以及最后承力步相对窗口起点的偏移。整手阈值为 0.000001 牛。全程无接触时偏移为 −1 |

同条件复测页可按驱动延迟查看左手数据。页面上的回碰球数按每球是否发生过回碰统计，一球多次回碰只计一球。

查看[训练录像与手球接触检查](experiments/g1-training-20261226.md)，可以对照同一时刻的指尖间隙、碰撞体和法向力。早期 `plant` 版从双手上方短距离落球开始，手指固定在橡胶手模上。用[分阶段训练脚本](../examples/train_g1_fingertips.py)加 `--arm-effort --videos`，可复训接球、双臂发力、瞄准和近投支撑，生成多点录像与逐指特写。用 `--free-start` 可停在接球与支撑阶段，`--wrist` 可停在右腕训练与瞄准校正阶段。

要检查手指有没有真正托住球，请先看[多指托球、碰撞体和分区受力](experiments/g1-cupped-20261225.md)。训练使用 `--form cupped`，流式仿真示例见 [g1_cupped.py](../examples/g1_cupped.py)。该动作沿用刚性手模，每手有 23 个托球接触体和 4 个腕壳保护体，使用独立的 140 步出手窗口。旧动作和已导出模型仍使用原有时序。

先看[双臂随挥与后旋的对照](experiments/g1-touch-20261225.md)。解压[仿真部署包](experiments/assets/g1-touch-20261225.zip)，打开 `index.html`。右肘区的侧视图停在离手后 250 毫秒。可切换原随挥、双臂保持、后旋控制与纯关节反馈，检查左手何时放下、右腕朝向和球的旋转。G1 的手指为刚性结构，显示的是手指轴线。

运行 [`train_g1_arc.py`](../examples/train_g1_arc.py) 时加 `--reach` 可复训包含远投预测的版本。脚本先用 `fit-hold` 优化离球后的双臂、躯干和落脚，再由 `fit-spin` 训练后旋出手。`fit-jitter` 与 `fit-jitter --extend` 训练高噪声下的修正。最后用 [`calibrate_g1_reach.py`](../benchmarks/calibrate_g1_reach.py) 做监督标定，在第 167 步预测负向偏轴远投所需的补偿幅度。只执行 `--spin --near` 会停在标定前的对照版。

部署时，控制器依据已收到的关节角、球位和给定目标选择反馈分支。仅加载 `policy.onnx` 会遗漏其他反馈网络和控制时序，请使用完整的 `bundle` 和[控制器示例](../examples/g1_basketball.py)。

想检查右手随挥是否太急，可在[三维回放与慢放对照](experiments/g1-arc-20261225.md)中选择“减速试验”。`fit-wrist` 通过手部坐标系和接触动力学反传。它保留前 200 步指令，从离球后的右肩、肘和腕部动作中减小 20 毫秒内手指轴线的下转量。运行 `examples/train_g1_arc.py` 时加 `--refine-wrist` 会同时保留发布版与减速版。精简包解压后执行 `python prepare_variants.py`，用 `bundle-soft` 目录可以直接试投。

要检查早期远投失误，可打开[压腕与远投部署包](experiments/assets/g1-arc-20261225.zip)里的 `index.html`。在同一时刻比较两次投篮，能分别看到手指轴线、手与球的接触位置和前臂夹角。另有 27 组逐球记录，保留远投投失、收不到球位、落地回弹触身的样本。[实验说明](experiments/g1-arc-20261225.md)给出了[复训脚本](../examples/train_g1_arc.py)、两个 CPU 调度方式和[传感器输入重放](../examples/g1_basketball_tape.py)的用法。

本任务用 `mujoco` 或 `mjbatch` 求解训练时的机器人接触，用 PyTorch 和 CasADi 反传。核心 `reach` 和 `hold` 任务的七个后端各有独立的梯度实现。G1 投篮目前只实现了上述两个训练后端。

要看完整的持球、压腕、随挥和收臂动作，可直接使用[出手修正与收臂的仿真部署包](experiments/g1-follow-20261224.md)。`fit-steering` 在抬臂阶段分配电机负荷，随后根据实测关节角修正瞄准。`fit-steering --refine-release` 还会根据持球阶段的编码器抖动选择最后一次修正。`fit-recovery` 从出手后 580 毫秒起训练收臂时的平衡动作，部署时使用双腿六个关节角微调踝部。三项均为可选训练阶段，旧模型可按原方式回放。

想看左手护球、右手出球和压腕随挥，请使用 [右手投篮的模型、训练命令与新旧手势对照](experiments/g1-overhead-20261224.md)。从头训练时加 `--form overhead`。该动作在 180 和 260 毫秒完成两次观测，在 196 和 276 毫秒开始执行对应指令。长延迟控制器用实测腰部与髋部角度选择修正，不需要输入真实电机延迟。命令行示例的 `--motor-delay 10` 在仿真执行器上加入 20 毫秒延迟。

下文的旧版训练日程、观测时刻与实测数字对应默认的 `--form two-hand`。旧动作在可见手模的手背侧接球，适合对比历史实验。各动作的初始姿态、接触几何和后段输出长度不同。续训和导出自动读取检查点中的动作类型，部署使用匹配的球场和控制器。

## 1. 环境与资产

要直接试投，可使用[双臂随挥与后旋模型](experiments/g1-touch-20261225.md)、[右手压腕和远投模型](experiments/g1-arc-20261225.md)或[早期双手投篮模型](experiments/g1-basketball-apg-20261224.md)。本轮复训和导出可直接使用部署包中通过校验的 `bundle/court.xml`，须与投篮动作类型一致。要重新生成带机器人外观的画面，需提供原版 `g1.xml` 和同目录的 `assets/`。可指定已有的 XML，或者只在本地缓存中解包 [mjlab 1.3.0](https://pypi.org/project/mjlab/1.3.0/) 提供的 G1 文件。以下命令在仓库根目录运行，示例使用 Linux 和 Python 3.12。

```bash
python -m pip install -e '.[basketball]'
python -m pip install --no-deps --target .cache/g1-asset 'mjlab==1.3.0'
export EMBODIEDFORGE_G1_XML="$PWD/.cache/g1-asset/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ROOT="$PWD/runs/g1-basketball"
```

`--g1 /path/to/g1.xml` 优先于环境变量。未指定路径时也会在当前 Python 环境中查找 mjlab。加载时检查 XML 的 SHA-256，模型与运动、关节次序或梯度实现不匹配时停止。所有 `--output` 指向新目录，便于保留各轮结果。

## 2. 检验梯度、训练和导出

```bash
python -m embodiedforge basketball gradcheck
python -m embodiedforge basketball train --widen-grip --reserve --stabilize --derate \
  --output "$ROOT/train"
python -m embodiedforge basketball gradcheck --checkpoint "$ROOT/train" --sweep
python -m embodiedforge basketball calibrate --checkpoint "$ROOT/train" \
  --batch 50 --drives --output "$ROOT/calibrated"
python -m embodiedforge basketball fit-encoders --checkpoint "$ROOT/calibrated" \
  --widen-grip --derate --output "$ROOT/joints"
python -m embodiedforge basketball export --checkpoint "$ROOT/joints" \
  --output "$ROOT/bundle"
```

默认由 MuJoCo 顺序推进。安装 `python -m pip install -e '.[basketball,mjbatch]'` 后，可给 `gradcheck`、`train`、`calibrate` 和 `fit-encoders` 加 `--physics mjbatch --threads 2`。此时出手窗口的原生前向和接触方程反向都可以批量并行。共同的初始动作和校准中的部分历史由 MuJoCo rollout 推进。`--threads` 控制该批次的工作线程，外层 BLAS 线程数可按运行预算单独设置。只需球位与关节反馈时可跳过 `fit-encoders`，直接导出 `"$ROOT/calibrated"`。

| 过程 | 检查或学习的内容 |
|---|---|
| `gradcheck` | 对照独立 MuJoCo 中心差分，检查 108 步控制、初始关节位置、球位、速度和策略参数共 7 个方向。`--sweep` 还会改变投篮距离、持球位置、球质量及接触摩擦 |
| `train` | 从同一个固定投篮动作出发，按目标、持球反馈和摩擦扰动三个阶段优化，默认上限分别为 55、70、80 次 L-BFGS 更新 |
| `--widen-grip` | 冻结中心策略，分七阶段将初始球位前后偏移的训练范围从 ±3 mm 扩到 ±5.3 mm |
| `--reserve` | 在原策略上学习腰部俯仰和双臂 15 个关节的补偿。按位置伺服器限幅前的力矩需求优化，检查动作窗口及随后 24 步的收势 |
| `--stabilize` | 在摩擦系数 0.725、0.9、1.075 上联合优化补偿，覆盖早期观测无法区分的后段滑移。配合 `--reserve` 或已有补偿权重使用 |
| `train --derate` | 进一步降低限幅前需求，依次训练公共动作、持球反馈、跨摩擦稳定性与扩展持球范围。需要 `--reserve` 或已有补偿权重 |
| `calibrate` | 冻结首段动作，使用最后 25 步的解析灵敏度拟合距离修正，另拟合偏差估计器和稀疏测量滤波器。基本配置下 `--batch 50` 生成 7900 个样本 |
| `calibrate --drives` | 在基本配置之上加入双臂伺服增益扰动，用 Huber 迭代重加权最小二乘拟合修正量。`--batch 50` 时共 12900 个样本 |
| `calibrate --curvature` | 为出手前两次传感器观测增加与距离、侧向误差和持球偏移的交互项，保持原有 30 维输入和 25 步输出。扩展持球策略的回归特征由 285 项增至 545 项 |
| `fit-encoders` | 冻结原策略，拟合持球偏移与延迟估计器，用 APG 训练关节反馈动作，最后校准出手修正。`--derate` 追加力矩需求优化并让估计器覆盖质量与转子惯量变化 |
| `fit-encoders --widen-grip` | 增加提前识别大偏移的分支，需要首段已扩展。可传入已有编码器快照，仅增量拟合该分支。与 `--derate` 同时启用时完整重训编码器路径 |
| `export` | 以 float32 导出 opset 18 图，检查输入输出和 ONNX 推理差异，最后写入模型清单 |

`--initial` 只恢复权重，优化器重新初始化。已训练中心策略时，追加持球扩展可用下列命令。策略变化后需要重新校准和导出。

```bash
python -m embodiedforge basketball train --initial "$ROOT/center" \
  --aim-updates 0 --feedback-updates 0 --robust-updates 0 \
  --widen-grip --output "$ROOT/wide"
python -m embodiedforge basketball train --initial "$ROOT/wide" \
  --aim-updates 0 --feedback-updates 0 --robust-updates 0 \
  --reserve --stabilize --output "$ROOT/refined"
```

`--reserve` 在 108 步窗口里加入 16 组更短的平滑脉冲。训练时在第 k 步使用限幅前的 `τ = Kp (u − q) − Kv v`，按每个电机的限值归一化。连续触顶的每一步都会产生代价，目标随训练阶段在 87% 到 90.5% 之间。`train --derate` 追加的阶段将目标设在 84.1% 到 88.7% 之间。伺服增益和电机力矩限制保持不变。这个损失是软约束，评估仍须检查整段动作。

校准时先沿可微出手的距离梯度构造一个平滑控制方向。对每个样本计算沿此方向的灵敏度，求解共享的线性反馈系数。`--drives` 加入 10 个增益设置，包含单项 ±4%、交叉 ±2.4% 和两档额外速度反馈。回归对较大的残差降权，保留标准持球样本的权重。推理时把预期距离修正限制在 ±0.15 m，并在修正需求很小或目标超出侧向范围时平滑衰减。

可在同一首段策略上另行标定球位反馈。使用上例中 `"$ROOT/joints"` 作为 `calibrate --checkpoint` 的输入时，已有的关节反馈路径及其控制基底会完整保留。下面的标定生成 20640 个样本。要评估新标定，后面的 `--bundle` 参数改用 `"$ROOT/extended"`。

```bash
python -m embodiedforge basketball calibrate --checkpoint "$ROOT/joints" \
  --drives --curvature --batch 80 --seed 51101 --output "$ROOT/curved"
python -m embodiedforge basketball export --checkpoint "$ROOT/curved" \
  --output "$ROOT/extended"
```

`train` 写入 `checkpoint.json`、`metrics.jsonl` 和 `run.json`。最后一个文件记录优化阶段、软件版本和文件摘要。以目录作为输入时，若已有快照摘要，加载器会检查其一致性。输入单独的权重文件时仍会检查动作版本、关节次序、数组尺寸和有限性。

<a id="deploy"></a>
## 3. 仅用部署依赖运行

在单独的推理环境安装 `.[basketball-runtime]`。将 `bundle/` 和兼容版本的 EmbodiedForge 一起使用，推理无需 PyTorch、CasADi、mjlab、原训练目录或外观网格。`court.xml` 包含碰撞几何、惯量、关节、伺服器、地面、篮球、篮圈和篮板。`manifest.json` 记录图、场景和配套资源的哈希、输入输出约定及关节次序。

```bash
python -m pip install -e '.[basketball-runtime]'
python -m embodiedforge basketball evaluate --bundle "$ROOT/bundle" \
  --output "$ROOT/validation" --record --stress --limits --cameras --drives \
  --seed 610823 --trials 256
python -m embodiedforge basketball audit --bundle "$ROOT/bundle" \
  --evaluation "$ROOT/validation"
python examples/g1_basketball.py --bundle "$ROOT/bundle" --distance 2.99 \
  --bearing -14.2 --aim-error 1.15 --offset-mm -4.5 1.5 0.9 \
  --period 10 --latency 6 --phase 4
```

只检查 16 个固定站位可使用 `evaluate --trials 0 --record`，不加扰动开关。`--trials` 指**每个随机场景**的样本数。`--stress` 添加质量、摩擦、球位、执行延迟和测量扰动。`--limits` 将部分条件推到训练范围之外。`--cameras` 在已校准模型上测试不同采样率和传输延迟。`--raw-sensors` 仅关闭恒偏估计，`--first-pass-only` 同时关闭恒偏估计和末段修正。

`evaluate --drives` 在相同站位和持球扰动上额外评估 11 组动力学变化。前十组分别改变双臂位置或速度增益 ±3%、被动黏性阻尼 +0.02 N·m·s/rad、力矩限值 −10%、连杆质量及惯量 ±1%、转子折算惯量 ±2.5%。末组叠加双臂位置增益 +1.5%、速度增益 −1.5%、力矩限值 −5%、630 g 球、摩擦系数 0.78、固定偏差、测量噪声和 4 ms 指令延迟。被动关节阻尼作用于限幅后的动力学，与校准中的速度反馈不同。统计中的比值始终以该组的实际限值为分母。

`audit` 使用当前模拟传感器读数在线推理。16 次投篮分别运行 950 步，再逐步对照记录中的关节目标、广义位置和速度。检查同一仿真版本时也可安装 `mjbatch`，给 `audit` 加 `--physics mjbatch --threads 2`。两个入口共享 MuJoCo 的动力学，比较的是步进实现和流式控制的一致性。

### 500 Hz 接口

时间从初始状态 0 开始计，每步 2 ms。球位为**初始站姿固定坐标系**中的前向距离与高度，篮圈坐标为前向与左向距离，单位均为米。关节按清单排列，单位为弧度。滤波器使用已测得的坐标，目前不进行图像识别。

| 时刻 | 测量与输出 |
|---|---|
| 第 71 到 90 步 | 取 20 个球位样本的均值。若启用偏差估计，用第 1 到 90 步的球位和关节历史估计恒定偏差 |
| 第 90 步 | `policy.onnx` 输入 `[1,4]`，输出 `[1,108,29]`。从第 98 步开始使用绝对关节目标 |
| 第 128 和 173 步 | 分别取截至该步的 20 个状态，使用球位和 11 个关节特征。两次窗口均值连同首段输入构成 30 维特征 |
| 第 173 步 | `correction.onnx` 输出 `[1,25,29]`，从第 181 步开始叠加到剩余目标。两个决策分别预留 16 ms |
| 第 206 步起 | 返回共同收势动作并维持末姿，完整评估到 1.9 s |

使用 `Deployment.camera_filter(CameraProfile(period=10, latency=6))` 可在控制循环外预计算 50 Hz、延迟 12 ms 的两次估计。`controller.step(tick, delivered, joints)` 只接收该时刻已经送达的球位和当前 29 个关节角，无到达时传 `None`。完整的采样、排队、执行和逐步复核见 [g1_basketball.py](../examples/g1_basketball.py)。示例使用精确的模拟位置，带噪声的测试由 `evaluate --cameras` 提供。

30 Hz 和 60 Hz 无法用固定整数控制周期精确表示。`CameraProfile.from_hz(30, latency=6)` 按每一帧的绝对时间向上取整到 2 ms 网格。前五个采样步为 17、34、50、67 和 84，对应到达步为 23、40、56、73 和 90。每帧多出的等待小于 2 ms，长期平均帧率保持 30 Hz。`--phase` 指定首帧相位，单位为控制步。这个模型使用预先确定的时间表，缺包时会报错。

```bash
python examples/g1_basketball.py --bundle "$ROOT/bundle" --rate-hz 30 --latency 6
python examples/g1_basketball.py --bundle "$ROOT/bundle" --rate-hz 60 --latency 6 --phase 2
```

### 只输入关节角和篮圈目标

在已知起始姿态与篮圈相对位置，且没有球位测量时，使用包含 `encoders.npz` 的部署包。`Deployment.controller(target, encoder_only=True)` 创建一次投篮的控制器。调用 `controller.step(tick, joints=q)`，其中 `q` 是当时测得的 29 个关节角。提供球位会被拒绝。真实球位、球速、传输延迟、出手时刻均不传入控制器。仿真仍需初始化球，并保留球轨迹用于核验。

1. 第 1 至 90 步按时记录关节角。若启用扩展分支，利用关节二阶差分估计噪声。抖动不超过 0.18 mrad 且前后偏移估计超过 3.2 mm 时，先做上限为 5.3 mm 的位置估计，换算为首段策略输入。否则使用标定的中心持球位置。
2. 第 130 步使用 26 组关节均值和目标估计执行延迟、剩余持球偏移。提前修正过的投篮还输入已下发的指令。第 138 步起叠加腰和双臂的平滑修正。
3. 第 173 步使用截至此刻的关节历史估计剩余距离误差，第 181 步起应用最后 25 步的修正。三次决策各有 16 ms 提前量。代码与数组共同构成控制器，复制单个 ONNX 文件会缺少反馈逻辑。

```bash
python examples/g1_basketball.py --bundle "$ROOT/bundle" --encoder-only \
  --distance 2.72 --aim-error -0.24 --offset-mm -4.72 -1.66 -1.48
python -m embodiedforge basketball evaluate --bundle "$ROOT/bundle" \
  --encoder-only --output "$ROOT/joint-validation" --record --stress --limits \
  --drives --seed 610823 --trials 256
python -m embodiedforge basketball audit --bundle "$ROOT/bundle" \
  --evaluation "$ROOT/joint-validation"
```

`--encoder-only` 不能与 `--cameras`、`--first-pass-only` 或 `--raw-sensors` 同用。常规扰动中移除球位恒偏组，保留关节噪声和物理扰动。边界试验另测 0.25、0.5 和 0.8 mrad 关节噪声、6 至 20 ms 执行延迟、大持球偏移和 ±4° 朝向误差。`early_adjustments` 记录大偏移分支实际触发次数。

噪声可能使反馈产生过大的关节目标。当某一步的增量超过关节位置余量时，先找出满足整段位置约束的最大公共系数，保持已排队的动作不变，等比例缩小这次修正，最后执行完整目标的硬限位检查。控制器公开 `grip_scale` 和 `release_scale`，正常为 1。`scaled_adjustments` 统计缩小过至少一次修正的投篮数，`min_adjustment_scale` 为该组最小系数。位置修正缩放与电机力矩饱和分别计数。

### 比较相机采样相位

[相位测试](../benchmarks/compare_g1_cameras.py)对同一组随机站位和按时刻生成的测量噪声，逐一测试每个整数控制步的首帧相位。默认覆盖 30、50、60、100 Hz。固定传输延迟为 6 个控制步，指令延迟另计。常规设置与组合设置使用相同的站位、初始球位和随机噪声源。后者换用 630 g 球，接触摩擦改为 0.78，球位恒偏范围从 ±0.2 mm 扩到 ±0.3 mm，并加入 4 ms 指令延迟。

```bash
python benchmarks/compare_g1_cameras.py --bundle "$ROOT/extended" \
  --trials 64 --seed 265175 --latency 6 --output "$ROOT/phases"
```

`summary.json` 中的 `targets_valid_at_every_phase` 逐站位检查，要求该站位在所有测试相位上都达成有效空心。每个频率有不同的相位数，直接比较所有回放次数会让低频组占更高权重。`shots.jsonl` 保存每次回放与初始条件。

### 检查篮圈定位

[定位测试](../benchmarks/compare_g1_localization.py)在相同的初始姿态和真实篮圈下，改变控制器收到的相对距离和方向。两条反馈路径使用相同的目标误差。距离误差与角度误差分别按对称均匀分布抽样。两路都以 500 Hz 获取关节角，带球位模式还以 60 Hz 获取球坐标，延迟 12 ms。第一条命令测试 11 组误差范围。

```bash
python benchmarks/compare_g1_localization.py --bundle "$ROOT/extended" \
  --trials 256 --seed 34987 --output "$ROOT/targets"
python benchmarks/compare_g1_localization.py --bundle "$ROOT/extended" \
  --trials 512 --seed 405821 --combined --output "$ROOT/targets-combined"
```

第二条命令固定叠加 `arm_combined` 组的执行器、球重、摩擦和指令延迟变化。每个站位再随机选择一个首帧相位，并复用该相位比较三种定位条件。结果中 `attempts` 包括控制器拒绝的目标，`rejected` 单独计数。用 `valid_swishes / attempts` 计算包含拒绝次数的有效空心率。详细数值见[定位实测](experiments/g1-basketball-apg-20261224.md#篮圈定位误差)。

### 复核带噪声的在线指令

[在线复核](../benchmarks/audit_g1_stream.py)逐步驱动两个部署控制器。每次投篮按 500 Hz 生成 29 个独立的关节读数，每个关节有标准差为 0.1 mrad 的逐步噪声和标准差为 0.025 mrad 的固定偏差。两路使用相同的站位、角度误差、持球偏移和测量噪声。球位按 60 Hz 采样并排队送达，仅关节角模式不会收到球位。电机指令在 2 个控制步后生效。

```bash
python benchmarks/audit_g1_stream.py --bundle "$ROOT/extended" \
  --seed 127409 --trials 512 --output "$ROOT/stream-check"
```

第二次运行把实际生成的完整关节目标送入计分器，无需策略或估计的篮圈坐标。脚本逐步检查指令完全一致、广义位置和速度最大绝对差不超过 `1e-9`。`summary.json` 含有效空心、力矩饱和、接收帧数和状态差，`shots.jsonl` 保留每次投篮的参数及结果。两次运行使用同一套 MuJoCo 动力学。

## 4. 视频与交互报告

```bash
python -m embodiedforge basketball evaluate --bundle "$ROOT/bundle" \
  --output "$ROOT/first" --first-pass-only --stress --limits --drives \
  --seed 610823 --trials 256
MUJOCO_GL=egl python -m embodiedforge basketball render \
  --evaluation "$ROOT/validation" --output "$ROOT/film" \
  --width 1920 --fps 30 --spot R-Elbow
python -m embodiedforge basketball report --bundle "$ROOT/bundle" \
  --evaluation "$ROOT/validation" --compare "$ROOT/first" \
  --encoders "$ROOT/joint-validation" --film "$ROOT/film" --output "$ROOT/report"
```

`render` 需要外观网格、可用的 MuJoCo 离屏渲染环境、Pillow 和带 libx264 的 FFmpeg。中文标注使用 Noto Sans CJK 字体，缺少字体时回退到英文。`--still-only` 只生成海报。`report` 读取 `--record` 得到的完整轨迹，核对文件摘要和模型身份。`--compare`、`--encoders` 与 `--film` 均可省略。双击 `report/index.html` 即可离线切换站位、拖动时间轴、查看入篮偏差与动作负载。两种反馈模式配对时检查球场、首段模型、种子、样本数与固定动作记录。切换时保留站位与时刻，各自显示对应的轨迹。视频仅与生成它的主评估关联，应保留同目录的媒体文件。

## 5. 物理假设与计分

- [场景定义](../src/embodiedforge/basketball/scene.py) 使用 0.605 kg、半径 0.12 m 的薄球壳，两个半径 45 mm 的手部接触垫和每脚四个球形接触点。篮圈高 3.05 m，内径约 45 cm，由 48 段胶囊体组成。忽略空气阻力。
- [球场配置](../src/embodiedforge/basketball/court.py)由 `--court` 选择。`original` 不求解球网，`bounce` 只改变球与地板的接触。`net`、`tight-net` 加入可变形球网，`arena`、`tight` 同时启用对应的球网和地板回弹。网格与回弹参数是仿真假设。训练梯度只作用在出手和肢体控制阶段，最终命中、穿网和反弹由独立的正向仿真检查。
- [统一参考动作](../src/embodiedforge/basketball/throw.json) 含一份持球姿态和 223 组逆动力学位置目标。所有距离共用这一先验。首段学习双臂 14 个关节的平滑残差。评估时球只在初始化时放置，此后由未受控自由关节运动。
- [接触伴随](../src/embodiedforge/basketball/adjoint.py) 在 MuJoCo 给出的收敛加速度上，对刚体平衡方程 `F(q, v, u, a) = 0` 做隐式微分。反向求解加速度雅可比的转置线性系统，累加状态和控制的梯度。依据 [MuJoCo 约束模型](https://mujoco.readthedocs.io/en/stable/computation/) 处理椭圆摩擦锥。只覆盖当前模型的脚底与地面、掌垫与球的接触。出现额外接触、关节限位或未离手的训练尝试会被拒绝。接触切换点的导数不保证连续。
- 训练损失使用离手后的半隐式欧拉自由飞行过筐估计，还考虑弧高、后旋、速度、关节裕量和球与躯干、手腕、头部的净距。[最终计分](../src/embodiedforge/basketball/replay.py) 运行包含篮板和篮圈的原生仿真。球从上向下完整通过才算命中。空心另要求没有触圈、触板，且球体沿相邻采样点连线扫过篮圈时的最小净距下界为正。
- `motion_valid` 独立检查自身与意外接触、关节范围、速度与力矩限制、双脚承重、足部位移小于 20 mm 和躯干倾角小于 15°。`valid_swishes` 同时满足动作检查和空心条件。`summary.json` 统计每组结果，`shots.jsonl` 保留逐球记录。过筐偏差均值只包含有下降穿越的样本，未过筐的球仍计入命中率分母。
- `max_demand_fraction` 统计全程限幅前需求相对于电机限值的峰值，`max_torque_fraction` 使用实际输出力矩。程序对照原生仿真的电机输出验证计算公式。`shots_with_saturation` 统计至少一个电机触顶的投篮，`valid_swishes_without_saturation` 是通过全部动作检查且没有发生限幅的空心球数。

这些指标描述给定模型与扰动分布。模拟编码器、理想位置伺服、手掌碰撞形状和固定持球姿态都需要在实体系统上另行验证。当前没有实机驱动、姿态恢复、异常卸力或经验证的实时安全控制器。
