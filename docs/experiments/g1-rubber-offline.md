# G1 全手投篮的离线回放与复测

解压整个目录，用浏览器打开 `index.html`。视频、曲线和仿真报告都在包内。播放需要浏览器支持 MP4 / H.264。单独取出网页会丢失视频和报告的相对路径。

## 从接球看到出手

1. 在“训练过程”选择“指尖拨球”。左右画面使用同一记训练球，起手姿态、编码器噪声和指令延迟完全相同。延迟可以为零。“加压训练”版本的左侧取第二次校准后的模型，“双臂联训”版本的左侧取联训前的控制器，“双指调力”版本的左侧取双臂联训完成时的控制器。右侧均取最终导出的控制器。侧栏的“整手对照”显示各部位法向力。另外两个按钮分别显示左右画面的指尖，间隙取对应姿态和该球的实际半径。若有“食指离球最远”按钮，可直接查看中指连续承力、食指暂时卸力的片段。
2. 选择“球心视角”，依次看“左手最后承力”和“指尖卸力”。侧栏可以选左右手，点击曲线或拖动滑块定位。用“碰撞体”和“接触剖面”交叉检查同一站位。切换视角时页面会尽量匹配同一个仿真步。
3. 在“完整投篮”看正常速度、远景和慢放。一次出手可能由两三个指尖承担主要压力，手掌与篮球之间可以留有空隙。
4. 若有“交接对照”，点击“切换指令”查看标准右肘位的第 220 步。对照左右画面的右食指、中指、力和间隙。402 到 456 毫秒共 28 个物理步，按钮“上一物理步”和“下一物理步”会跳过视频定格。
5. 若有“留出复测”，先在“原版最近点”和“新版最近点”分别看两条轨迹，再在手部章节切换到两版指尖。两版使用同一初始条件，各自运行到出手，球的轨迹和最接近篮圈的时刻可以不同。页面下方的“常规”和“加压”链接指向两份配对报告。

训练对照和标准球场演示使用不同的起手条件。训练图选择训练集中需要入射修正且修正前预测余量最小的一球，包含中途碰圈或退步的记录。每个保存点重新运行物理仿真。训练图不能用于计算独立测试命中率。报告 `arena/summary.json` 给出标准点位实测，`reports/` 中的扰动试验各自统计。

## 读懂手部接触

- `reports/geometry.json` 保存双手橡胶区域的拟合检查。每手有 23 个碰撞体。检查包含碰撞体到三角面的最小余量、中心线位置和连接关系。腕壳单独建模。
- `distal/distal.npz` 保存四根长指的指尖承力与三维最近距离，维度顺序见同目录 `run.json`。毫米值为正表示分离，为负表示接触模型允许的几何重叠。沿接触法线和沿最近点量得的数值可能不同。
- `reports/shots.json` 的 `hand_csv` 指向完整逐步记录。列名含 `_tip_n` 的是指尖单独的法向力，已包含在对应整指力中。两者不能重复相加。掌部单列。按一步开始时的姿态记录，视频按 50 帧每秒编码，慢放和定格会重复同一物理状态。
- `points/points.csv` 每行表示一个承力部位，`hand_gap_mm` 表示同侧整手到球的最近间隙。检查某根手指时请结合逐指距离与力值。回放界面用 0.1 牛标记承力，原始记录保留更小的力。
- `history/` 包含训练样本、实际动作和保存点指标。若有 `reports/arm/`，可在 `run.json` 查看双臂阶段使用的样本、约束和方向导数检查，`source.json` 标识联训前的策略。若有 `reports/arm/prior/`，其中还保留前一次双臂联训的轨迹和来源。若有 `reports/validation.json` 或 `reports/stress_validation.json`，其中 `final` 为留出出手窗口的自由飞行预测，`arena` 为其中挑选复测的完整投篮。两种统计分母不同。`reports/matched/` 中的两版比较取两边挑选的极端样本并集。四个各 1,024 球的复测组、12,288 球的边界组合及标准 16 球另行报告。

## 离线仿真

需要 Linux x86_64、CPython 3.12、venv、pip 和兼容的系统动态库。下面的命令从解压后有 `SHA256SUMS` 的目录运行。复测无需训练框架或独立显卡。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r pin-runtime.txt wheels/embodiedforge-*.whl
.venv/bin/python -m pip check
.venv/bin/python -I g1_cupped.py . --spot all --sliding --hand-csv replay.csv > replay.json
.venv/bin/python -I -m embodiedforge basketball audit --bundle deploy --evaluation arena
```

复测右肘位时可改变球重、摩擦和指令延迟。以下 10 步延迟对应 20 毫秒。每次生成 CSV 要用新文件名。

```bash
.venv/bin/python -I g1_cupped.py . --spot R-Elbow --delay-ticks 10 --mass 0.63 --friction 0.75 --hand-csv delayed.csv
.venv/bin/python -I profile_g1.py --bundle deploy --court arena --repeats 1 --motor-delay 10
```

`deploy/manifest.json` 列出模型、几何和输入约定。每 2 毫秒执行一步，第 36、132、212 步读取关节历史，对应命令从第 44、140、220 步开始生效。目标在复位时给定，仿真的球路和接触力用于训练与事后核对。机器实测耗时随设备和负载变化。

本包用于 MuJoCo 仿真。G1 有 29 个驱动关节，橡胶手固定在手腕上，无独立手指驱动。球与橡胶的接触参数尚未用实物标定，未连接真实机器人。
