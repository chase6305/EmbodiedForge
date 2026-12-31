# G1 投篮与连续指尖承力

解压整个目录，用支持 H.264 的浏览器打开 `index.html`。直接回看片段和三维模型无需安装 Python。所有数据来自仿真。

## 从这三个时刻看接触

1. 打开后停在投篮录像的 15.42 秒，对应这次投篮的 486 毫秒。左手已经卸力，右手食指和中指仍在推球。选择要看的手指，对照可见网格、碰撞体和指尖滑动速度。点“三维剖面”可旋转观察右手。方向键逐帧查看，按住 Shift 每次跳 10 帧。
2. 在“APG 训练过程”中选择“食指离球”，对照固定物理时刻的训练前后画面。选择“权重更新”或点击曲线，可回看保留的迭代参数。曲线只统计 38 个训练样本在抬球阶段的 122 毫秒。
3. 在“左手抓握对比”中选择“左无名指”。开发样本中的指面与篮球已经接触，法向力仍可能过低。承力连续性和几何接触是两个不同的测量值。

回到“投篮与双手慢放”，选右手并点击“看贴球”。录像跳到 9.62 秒，对应掌面最接近球的时刻。右手三指都在承力，掌面和拇指仍分别离球约 5.44 和 5.05 毫米。选择左手后再次点击，可查看左手。点击曲线或切换回指尖力，可以比较同一时刻的读数。

掌面和拇指的间隙取对应可见三角面到球面的最小距离。指面间隙沿球心与指尖碰撞体的接触法线测量。正数表示间隔，负数表示仿真表面重叠。受遮挡的未承力指尖可能没有有效射线，页面会标明遮挡。摩擦滑动速度只在接触时有意义。十指关节固定，控制器驱动 29 个身体关节。手部形状和接触参数未经真机标定。

## 报告和数据

| 文件 | 内容 |
| --- | --- |
| `frozen.json`、`deploy/manifest.json` | 评估前保存的权重、场景、传感器和控制接口 |
| `train/checkpoint.json`、`deploy/*.onnx` | 最终训练权重和四个推理计算图 |
| `history/`、`learning/` | 初始控制器、首阶段逐步权重及后续阶段末动作、训练回放与测量 |
| `corner/` | 左手无名指开发样本与校准前后对比 |
| `shots/`、`all-spots/`、`arena/` | 标准站位投篮视频与含篮网的球场记录 |
| `sensors/hands.csv`、`sensors/shots.json` | 每 2 毫秒的手部法向力和逐球统计。整指力已包含指尖力 |
| `surface/tips.npz`、`surface/run.json` | 逐指间隙、滑动速度、摩擦利用率与接触汇总。按站位、仿真步、手、指排序，只有 visible 为真时指面间隙有效 |
| `grasp/run.json`、`grasp/distances.npz` | 每个站位的掌面与拇指距离、腕部坐标和固定手型的几何限制 |
| `points/points.csv` | 接触点到可见手部的最近距离与整只手的最小有符号间隙 |
| `validation/run.json`、`validation-arena/run.json` | 独立扰动验证与抽样完整球场复核 |
| `reports/geometry.json` | 碰撞体在橡胶手网格内的几何标定 |

从第 30 步到第 165 步前，检查左右手食指、中指和无名指是否有连续 150 毫秒同时超过 0.1 牛。从第 140 步到第 260 步前，检查右手食指和中指是否始终超过 0.1 牛。动作合格且空心与两项指尖检查分开计数。扰动验证采用自由飞行轨迹预测过圈，完整球场另行模拟篮圈接触。

## 在 Linux x86_64 离线重放

使用 CPython 3.12，需有 venv、pip 和兼容的系统运行库。在解压后含有 `SHA256SUMS` 的目录中运行。以下命令设置单线程 CPU 复测。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r pin-runtime.txt wheels/embodiedforge-*.whl
.venv/bin/python -m pip check
.venv/bin/python -I g1_cupped.py . --spot all --sliding --hand-csv replay.csv > replay.json
.venv/bin/python -I -m embodiedforge basketball audit --bundle deploy --evaluation arena
.venv/bin/python -I g1_cupped.py . --spot R-Elbow --delay-ticks 10 --mass 0.63 --friction 0.75 --hand-csv delayed.csv > delayed.json
```

在相同 MuJoCo、ONNX Runtime 和 CPU 条件下可将重放数据与 `sensors/hands.csv` 对照。每次复测选择新的输出文件名。观测截至第 36、52、132、212 步，指令从第 44、60、140、220 步开始，再计入电机队列延迟。这里的离线运行只驱动仿真模型。
