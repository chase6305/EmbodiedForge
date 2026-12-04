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
