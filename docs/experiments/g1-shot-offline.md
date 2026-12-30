# G1 投篮离线仿真

在 Linux x86-64、CPython 3.12 上重放 16 个站位的投篮。需要 glibc 2.28 或更新版本，以及 Python 的 venv 和 pip。解压后在包含 `SHA256SUMS` 的目录执行以下命令。首次安装和运行都可以断网。

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels -r pin-runtime.txt
.venv/bin/python -m pip check
unset PYTHONPATH EMBODIEDFORGE_G1_XML
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python audit_g1_fine_arena.py . replay --clocks 4 --delays 0 --reference reference.json
```

运行时只使用随包提供的仿真源码、MuJoCo 球场和 ONNX 模型。无需安装项目、训练工具、显卡驱动或机器人 SDK。脚本按原始站位逐球复位，输出目录必须尚未存在。记分和动作信息保存在 `replay/run.json`。每次重新运行请换一个新目录。

## 怎样判断复测通过

命令返回成功，且最后一行显示 `Matched recorded commands, states and outcomes`，表示逐球核对了进入电机队列后的实际指令、每个物理步的机器人与篮球状态、命中、空心和穿网结果。指令和状态按双精度数组的 SHA-256 比较。球网单独记录穿网结果。不同处理器、数学库或求解器产生的浮点差异可能导致摘要变化。省略 `--reference reference.json` 可单独采集结果，建议先检查失败站位和物理时钟。

想比较步长和延迟，重放原来六组球场条件。命令会依次执行 96 球。

```bash
.venv/bin/python audit_g1_fine_arena.py . clocks --clocks 1 2 4 --delays 0 3 --reference reference.json
```

- 控制器始终每 2 毫秒更新一次。每个控制周期积分 4 次就是 0.5 毫秒步长，积分 2 次就是 1 毫秒。只积分 1 次用于观察步长变化。训练使用 2 次和 4 次。
- `q3_s4` 代表额外排队 3 条指令，也就是 6 毫秒，每个控制周期积分 4 次。`q0_s4` 的额外延迟为零。
- 每组的 `shots` 记录独立投篮。`shot.hold.six_n` 是六个指尖在最佳连续 150 毫秒窗口内的最低受力。`shot.hold.pair_n` 是推球阶段右食指和中指中的最低受力。两者单位均为牛顿。训练所用两种步长还记录承力时的球面滑移，见 `shot.slip.through_release_mm`。
- `shot.peak_demand_fraction` 记录最大驱动力矩需求相对限值的比例。达到 1 时视为饱和。所有接触量都用于复测，控制器的输入限于目标位置和各自时刻已获得的关节读数。

## 复测 500 Hz 控制时序

```bash
.venv/bin/python g1_paced.py --bundle deploy --court original --spot all --substeps 4 --delay-ticks 3 > timing.json
```

此命令在无柔性球网的球场按本机时钟运行，对照同步执行和单工作线程推理的结果。它逐步检查指令和状态相等，并报告控制写入、物理步和四次推理的计时。操作系统调度、桌面和其他任务都会影响测量。建议选择空闲时段。

## 适用范围

这是固定橡胶手的仿真模型。手指没有独立执行器。初始球位、接触材料和关节伺服都是仿真假设。部署包只在 MuJoCo 内发送动作，不提供实体硬件控制接口。训练窗口、优化器和渲染用的手部视觉网格保留在原实验目录。带 `--movie` 和 `--surfaces` 的几何审计需在完整仓库执行。

`deploy` 中的四个 ONNX 图与球场 XML、恢复动作、清单需一起使用。`frozen.json` 标识训练来源，`reference.json` 保存球场复测摘要。资源来源和许可见 `notices` 文件夹。
