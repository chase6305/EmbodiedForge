# 可微仿真与解析策略梯度

核心 CPU 环境的 `reach`、`hold` 都支持解析策略梯度（APG）。一个动作会影响后续状态、奖励和后续动作，训练时对整段轨迹反向传播。建议先用 `torch`，再用另一后端评估同一策略。需要关节和接触时，见 [G1 投篮训练与仿真部署](basketball.md)。

## 训练、评估和续训

```bash
pip install -e '.[train]'
python -m embodiedforge plan --physics torch --task reach
python -m embodiedforge train --algorithm apg --physics torch --task reach \
  --num-envs 32 --updates 80 --horizon 100 --output runs/reach-apg
python -m embodiedforge evaluate --physics numpy --steps 200 \
  --checkpoint runs/reach-apg/checkpoint.pt
python -m embodiedforge train --algorithm apg --resume runs/reach-apg \
  --updates 10 --output runs/reach-apg-next
python -m embodiedforge train --algorithm shac --physics torch --task hold \
  --num-envs 32 --horizon 64 --updates 100 --output runs/hold-shac
```

训练输出目录必须是新目录。默认算法仍为 PPO。新建命令行训练时，APG 默认展开 `max_steps`，SHAC 默认展开 `min(64, max_steps)`。每次更新后保留物理状态并切断计算图。展开长度和环境数都会影响峰值内存。续训需指定相同算法，`--updates` 是新增更新数，恢复策略和 Adam，重新初始化环境和随机数。未指定 `--horizon` 时保留快照中的窗口长度。目录续训核对已发布快照的 SHA-256。评估可沿用 `--output` 记录轨迹。

`run.json` 记录算法、梯度来源、进度和校验和，`training-runtime.json` 记录实际实现，`metrics.jsonl` 包含策略损失、裁剪前梯度范数、平均步奖励和已完成回合的成功率。SHAC 额外记录价值损失。

### 导出核心策略

`export` 读取核心 APG、SHAC 或 PPO 训练目录，也可以直接指定 `checkpoint.pt`。导出的是确定性策略。图中包含动作缩放与限幅，输入 `proprio` 是 `[N, D]` 的 float32 矩阵，输出 `action` 为 `[N, 1, 2]`。`N` 可随活跃环境数变化，`D` 在 `reach` 中为 6，在 `hold` 中为 4。投篮任务使用独立的 [basketball export](basketball.md)。

```bash
python -m pip install -e '.[export]'
python -m embodiedforge export --checkpoint runs/reach-apg --output runs/reach-onnx

# 仅在推理环境安装运行依赖
python -m pip install -e '.[onnx-runtime]'
python -m embodiedforge evaluate --checkpoint runs/reach-onnx --physics numpy \
  --num-envs 64 --steps 200
```

推理时保留 `actor.onnx` 和 `manifest.json`。加载器对照模型中的任务、场景、动作单位、控制周期和张量布局，并检查文件摘要。明确指定 `--physics numpy` 可以在没有训练引擎和 PyTorch 的 CPU 上运行。恢复训练仍需保留带优化器的原始检查点。

<a id="engines"></a>

## 引擎支持范围

`plan` 和 `doctor` 在计划中报告 `physics_gradient`。这个字段描述可微环境使用的梯度路径。普通 `VectorEnv.step` 仍返回 NumPy 快照。

| 后端 | 核心任务中的前向 | 核心任务中的反向 |
|---|---|---|
| `torch` | PyTorch 张量半隐式欧拉积分 | `torch_autograd`，直接对积分过程求导 |
| `numpy` | NumPy 参考积分器 | `planar_analytic`，下述解析导数 |
| `mujoco` | MuJoCo 两个滑动关节和电机 | `planar_analytic` |
| `mjbatch` | 批量 MuJoCo | `planar_analytic` |
| `mjx` | MuJoCo 3.11.0 的 MJX-JAX，`jax.vmap` 并行多环境 | `mjx_jax_vjp`，在 CPU 上以双精度重算控制周期并调用 `jax.vjp` |
| `newton` | Newton 1.6.0rc1 的 SolverSemiImplicit，CPU 粒子 | `warp_tape`，每个子步均由 Warp 求导，物理状态为 float32 |
| `genesis` | Genesis World 1.7.0，禁用碰撞、重力和约束的自由刚体 | `genesis_rigid_autograd`，用保存的状态和控制重算一个周期，以 PyTorch 调用刚体求解器的原生反向传播 |

`numpy`、`mujoco` 和 `mjbatch` 保留各自的前向输出。设控制周期为 Δt，子步数为 n，恒力为 F，质量为 m。半隐式欧拉的速度增量为 Δt F/m，位置增量为 Δt v + Δt²(n+1)F/(2nm)。反向按这两个表达式计算向量与雅可比矩阵的乘积，仅适用于当前无接触、无阻尼、无重力的点质量场景。更换动力学时必须一起更换导数并验证。

各后端按需安装，`torch` 与 `numpy` 只需要 `.[train]`。例如在 Python 3.12 环境中单独引入 MJX 或 Newton，分别运行 `python -m pip install -e '.[train,mjx]'` 或 `python -m pip install -e '.[train,newton]'`。`mjbatch` 可用 `EMBODIEDFORGE_MJBATCH_THREADS=2` 限定核心环境的线程数。G1 投篮命令改用显式 `--threads`。

[Genesis World 1.7.0](https://pypi.org/project/genesis-world/1.7.0/) 建议单独使用 Python 3.12 环境，安装 `python -m pip install -e '.[genesis]'`。运行 `QD_NUM_THREADS=1 python -m embodiedforge doctor --physics genesis` 可检查包版本。第一次构建场景和首次反向都需要编译，建议保留本地缓存。Genesis 的运行时在进程内共享，本适配器使用 CPU 双精度，并只释放自己创建的场景。若应用已用其他设备或精度初始化 Genesis，请使用独立进程。

### 选择接触求解器时的限制

- [Newton 求解器矩阵](https://newton-physics.github.io/newton/1.6.0/solvers/index.html) 对 SemiImplicit 和 Featherstone 标注了基础可微支持。SolverMuJoCo、XPBD、Kamino 等没有同样的梯度支持。本仓库实际接入的是 [SemiImplicit 的 Warp Tape 路径](newton.md)。
- [Genesis 的可微模式](https://genesis-world.readthedocs.io/en/latest/user_guide/configuration/differentiable_simulation.html) 允许对部分刚体输入和状态反传。椭圆摩擦锥和部分碰撞路径受限，本项目的投篮接触模型不能直接照搬。
- [MuJoCo 的 mjd_transitionFD](https://mujoco.readthedocs.io/en/latest/APIreference/APIfunctions.html#mjd-transitionfd) 可数值估计一步状态转移的雅可比矩阵。当前训练只使用反向传播或解析导数，中心差分用于独立校验。
- [MJX 3.11 文档](https://mujoco.readthedocs.io/en/3.11.0/mjx.html) 区分支持自动微分的 MJX-JAX 和不支持自动微分的 MJX-Warp。`physics=mjx` 选用 JAX 实现。

[G1 投篮](basketball.md) 为 MuJoCo 和 mjbatch 单独实现了带足底和手球接触的隐式微分。[双臂随挥与后旋实验](experiments/g1-touch-20261225.md)给出了两种后端的独立复训、动作复算和离线控制器。求导只覆盖对应的接触分支，不能直接推广到任意 MJCF。Go1、H1、Microduck 和各外部 SDK 的训练器保持独立。

下列项目仅用于选型参考，当前没有注册为核心物理后端。

| 项目 | 判断依据 |
|---|---|
| [Isaac Lab](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/concepts/physics_backends.html) | 同一框架可以选择不同物理后端。需要按具体任务、求解器和输入到损失的梯度链逐项验证。仓库现有 Isaac Lab 工作流没有接入这里的 APG |
| [Brax](https://github.com/google/brax) | JAX 可微物理与 APG 研究范例。项目主页已标注停止维护，这里直接接入 MJX-JAX |
| [Drake](https://drake.mit.edu/pydrake/pydrake.multibody.plant.html) | MultibodyPlant 有自动微分接口。使用 SAP 求解器和 AutoDiffXd 时，含接触的约束系统有明确限制 |

## 张量接口

```python
import torch
from embodiedforge import Config
from embodiedforge.differentiable import DifferentiableEnv

with DifferentiableEnv(Config(physics="torch", num_envs=2)) as env:
    force = torch.zeros(2, 2, requires_grad=True)
    first = env.step(force)
    second = env.step(-0.1 * first.observation[:, :2])
    gradient, = torch.autograd.grad(second.reward.sum(), force)
    print(gradient)
```

动作是形状为 `[N, 2]` 的 CPU 浮点张量，范围为 [-1, 1] 牛顿。状态和奖励保留双精度，策略使用单精度。成功、越界和时间上限是离散事件，梯度不穿过事件判断。完成行冻结，后续奖励为零，`env.reset([0])` 只切断第 0 行历史。直接使用接口时可调用 `env.detach()` 限制展开长度。

APG 对窗口内折扣奖励总和直接反传。SHAC 采用确定性短时域 actor-critic 变体，在窗口末尾和超时前的最终观测上附加价值估计，真实终止不附加。策略通过价值网络的输入求导，价值网络用分段多步回报作监督目标。每个新回合重新从折扣权重 1 开始。两者都使用有界确定性策略和梯度裁剪。Python 调用可通过 `embodiedforge.apg.APGConfig` 设置折扣、学习率、梯度上限和模型种子。

## 检验梯度和训练效果

`python -m pytest -q tests/test_apg.py` 对照两任务的前向结果与多步中心差分梯度，也会测试局部重置、冻结、续训和跨后端评估。缺少的可选引擎会跳过。

要比较相同采样预算下的 APG 和 SHAC，可用以下命令。每次训练 32 个环境、204800 次状态转移。APG 用 100 步窗口更新 64 次，SHAC 分别用 64 步更新 100 次、32 步更新 200 次。测试加载最终快照，在相同的 512 个独立 NumPy 环境中各运行一个回合，提前结束的行冻结。初始和最终成功数、平均回报、种子和快照校验和写入 `comparison.jsonl`。

```bash
python benchmarks/compare_apg.py --output runs/apg-budget
# 按需安装对应的 extras 后可以指定多个引擎
EMBODIEDFORGE_MJBATCH_THREADS=2 python benchmarks/compare_apg.py \
  --physics torch numpy mujoco mjbatch mjx newton --tasks reach \
  --seeds 0 --output runs/apg-engines
QD_NUM_THREADS=1 python benchmarks/compare_apg.py \
  --physics genesis --tasks reach --seeds 0 --output runs/apg-genesis
```

使用上面第一条命令，训练种子 0、1、2，测试种子 761493、761494、761495。下表是每种设置合计 1536 个测试回合的成功率。到达目标需要同时满足距离和速度阈值。短窗口内看到的减速过程更少。

| 任务 | APG 100 步 | SHAC 64 步 | SHAC 32 步 |
|---|---:|---:|---:|
| `reach` | 69.21% | 71.35% | 45.90% |
| `hold` | 98.63% | 97.40% | 59.51% |

把 `--tasks reach` 改成 `--tasks reach hold` 可在每个后端运行两项任务。固定训练种子 0 时，七个后端分别训练后在同一组 NumPy 初始状态上测试，三种设置的 `reach` 成功数分别为 352、373、231，`hold` 分别为 506、506、303，每项分母均为 512。相同成功数只说明这组试验结果吻合，浮点精度、速度和支持的动力学仍有区别。

比较脚本支持 `--export`，安装 `.[export]` 后可生成每个模型的 ONNX 部署包并做同批回合复测。此次另用独立 CPU 推理环境复测 54 个模型，包含七个后端的种子 0 和 PyTorch 的两个附加种子。共运行 27,648 回合，54 组成功数与检查点一致，导出检查中最大动作绝对误差为 4.92 × 10⁻⁷。见 [逐模型结果](experiments/apg-engines-20261224.jsonl)。
