# 可微控制中的对抗域随机化

在仓库根目录安装训练依赖后，运行 CPU 示例。每次运行输出 JSON，可用不同的 `--seed` 重复比较。

```bash
python -m pip install -e '.[train]'
python examples/grad_advdr.py --seed 0 --updates 200 --worlds 64 --horizon 16
```

示例用受限电机驱动带黏性阻力的小车，从静止开始跟踪单位速度。每步以 0.1 秒的步长更新速度，损失为速度误差平方加 0.002 倍的控制量平方，沿时间和环境取均值。每次更新从相同初态开始，策略只观察速度误差。

| 方法 | 训练时的物理参数 |
| --- | --- |
| nominal | 固定在各区间中点 |
| uniform | 所有环境每轮独立均匀采样 |
| adv | 前 20% 更新均匀采样，之后默认一半环境保留参数并每两轮执行一次梯度上升，其余持续均匀采样 |

三组使用相同策略初始化、更新次数和每轮仿真步数。质量范围为 [0.5, 1.8]，阻力系数为 [0.1, 1.0]，电机增益为 [0.65, 1.35]。评估时每个参数取含端点的 5 个等距值，组成 125 个组合。`nominal_loss`、`grid_mean_loss` 和 `grid_max_loss` 分别表示中点、网格平均和网格最大损失，越低越好。网格最大值只代表采样点。调整 `--adv-frac`、`--alpha` 和 `--interval` 时建议同时比较三项指标。

## 提高高损失环境的权重

添加 `--rms` 后，三组训练都先对时间步取平均，得到每个环境的非负损失，再对环境取均方根。评估指标保持原样。对于非零的均方根损失，每个环境的梯度权重与该环境的损失成正比，因此策略会更关注跟踪误差大的环境。这个选择可能牺牲标称表现，默认仍使用算术平均。仅在损失非负时使用此方法，直接对有正负号的回报取均方根会改变优化方向。

用同一个种子分别运行以下两条命令，可以在固定采样方式时比较损失函数，也可以在固定损失函数时比较采样方式。

```bash
python examples/grad_advdr.py --seed 8
python examples/grad_advdr.py --seed 8 --rms
```

## 接入其他可微训练循环

在 [示例](../examples/grad_advdr.py) 中，`Cart` 实现了 [控制器](../src/embodiedforge/learning/adversarial_dr.py) 的两个接口。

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

## 覆盖小车的极端参数组合

```bash
python examples/grad_advdr.py --seed 40 --rms --corners
```

`--corners` 为两种随机化方法各保留最后 8 个环境，覆盖质量、阻力、电机增益上下界的全部组合，预热期也生效。默认 64 个环境时，预热后对抗组为 32 个梯度更新环境、24 个均匀采样环境和 8 个固定顶点环境。此时 JSON 中的 `uniform` 表示 56 个均匀采样环境加 8 个顶点，`nominal` 仍全部使用中点。该选项要求非对抗环境至少有 8 个，默认关闭。

`worst_params` 给出评估网格上损失最大的参数组合。开启顶点覆盖后，评估网格包含训练时明确使用的 8 个顶点，不能将结果解释为对未见顶点的泛化能力。顶点数量随维度指数增长，因此此选项仅用于三参数小车。
