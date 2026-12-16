# 沿墙滑动的扰动恢复实验

在 64 个新种子上，Grad-AdvDR 使用较小的残差初始权重、无扰轨迹后半段加权、策略权重平均和 25% 的对抗环境后，窗口末稳定率从 83.67% 提至 90.52%。其中 52 个种子改善，12 个退化。无扰平均损失从 0.18915 降至 0.18253。以下结果来自 CPU 上的二维可微接触模型，未在硬件或其他任务验证。

[训练与指标说明](../grad-advdr.md) · [下载原始数据与离线交互报告](assets/grad-advdr-recovery-20261214.tar.gz)

解压后打开 `index.html`，可以切换训练配置、查看各个种子的配对变化和 18 种脉冲条件下的末段稳定率。原始 JSONL 每行保存同一种子的两个策略。汇总与交互报告均由原始结果生成，报告使用保留八位小数的数值。

## 配对设计

实验使用训练代码 `a20acb8`、Torch 2.13.0+cu130 的 CPU 路径和单线程执行。筛选阶段与正式对比使用不同的种子。正式对比使用种子 200 至 263，每个配置和方法都保留全部 64 个种子。每轮 64 个环境，每个环境 32 步。每个策略只训练一次，完成后按相同顺序评估。

- 每个配置内，两种方法的初始权重与脉冲计划相同。重采样使用独立生成器，维持普通环境采样对齐。每组都保留 16 个固定顶点，表中的均匀组还含 48 个均匀环境。25% 对抗组在预热后含 16 个对抗环境、32 个均匀环境和 16 个顶点。
- 标准网格在 625 个参数组合上测试第 8、16、24 步的 8、14、18 N 单步脉冲。内部复测使用另一组 256 个内部点和第 12、20、28 步的 10、16、20 N 脉冲。每套测试内九个条件等权平均。内部复测同时改变了多个因素，无法单独估计某个变化的影响。
- 每次脉冲后观察 16 步，共 0.32 秒。连续三步接触力和速度同时满足 2 ± 0.4 N 与 −0.12 ± 0.04 m/s 即计为曾恢复。末段稳定要求最后三步均满足上述条件。无扰最坏损失先逐种子取 625 个网格点的最大值，再跨种子平均。
- 基准使用 50% 对抗环境。加权平均方案改为 25%，并给无扰轨迹后半段增加两倍跟踪误差权重，在线平均最后 40 轮的策略参数。小初始化方案在此基础上把输出层初始权重缩至 10%，输出偏置清零。每个配置中的两种方法均使用相同的训练选项，对抗占比只对 Grad-AdvDR 生效。

## 120 轮训练结果

| 配置 | 方法 | 无扰平均损失 ↓ | 无扰最坏损失 ↓ | 曾恢复 ↑ | 末段稳定 ↑ | 内部复测末段稳定 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 基准 | 均匀 | 0.18583 | 0.36237 | 85.28% | 80.09% | 85.61% |
| 基准 | 对抗 | 0.18915 | 0.32254 | 89.13% | 83.67% | 90.20% |
| 加权平均 | 均匀 | 0.17561 | 0.34494 | 92.94% | 89.29% | 94.38% |
| 加权平均 | 对抗 | 0.18382 | 0.32294 | 91.95% | 88.52% | 93.32% |
| 小初始化 | 均匀 | 0.17998 | 0.34737 | 92.23% | 88.20% | 93.37% |
| 小初始化 | 对抗 | 0.18253 | 0.31908 | 93.75% | 90.52% | 95.65% |

相对基准对抗组，小初始化对抗组的标准末段稳定率提高 6.85 个百分点，配对标准误为 1.47 个百分点。内部复测提高 5.44 个百分点，配对标准误为 1.37 个百分点。无扰最坏损失的差值为 −0.00346，配对标准误为 0.00510，这一指标没有显示出稳定的改善。多项训练设置同时变化，不能把全部收益归因于单项改动。

采用相同的小初始化设置时，对抗组相对均匀组的标准末段稳定率提高 2.33 个百分点，配对标准误为 0.81 个百分点。无扰最坏损失降低 8.14%，有 53 个种子改善，代价是无扰平均损失高 1.42%。加权平均均匀组的无扰平均损失更低，末段稳定率与小初始化对抗组只相差 1.24 个百分点，配对标准误为 1.01 个百分点。若更看重无扰平均表现，加权平均均匀组也值得考虑。

### 短暂失去接触的情况

窗口末达标不能保证全程接触。检查原始 `cases` 中的 `pulse_separation_rate`，按九个标准条件与 64 个种子等权平均，基准对抗组有 53.41% 的轨迹在脉冲后至少一步接触力为零，小初始化对抗组为 53.54%。两组的平均限时恢复时间分别为 221.33 ms 和 214.58 ms，未恢复的轨迹按 320 ms 计。改善主要体现在受扰后重新稳定，短暂失去接触仍很常见。

第 16 步施加 18 N 是小初始化对抗组末段稳定率最低的标准条件。该条件下 89.96% 的轨迹曾出现零接触力，84.80% 的轨迹最终连续三步达标。这两个比例的分母都是该条件下的全部轨迹，可以同时发生。对要求持续接触的任务，仍需单独约束接触中断。

### 延长观察窗口

针对第 16 步的 18 N 脉冲，把观察窗口从 16 步延长到 32 步（0.64 秒）。使用相同的 64 个种子重新训练，对每份策略核对前 16 步的恢复指标，均与原始记录一致。这是针对已知困难条件的补充分析，单独报告，未计入上表或数据包的九条件均值。

| 对抗组 | 前 16 步平均零接触时长 | 第 16 步末段稳定 | 第 32 步末段稳定 | 从原窗口最后三步起一直达标 |
| --- | ---: | ---: | ---: | ---: |
| 基准 | 109.71 ms | 79.37% | 87.96% | 75.13% |
| 小初始化 | 111.64 ms | 84.80% | 92.04% | 81.31% |

最后一列要求脉冲后第 14 至 32 个采样点全部达标，分母为所有轨迹。小初始化组在这一项上提高了 6.18 个百分点，但首次窗口内累计的零接触时长没有缩短。以下代码按种子复测这四项指标，`cfg` 可由下方复现命令生成的 JSONL 记录构造。

```python
import argparse
import json
from statistics import fmean

import torch
from examples.grad_advdr import fit_policy, parameter_grid, recovery_metrics

torch.set_num_threads(1)
for name in ("baseline", "small"):
    results = []
    with open(f"runs/grad-advdr/replication/{name}.jsonl") as source:
        for line in source:
            row = json.loads(line)
            cfg = argparse.Namespace(**row["config"])
            rng = torch.Generator().manual_seed(cfg.reseed_seed)
            env, policy, _ = fit_policy("adv", cfg, reseed_generator=rng)
            with torch.no_grad():
                grid = parameter_grid(env)
                env.set_physics_params(dict(zip(env.physics_param_bounds(), grid.T, strict=True)))
                pulses = torch.zeros(48, len(grid))
                pulses[16] = 18
                forces, speeds = [], []
                env.losses(policy, len(grid), 48, pulses=pulses, force_trace=forces, speed_trace=speeds)
                f, v = torch.stack(forces)[16:], torch.stack(speeds)[16:]
                original = row["adv"]["cases"][5]
                assert original["step"] == 16 and original["newtons"] == 18
                for key, value in recovery_metrics(f[:16], v[:16], env).items():
                    assert original[key] == value
                ok = ((f - env.target_force).abs() <= 0.4) & ((v - env.target_speed).abs() <= 0.04)
                results.append([
                    320 * (f[:16] <= 0).float().mean().item(),
                    *[window.all(0).float().mean().item() for window in (ok[13:16], ok[-3:], ok[13:])],
                ])
    print(name, [fmean(column) for column in zip(*results, strict=True)])
```

## 训练预算

保持小初始化和 25% 对抗占比，平均最后约三分之一的权重，预热占训练轮次的五分之一。下表为同一批 64 个种子的 Grad-AdvDR 结果。预算对比属于在同一批数据上的后续分析。六种训练配置、两种方法共得到 768 份独立训练的策略，各配置之间按种子配对。

| 轮次 | 平均末尾轮数 | 无扰平均损失 ↓ | 无扰最坏损失 ↓ | 末段稳定 ↑ | 内部复测末段稳定 ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 27 | 0.18721 | 0.33171 | 89.69% | 95.17% |
| 100 | 33 | 0.18555 | 0.32289 | 89.64% | 94.99% |
| 120 | 40 | 0.18253 | 0.31908 | 90.52% | 95.65% |
| 160 | 53 | 0.18405 | 0.31634 | 87.67% | 93.00% |

优先考虑平均末段稳定率时，这组实验支持使用 120 轮。80 轮节省三分之一的训练步数，标准末段稳定率低 0.84 个百分点，配对标准误为 0.57 个百分点。160 轮的无扰最坏损失略低，末段稳定率均值却比 120 轮低 2.85 个百分点。尽管有 35 个种子改善，部分种子的退化幅度较大。不同预算同时改变预热轮数、对抗更新数和平均窗口长度，结果不能单独归因于训练时长。

## 复现

在仓库根目录安装项目和 Torch 后串行运行。每条命令需要新的输出路径。也可以分批运行，汇总脚本会检查种子是否重复，跨配置比较时还会检查种子集合是否一致。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out=runs/grad-advdr/replication
common=(--first-seed 200 --seeds 64 --check-interior)
steady=(--adv-frac 0.25 --clean-tail-weight 2)
python -m benchmarks.grad_advdr_recovery "${common[@]}" --output "$out/baseline.jsonl"
python -m benchmarks.grad_advdr_recovery "${common[@]}" "${steady[@]}" --average-last 40 --output "$out/steady.jsonl"
for spec in short:80:27 mid:100:33 small:120:40 long:160:53; do
  IFS=: read -r name updates last <<< "$spec"
  python -m benchmarks.grad_advdr_recovery "${common[@]}" "${steady[@]}" --small-residual-init --updates "$updates" --average-last "$last" --output "$out/$name.jsonl"
done
python -m benchmarks.grad_advdr_summary "$out/small.jsonl" --baseline "$out/baseline.jsonl"
```

同机资源繁忙时请分批执行，遵守本地重任务锁和资源预留约定。公开数据包中每个配置使用 4 批连续的 16 个种子，按编号合并。
