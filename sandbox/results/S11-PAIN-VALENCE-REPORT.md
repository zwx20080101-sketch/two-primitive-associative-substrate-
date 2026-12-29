# S11 痛觉驱动与信用分配报告

日期：2026-11-11

**S11 只检验单步物理 Pain 驱动的三因子赫布可塑性，不代表因果推理能力。**

状态：**HALT(INSUFFICIENT_DANGER_SAMPLES)**

本轮正式 2000 tick 已运行完毕。Pain-D 已修复 S10 的 100% 退化，但
Phase 1 / Phase 2 危险样本分别为 `18 / 26`，均低于预注册的 30，
因此不能把观察到的方向变化升级为 S11 PASS。

## 1. 前置痛觉扫描

扫描配置：

```text
seed：20261105
world.tick：200
Phase 1：tick 1..100，危险源 y=9
Phase 2：tick 101..200，危险带 y=0..2
Phase 2 物理重置：(5, 7)
学习：关闭
```

危险退避真实位移的单步 `abs(delta_pain)`：

```text
n：16
最小值：0.0
中位数：0.0
P90：0.209877
最大值：0.209877
```

全部真实位移：

```text
n：32
均值：0.066744
中位数：0.012346
P90：0.185185
最大值：0.209877
```

最大痛觉收益高于冻结阈值 `0.1`，因此没有触发
`PAIN_GRADIENT_TOO_FLAT`，正式运行获得放行。

## 2. Pain-D 区分度

正式实验的 36 个已结算危险动作：

```text
D=1.0：3
D=0.0：33
正 D 比例：8.3333%
```

按动作：

| 动作 | 已结算 | D=1.0 | 比例 |
|---|---:|---:|---:|
| UP | 17 | 1 | 5.88% |
| DOWN | 18 | 2 | 11.11% |
| LEFT | 1 | 0 | 0% |
| RIGHT | 0 | 0 | 无样本 |

`delta_pain` 分布：

```text
n：36
均值：0.036008
中位数：0.037037
P90：0.086420
P99：0.135802
最大值：0.135802
```

与 S10 的视觉 D 相比，Pain-D 不再在任何移动后自动给出正值。这个结果
证明信号层已有区分度，但不能单独证明学习策略有效。

## 3. 样本与 HALT

```text
Phase 1 危险决策：18 < 30
Phase 2 危险决策：26 < 30
HALT(INSUFFICIENT_DANGER_SAMPLES)
```

危险命令总数为 44：

```text
实际危险退避位移：36
STUCK_AT_BOUNDARY：8
STUCK_AT_CENTER：0
```

8 次边界 STUCK 均未产生学习结算；`44 = 36 + 8` 与预注册的 STUCK
排除规则一致。

## 4. 宏观权重

Phase 1 结束：

```text
V_EDGE -> UP   总和：3.000000，非零边：5
V_EDGE -> DOWN 总和：0.000000，非零边：0
```

Phase 2：

```text
tick 1200：UP=3.000000，DOWN=5.999999
tick 1400：UP=3.000000，DOWN=5.999999
tick 1600：UP=3.000000，DOWN=5.999999
tick 1800：UP=3.000000，DOWN=5.999999
tick 2000：UP=3.000000，DOWN=5.999999
```

终态 DOWN 总和高于 UP，但 1200 tick 以后没有继续增长，因此预注册的
“DOWN 总和严格递增”条件未满足。

宏观条件：

```text
DOWN 总和严格递增：FAIL
终态 DOWN 总和 > UP：PASS
末段 DOWN 比例高于初段：PASS
末段 DOWN 选择率 > 50%：PASS
```

这只是样本不足条件下的描述性结果，不构成宏观适应 PASS。

## 5. 行为分布

```text
Phase 1 末段 801..1000：
  UP=3/3，100%

Phase 2 初段 1001..1200：
  UP=3/10，30%
  DOWN=7/10，70%

Phase 2 末段 1801..2000：
  DOWN=5/5，100%
```

方向行为出现了与地形翻转一致的变化，但总样本仅 18 / 26，不能把这一
现象解释为统计稳定的适应能力。

## 6. 基础设施与位置监控

```text
world.tick：2000 / 2000
EventBus 事件：16883
最大队列积压：15
空队列退出：0
无推进循环：0
fallback_trigger_count：0
DEADLOCK_DETECTED：0
MAX_SIM_TIME：0
最终逻辑时间：204.53s
学习运行峰值内存：18.425507 MiB
扫描 + 正式运行外部耗时：22.5135672s
```

位置监控：

```text
最长同坐标连续段：43 tick
最长同一行连续段：140 tick
AGENT_STUCK_IN_CORNER：未触发
```

Shadow 无动作权限：

```text
action_command：0
world.update：0
```

## 7. 测试与约束

```text
全量回归：163 / 163 PASS
AST wall-clock 扫描：PASS
Pain 连续梯度：PASS
Phase 1 / Phase 2 Pain 翻转：PASS
Pain-D 不读取视觉差值：PASS
STUCK 不结算：PASS
W_MAX 未越界：PASS
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

## 8. 判定

```text
Pain 梯度非平坦：PASS
Pain-D 脱离 100% 退化：PASS
Phase 1 样本 >= 30：FAIL（18）
Phase 2 样本 >= 30：FAIL（26）
Phase 2 DOWN 权重持续增长：FAIL（1200 后平台）
本轮总判定：HALT(INSUFFICIENT_DANGER_SAMPLES)
```

本轮证明的是：

```text
物理 Pain 可以为三因子学习提供非退化 Valence。
```

本轮没有证明：

```text
系统已经完成稳定的宏观极化破除。
系统具备因果推理或自主策略能力。
```

后续若要评价适应能力，应保持 Pain 公式和 D 阈值不变，通过增加观测
机会或重新设计物理环境获得足够样本。不能回填本轮缺失样本，也不能用
已观察到的方向比例替代预注册统计门槛。
