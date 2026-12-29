# S15 Hunger 反惯性与路径缩短报告

日期：2026-11-12

**S15 只检验反惯性 Hunger 调度与三因子赫布可塑性，不代表因果推理能力。**

状态：**FAIL(NO_TOP5_MACRO_CROSSOVER)**

完整 10500 tick 已运行。反惯性机制显著降低了边界 STUCK，并把 Phase 2
正 D 提升到 45；但最终 DOWN Top-5 仍未超过 UP，因此主判据 FAIL。

## 1. Phase 1 事件窗口

```text
事件窗口：30 / 30
首个事件 tick：1122
末个事件 tick：2372
UP：18/30，60.00%
DOWN：5/30，16.67%
LEFT：5/30，16.67%
RIGHT：2/30，6.67%
```

Phase 1 累计危险决策：70。

## 2. Hunger 反惯性调度

```text
Hunger 请求：284
Hunger 真实移动：196
  安全区移动：149
  危险区移动：47

80% 加权随机分支：242
20% argmax 分支：42
实际随机占比：85.21%
```

比 S14：

```text
Hunger 移动：113 → 196
STUCK_AT_BOUNDARY：417 → 105
```

方向移动：

```text
UP=37, DOWN=43, LEFT=53, RIGHT=63
```

STUCK 衰减：

```text
stuck_count 增量：96
连续两次真实移动后清零：45
终态各方向 stuck_count：UP=0, DOWN=0, LEFT=0, RIGHT=0
```

反惯性机制确实打破了 S14 的边界死锁，且没有永久封禁任何方向。

## 3. 危险决策归因

```text
危险决策总数：243
  VISUAL_DIFFERENCE：194
  HUNGER：49
```

安全区 Hunger 决策 235 次，不计危险样本、不结算 D。

## 4. D 信号

```text
已结算危险动作：224
D=1.0：88
D=0.0：136
正 D 比例：39.29%
```

按动作：

| 动作 | 已结算 | D=1.0 | 比例 |
|---|---:|---:|---:|
| UP | 104 | 43 | 41.35% |
| DOWN | 57 | 44 | 77.19% |
| LEFT | 36 | 1 | 2.78% |
| RIGHT | 27 | 0 | 0.00% |

按触发源：

| 触发源 | D 事件 | 正 D | 比例 |
|---|---:|---:|---:|
| VISUAL_DIFFERENCE | 177 | 77 | 43.50% |
| HUNGER | 47 | 11 | 23.40% |

Phase 2 正 D：

```text
45 >= 18：PASS
```

## 5. Top-5 主指标

```text
tick 2500：
  UP Top-5=8.305714
  DOWN Top-5=0.0

tick 5000：
  UP Top-5=8.305714
  DOWN Top-5=2.824033

tick 6400：
  UP Top-5=8.305714
  DOWN Top-5=6.804609

tick 10500：
  UP Top-5=8.305714
  DOWN Top-5=6.804609
```

```text
Top-5 crossover：未发生
```

最大单边权重双方均为 `10.0`，已饱和。

总权重参考：

```text
UP：70.257138
DOWN：75.979701
```

DOWN 的参考总和已超过 UP，但主判据 Top-5 平均数没有反超，不能判 PASS。

## 6. 行为分布

```text
Phase 2 初段 2501..3000：
  UP=12/26，46.15%
  DOWN=1/26，3.85%
  LEFT=10/26，38.46%
  RIGHT=3/26，11.54%

Phase 2 末段 10001..10500：
  UP=4/12，33.33%
  DOWN=1/12，8.33%
  LEFT=3/12，25.00%
  RIGHT=4/12，33.33%
```

反惯性探索分散了方向，但没有形成稳定的 DOWN 行为偏好。

## 7. 移动、覆盖与权重

```text
全部真实移动：1310
  UP=354, DOWN=351, LEFT=304, RIGHT=301

随机游走：937
危险退避：224
Hunger：196

STUCK_AT_BOUNDARY：105
STUCK_AT_CENTER：0
覆盖格数：100 / 100
最长同坐标连续段：104 tick
AGENT_STUCK_IN_CORNER：未触发
```

权重：

```text
更新次数：270
非零边：93
均值：1.572439
中位数：0.758750
方差：5.639201
最大权重：10.0
W_MAX 饱和：是
```

## 8. 前置扫描

```text
seed：20261109
world.tick：200
Hunger 请求：8
Hunger 移动：6
加权随机分支：8
argmax 分支：0
方向：UP=0, DOWN=2, LEFT=3, RIGHT=1
STUCK 增量：0
最大危险退避 |delta_pain|：0.125
覆盖格数：30 / 100
```

扫描首次覆盖了 Hunger 分支，并确认没有边界死锁。

## 9. 基础设施

```text
world.tick：10500 / 10500
EventBus 事件：89988 / 250000
最大队列积压：15
空队列退出：0
无推进循环：0
fallback_trigger_count：0
DEADLOCK_DETECTED：0
MAX_SIM_TIME：0
最终逻辑时间：1200.41s / 1500s
扫描内存峰值：2.037752 MiB
正式运行内存峰值：91.349186 MiB
扫描 + 正式运行外部耗时：311.8699023s
```

Shadow：

```text
快照：10500
方向决策：478
action_command：0
world.update：0
均匀性 p=0.058698
```

## 10. 测试

```text
全量回归：169 / 169 PASS
AST wall-clock 扫描：PASS
S15 Pain 平台与 Hunger 增量：PASS
Hunger 安全区不学习：PASS
Hunger 危险区可结算 D：PASS
事件窗口 deque：30 / 30
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

## 11. 判定

```text
Phase 1 累计危险决策 >= 30：PASS（70）
Phase 1 最后 30 事件基线：PASS（30 / 30）
Phase 2 正 D >= 18：PASS（45）
Hunger 边界死锁改善：PASS（417 → 105）
Top-5 DOWN > UP：FAIL（6.804609 < 8.305714）
Top-5 crossover：未发生
行为稳定转向 DOWN：FAIL
本轮总判定：FAIL(NO_TOP5_MACRO_CROSSOVER)
```

本轮证明了：

```text
反惯性探索能显著降低 Hunger 边界 STUCK；
Hunger 转化率和 Phase 2 正 D 显著增加；
安全区移动没有污染 D。
```

本轮没有证明：

```text
反惯性探索能够形成稳定的 DOWN 行为偏好；
Top-5 宏观指标能够再次完成反超。
```
