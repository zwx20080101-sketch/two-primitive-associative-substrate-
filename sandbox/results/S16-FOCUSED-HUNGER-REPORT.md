# S16 S13 引擎与事件基线复现报告

日期：2026-11-12

**S16 只验证集中式 Hunger argmax、事件窗口基线与三因子赫布可塑性，不代表因果推理能力。**

状态：**PASS**

完整 10500 tick 已达到全部预注册主判据：

```text
Phase 1 事件窗口：30 / 30
Phase 2 正 D：93 >= 18
Phase 2 末段 DOWN Top-5 > UP Top-5
首次 crossover：tick 4682
```

同时必须记录：边界 STUCK 仍很高，Top-5 PASS 不是动作效率改善带来的。

## 1. Phase 1 事件窗口

```text
事件数量：30 / 30
首个事件 tick：951
末个事件 tick：2461
UP：30/30，100%
DOWN：0
LEFT：0
RIGHT：0
```

Phase 1 累计危险决策：61。

## 2. 动作调度

危险决策：

```text
80% argmax
20% ε-greedy
```

Hunger：

```text
100% STUCK 加权 argmax
Hunger 请求：1439
STUCK-adjusted argmax：1297
零权重回退随机：142
```

Hunger 真实移动：200

```text
安全区：130
危险区：70
方向：UP=85, DOWN=48, LEFT=38, RIGHT=29
```

STUCK：

```text
STUCK_AT_BOUNDARY：1393
方向 STUCK 增量：1393
账务一致性：PASS
连续有痛觉变化的移动后清零：47
终态 stuck_count：
  UP=0, DOWN=1, LEFT=40, RIGHT=5
```

这说明 100% argmax 虽让权重集中，却没有换来动作效率；边界撞墙远高于
S14/S15。STUCK 清零条件本身有效，但不足以消除旧惯性。

## 3. D 信号

```text
已结算危险动作：203
D=1.0：141
D=0.0：62
正 D 比例：69.46%
```

按动作：

| 动作 | 已结算 | D=1.0 | 比例 |
|---|---:|---:|---:|
| UP | 93 | 48 | 51.61% |
| DOWN | 94 | 93 | 98.94% |
| LEFT | 11 | 0 | 0.00% |
| RIGHT | 5 | 0 | 0.00% |

Phase 2 正 D：

```text
93 >= 18：PASS
```

## 4. Top-5 主指标

```text
tick 2500：
  UP Top-5=7.159999
  DOWN Top-5=0.0

tick 4000：
  UP Top-5=7.159999
  DOWN Top-5=6.570590

tick 5000：
  UP Top-5=7.159999
  DOWN Top-5=7.571067

tick 7000：
  UP Top-5=7.159999
  DOWN Top-5=9.062379

tick 10500：
  UP Top-5=7.159999
  DOWN Top-5=9.673301
```

首次反超：

```text
tick 4682
UP Top-5：7.159999
DOWN Top-5：7.237257
```

终态：

```text
DOWN Top-5 > UP Top-5：PASS
```

参考总权重：

```text
UP：47.999991
DOWN：140.491618
```

最大单边权重：

```text
UP：8.699998
DOWN：10.0
```

## 5. 行为分布

```text
Phase 2 初段 2501..3000：
  UP=13/15，86.67%
  DOWN=0
  LEFT=2/15，13.33%

Phase 2 末段 10001..10500：
  UP=1/8，12.50%
  DOWN=7/8，87.50%
```

稳定 DOWN 行为偏好形成。

## 6. 移动与权重

```text
全部真实移动：1128
  UP=325, DOWN=322, LEFT=240, RIGHT=241

随机游走：795
危险退避：203
Hunger：200

STUCK_AT_CENTER：0
覆盖格数：88 / 100
最长同坐标连续段：51 tick
AGENT_STUCK_IN_CORNER：未触发
```

权重：

```text
更新次数：422
非零边：88
均值：2.141950
中位数：1.000000
方差：7.048036
最大权重：10.0
W_MAX 饱和：是
```

## 7. 前置扫描

```text
seed：20261110
Hunger 请求：8
Hunger 移动：7
危险区 Hunger：3
零权重回退随机：8
最大危险退避 |delta_pain|：0.142857
覆盖格数：23 / 100
```

扫描没有边界 STUCK 账务不一致。

## 8. 基础设施

```text
world.tick：10500 / 10500
EventBus 事件：95387 / 250000
最大队列积压：15
空队列退出：0
无推进循环：0
fallback_trigger_count：0
DEADLOCK_DETECTED：0
MAX_SIM_TIME：0
最终逻辑时间：1706.09s / 3000s
扫描内存峰值：2.001656 MiB
正式运行内存峰值：100.155451 MiB
扫描 + 正式运行外部耗时：583.731245s
```

Shadow：

```text
快照：10500
方向决策：1611
action_command：0
world.update：0
```

## 9. 测试

```text
全量回归：171 / 171 PASS
AST wall-clock 扫描：PASS
STUCK 清零必须包含 delta_pain 变化：PASS
STUCK-adjusted Hunger argmax：PASS
STUCK 账务一致性：PASS
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

## 10. 判定

```text
Phase 1 累计危险决策 >= 30：PASS（61）
Phase 1 最后 30 事件基线：PASS（30 / 30）
Phase 2 正 D >= 18：PASS（93）
STUCK 账务一致性：PASS
Top-5 DOWN > UP：PASS（9.673301 > 7.159999）
首次 crossover：tick 4682
本轮总判定：PASS
```

本轮证明了：

```text
在只增不减、正向 D 和 20% ε-greedy 约束下，
Phase 2 可以形成集中且可反超的 DOWN Top-5 权重，并产生稳定的 DOWN 行为偏好。
```

本轮没有证明：

```text
Hunger 动作效率已经健康；
系统具备因果推理能力。
```

边界 STUCK 仍为 1393，后续若关注行动效率，应作为独立问题研究，不能
因此回写或否定本轮已预注册的 Top-5 PASS。
