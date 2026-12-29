# S14 事件窗口与 Hunger 探索报告

日期：2026-11-12

**S14 只检验事件窗口基线与 Hunger 驱动的三因子赫布可塑性，不代表因果推理能力。**

状态：**FAIL(PHASE2_POSITIVE_D_BELOW_TARGET)**

完整 10500 tick 已运行。事件窗口基线修复成功，Phase 1 最后 30 个危险
事件完整取齐；但 Phase 2 只有 9 次正 D，低于目标 18，且 Top-5 主指标
没有发生反超。

## 1. 基线结果

Phase 1 共 67 个危险决策。最后 30 个事件窗口：

```text
事件数量：30 / 30
首个事件 tick：1077
末个事件 tick：2472
UP：24 / 30，80.00%
DOWN：1 / 30，3.33%
LEFT：3 / 30，10.00%
RIGHT：2 / 30，6.67%
```

事件窗口基线合法，没有再出现 S13 的“最后 200 tick 样本为零”问题。

## 2. Hunger 链路

正式运行：

```text
Hunger 动作请求：495
安全区决策：464
危险区决策：31
真实 Hunger 移动：113
  其中安全区移动：82
  其中危险区移动：31
```

方向分布：

```text
UP=23, DOWN=29, LEFT=33, RIGHT=28
```

事件链确实工作：

```text
world.hunger_decision
→ world.hunger_request
→ Spine action selection
→ spine.action_command(trigger_source=HUNGER)
→ world.update
→ world.action_done
```

但 495 次 Hunger 请求只有 113 次真实移动。其余大量动作被边界阻挡，
最终 `STUCK_AT_BOUNDARY=417`。Hunger 产生了探索意图，却不足以稳定
转化为有效探索。

## 3. 危险决策归因

```text
危险决策总数：214
  视觉差异触发：183
  危险区 Hunger 触发：31
```

安全区 Hunger 决策 464 次，均未计入危险样本，也没有结算 D 或更新权重。

## 4. D 信号

```text
已结算危险动作：179
D=1.0：55
D=0.0：124
正 D 比例：30.73%
```

按动作：

| 动作 | 已结算 | D=1.0 | 比例 |
|---|---:|---:|---:|
| UP | 144 | 46 | 31.94% |
| DOWN | 13 | 9 | 69.23% |
| LEFT | 13 | 0 | 0.00% |
| RIGHT | 9 | 0 | 0.00% |

按触发源：

| 触发源 | D 事件 | 正 D | 比例 |
|---|---:|---:|---:|
| VISUAL_DIFFERENCE | 148 | 32 | 21.62% |
| HUNGER | 31 | 23 | 74.19% |

Phase 2 正 D 只有 `9 < 18`，这是本轮第一失败条件。

## 5. 前置扫描

200 tick 扫描没有产生 HUNGER 动作：

```text
全部移动：39
UP=10, DOWN=3, LEFT=11, RIGHT=15
危险退避：19
随机游走：20
覆盖格数：22
最大 |delta_pain|：0.142857
```

说明该短扫描轨迹没有形成足够长的安全停留，不能作为 Hunger 分支覆盖
证明。Hunger 分支的有效性来自正式运行的实际 495 次请求和 113 次移动，
不是扫描外推。

## 6. Top-5 宏观指标

```text
tick 2500：
  UP Top-5=8.305714
  DOWN Top-5=0.0

tick 5600：
  UP Top-5=8.305714
  DOWN Top-5=1.516795

tick 8400：
  UP Top-5=8.305714
  DOWN Top-5=2.431651

tick 10500：
  UP Top-5=8.305714
  DOWN Top-5=2.431651
```

```text
Top-5 crossover：未发生
```

总权重参考：

```text
UP：58.885711
DOWN：21.499996
```

主指标与参考指标都没有完成反超。

## 7. 行为变化

```text
Phase 2 初段 2501..3000：
  UP=15/18，83.33%
  DOWN=0

Phase 2 末段 10001..10500：
  UP=15/18，83.33%
  DOWN=0
```

Phase 1 的 UP 基线在 Phase 2 中持续存在，没有出现行为翻转。

## 8. 移动与权重

```text
全部真实移动：1124
  UP=308, DOWN=299, LEFT=256, RIGHT=261

随机游走：863
危险退避：179
Hunger：113

STUCK_AT_BOUNDARY：417
STUCK_AT_CENTER：0
覆盖格数：76 / 100
最长同坐标连续段：100 tick
AGENT_STUCK_IN_CORNER：未触发
```

权重：

```text
更新次数：170
非零边：55
均值：1.461558
中位数：0.550000
方差：6.138236
最大权重：10.0
W_MAX 饱和：是
```

## 9. 基础设施

```text
world.tick：10500 / 10500
EventBus 事件：90855 / 250000
最大队列积压：15
空队列退出：0
无推进循环：0
fallback_trigger_count：0
DEADLOCK_DETECTED：0
MAX_SIM_TIME：0
最终逻辑时间：1288.39s / 1500s
扫描内存峰值：1.988799 MiB
正式运行内存峰值：95.299829 MiB
扫描 + 正式运行外部耗时：539.4658071s
```

Shadow：

```text
快照：10500
方向决策：678
action_command：0
world.update：0
均匀性 p=0.056099
```

## 10. 测试与静态检查

```text
全量回归：168 / 168 PASS
AST wall-clock 扫描：PASS
Hunger 安全区不学习：PASS
Hunger 危险区可结算 D：PASS
Top-5 指标：PASS
事件窗口 deque：30 / 30
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

## 11. 判定

```text
Phase 1 最后 30 个危险事件：PASS（30 / 30）
Phase 1 累计危险决策 >= 30：PASS（67）
Phase 2 正 D >= 18：FAIL（9）
Phase 2 Top-5 DOWN > UP：FAIL（2.431651 < 8.305714）
行为方向翻转：FAIL
基础设施完整运行：PASS
本轮总判定：FAIL(PHASE2_POSITIVE_D_BELOW_TARGET)
```

本轮证明了：

```text
事件窗口基线可用；
Hunger → Spine → World 的动作链真实存在；
安全区 Hunger 移动没有污染 D；
危险区 Hunger 决策能被独立归因。
```

本轮没有证明：

```text
Hunger 能把探索意图稳定转化为有效移动；
Phase 2 能再次产生足够正 D 并完成宏观反超；
纯赫布系统已经具备稳定环境适应能力。
```
