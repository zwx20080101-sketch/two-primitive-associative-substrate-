# S8-v2 影子基线与 2000 tick 学习报告

日期：2026-11-03

状态：**PASS（统计主判据通过）；同时有 1 条 `WEIGHT_SATURATION` 软告警。**

## 1. 结论先行

本轮只运行一个物理世界。Learning Agent 的行动改变环境；Shadow Agent
读取完全相同帧、没有坐标、没有动作权限。

```text
Learning 危险决策：46
Shadow 危险决策：46
可配对的实际危险方向样本：35
```

主卡方检验：

```text
chi2 = 24.76734693877551
df = 3
p = 1.727019797202622e-05
```

结果满足：

```text
p < 0.05
danger samples >= 30
无 EventBus HALT
存在非零 action-weight 边
```

因此 S8-v2 的统计主判据为 **PASS**。

## 2. Shadow Agent 对齐

Shadow Agent：

```text
没有物理坐标
没有 action_command
没有 world.update
action_weights = {}
```

实测：

```text
Retina 快照数：2000
危险决策时存在同 tick 快照：46 / 46
Shadow danger 决策：46
Shadow 发出的 action_command：0
Shadow 发出的 world.update：0
```

Shadow 使用独立 PRNG 对四个方向做均匀随机选择。

Shadow 全阶段方向计数：

```text
UP    = 12
DOWN  = 16
LEFT  = 10
RIGHT = 8
```

相对 1:1:1:1 的均匀性检验：

```text
chi2 = 3.043478
df = 3
p = 0.384970
```

未发现明显 PRNG 方向偏置。

## 3. 危险转向统计

方向比较只使用 Learning 实际移动且存在同 tick Shadow 决策的配对样本。
全局学习结果是 `1 / 34 / 0 / 0`，影子是 `9 / 15 / 6 / 5`。

| 阶段 | 配对样本 | Learning UP/DOWN/LEFT/RIGHT | Shadow UP/DOWN/LEFT/RIGHT | chi2 | p |
|---|---:|---|---|---:|---:|
| 全局 | 35 | 1 / 34 / 0 / 0 | 9 / 15 / 6 / 5 | 24.767347 | `1.7270e-05` |
| tick 1–1000 | 20 | 1 / 19 / 0 / 0 | 5 / 10 / 2 / 3 | 10.459770 | `0.0150363` |
| tick 1001–2000 | 15 | 0 / 15 / 0 / 0 | 4 / 5 / 3 / 3 | 15.000000 | `0.00181665` |

说明：

- 全局危险决策数达到预注册门槛。
- 两个半程的配对方向样本分别只有 20 和 15，因此半程 p 值只作为演化观察，
  不单独升级为强确认性结论。
- 前后两个半程都低于 0.05，说明偏置并未在后半程消失。

## 4. 动作与退避

```text
随机游走移动：165
实际视觉退避移动：35
总实际移动：200
world.action_done：200
```

`world.action_done` 数量与实际移动完全相等，说明：

```text
STUCK_AT_BOUNDARY 和 STUCK_AT_CENTER 没有进入学习事件。
```

危险决策 46 次，实际移动 35 次：

```text
STUCK_AT_BOUNDARY = 11
STUCK_AT_CENTER = 0
effective_retreat_rate = 35 / 46 = 76.0870%
```

Learning 危险方向选择模式：

```text
ZERO_WEIGHT_RANDOM = 3
WEIGHTED_ARGMAX    = 43
学习方向选择率       = 43 / 46 = 93.4783%
```

## 5. 权重演化

最终非零 action-weight 边：40。

```text
均值：2.029737
P50：1.299406
P90：3.235895
P99：10.0
最大权重：10.0
最终非零权重方差：4.951883
```

更新约束：

```text
更新次数：144
最小单次增量：0.245179
最大单次增量：1.499999
所有更新单调不减：true
最大权重 <= 10.0：true
```

### 每 200 tick 权重快照

| tick | 非零边 | 最大权重 | 非零权重方差 |
|---:|---:|---:|---:|
| 200 | 7 | 3.855635 | 0.971905 |
| 400 | 14 | 6.746294 | 2.384983 |
| 600 | 18 | 9.016420 | 4.209194 |
| 800 | 20 | 10.000000 | 4.773385 |
| 1000 | 23 | 10.000000 | 4.776518 |
| 1200 | 29 | 10.000000 | 4.364465 |
| 1400 | 32 | 10.000000 | 4.366053 |
| 1600 | 36 | 10.000000 | 4.758793 |
| 1800 | 37 | 10.000000 | 4.829184 |
| 2000 | 40 | 10.000000 | 4.951883 |

权重没有全局塌缩为同一值，方差没有归零。但局部饱和确实发生：

```text
WARNING: WEIGHT_SATURATION
edge: V_EDGE_5_4 → DOWN
first reached W_MAX: tick 772
last change tick: 772
unchanged thereafter: 1228 tick
```

所以准确结论是：**W_MAX 防止了超过 10.0 的爆炸，但没有阻止单条边饱和。**
全局仍有 39 条非零边低于上限，排序没有整体塌缩。

## 6. 前 5 条代表性边

| visual node | action | final weight | updates | first → last |
|---|---|---:|---:|---|
| `V_EDGE_5_4` | DOWN | 10.000000 | 15 | tick 32: 1.500000 → tick 772: 10.000000 |
| `V_EDGE_3_9` | DOWN | 8.260617 | 18 | tick 342: 0.450271 → tick 1532: 8.260617 |
| `V_EDGE_7_8` | DOWN | 8.221512 | 14 | tick 1192: 0.543980 → tick 1962: 8.221512 |
| `V_EDGE_4_7` | DOWN | 6.715118 | 13 | tick 82: 0.599999 → tick 842: 6.715118 |
| `V_EDGE_3_8` | DOWN | 3.235895 | 7 | tick 222: 0.612245 → tick 529: 3.235895 |

完整逐次增量与中间权重位于 JSON 的
`learning.top_5_edge_histories`。

## 7. 基础设施

```text
world.tick：2000 / 2000
EventBus 事件：14899
最大队列积压：11 / 1000
空队列退出：0
无推进循环：0
fallback_trigger_count：0
DEADLOCK_DETECTED：0
MAX_SIM_TIME：0
最终逻辑时间：204.73s
HALT：无
```

峰值内存：**15.429783 MiB**。

外部执行耗时：**9.0044398s**。

## 8. 测试与红线

```text
多脑区专项测试：43/43 PASS
全量回归：154/154 PASS
Shadow 无动作权限：PASS
Shadow 同 tick 快照：2000 张快照，46/46 决策有快照
STUCK 不触发 action_done：PASS
action_weights 单调不减：PASS
W_MAX 越界：0
MAX_EVENT_BACKLOG：未触发
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

新增单测：

```text
test_s8_v2_shadow_is_passive_snapshot_reader
test_eventbus_max_backlog_halts
```

## 9. 判定

```text
主统计：PASS
  p = 1.727019797202622e-05 < 0.05

Shadow 均匀性：PASS
  p = 0.384970

局部权重饱和：WARNING
  V_EDGE_5_4 → DOWN 在 tick 772 达到 10.0 并保持 1228 tick

全局权重分布：未塌缩
  40 条非零边，方差 4.951883，39 条低于 W_MAX
```

S8-v2 证明：在同一物理世界、同一视觉帧、冻结零权重的 Shadow 对照下，
Learning Agent 的危险转向分布发生了显著变化。此结论只覆盖当前 seed、
当前动作规则和当前闭环，不外推为通用智能或意识证明。
