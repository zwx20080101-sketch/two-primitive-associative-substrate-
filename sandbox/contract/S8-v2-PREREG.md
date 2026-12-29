# S8-v2 影子基线与长程赫布学习预注册

日期：2026-11-03

## 1. 唯一变更

相对 S8 首轮：

```text
world.tick：400 → 2000
```

以下规则不变：

```text
seed = 20261103
STDP 视觉窗口 = 0.5s
surprise_value = Hippocampus visual_distance
lr = 0 when surprise < 0.2
lr = min((surprise - 0.2) * 5, 3)
delta_pool = 1.0
delta_w = lr * delta_pool * activation(v) / (sum(activation) + 1e-6)
W_MAX = 10.0
```

不增加 Reward/Loss，不改变 danger 不应期。

## 2. Shadow Agent

只运行一个物理世界。Learning Agent 的动作改变 World。

Shadow Agent：

```text
没有坐标
没有 world.update
不产生 action_command
只订阅同一帧 Retina 快照和 spine.shadow_decision
action_weights 全为 0
```

每个危险决策中，Shadow 使用独立 PRNG，以均匀四方向随机选择
`UP/DOWN/LEFT/RIGHT` 并记录，不影响 Learning 或 World。

Shadow 使用的视觉快照、tick、`surprise_value` 与 Learning 决策来自同一帧。

## 3. 动作与学习边界

只有 Learning Agent 的真实物理移动才触发 `world.action_done`。

```text
STUCK_AT_BOUNDARY → 不触发学习
STUCK_AT_CENTER → 不触发学习
```

危险方向仍由 Learning 的 Spine `visual→action` 权重 argmax 决定；
权重全 0 时随机选择。非危险随机游走保持每 10 tick 一次。

## 4. 统计

样本量门槛：

```text
Learning 危险决策 < 30 → HALT(INSUFFICIENT_DANGER_SAMPLES)
Shadow 观察到的危险决策 < 30 → HALT(INSUFFICIENT_DANGER_SAMPLES)
```

方向比较仅使用 Learning 实移动且存在同 tick Shadow 选择的配对样本。

主统计：

```text
Pearson chi-square，四方向，df=3，alpha=0.05
```

同时报告：

```text
前 1000 tick 的独立 chi2/p
后 1000 tick 的独立 chi2/p
```

如果某一阶段的期望频数不可计算，则该阶段 p 标为 null，不伪造。

Shadow 必须额外输出四方向计数，并报告其相对均匀 1:1:1:1 的
goodness-of-fit p 值。若明显偏离均匀，则改用 numpy 均匀采样后重跑。

## 5. 长程健康监控

每 200 tick 输出：

```text
非零权重边数
最大权重
权重方差
```

如果某条边达到 `W_MAX=10.0`，并且在之后至少 200 tick 内保持不变：

```text
WARNING: WEIGHT_SATURATION
```

报告最终权重最大的前 5 条边及其完整增长历史。

## 6. 防队列爆炸

EventBus 最大积压上限：

```text
MAX_EVENT_BACKLOG = 1000
```

超过即：

```text
HALT(MAX_EVENT_BACKLOG)
```

## 7. 失败条件

```text
危险决策样本 < 30
DEADLOCK_DETECTED
MAX_SIM_TIME
MAX_EVENT_BACKLOG
时间倒退
Learning action_weights 无增长
Chi-square p >= 0.05
```

不能因为结果不显著而更换 seed、改变窗口或降低门槛。
