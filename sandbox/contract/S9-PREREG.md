# S9 三因子赫布学习与地形翻转预注册

日期：2026-11-03

## 1. 目标

验证在只增加旧权重、不删除也不降低权重的约束下，系统能否通过
ε-greedy 探索和单步即时 Valence，在环境翻转后形成新的动作偏好。

本阶段只验证：

> **单步即时多巴胺（Valence）驱动的赫布可塑性。**

不代表完整因果推理、TD 学习、预期奖励或意识。

## 2. 环境

固定 seed：

```text
20261103
```

Phase 1：

```text
tick 1..1000
高对比危险行：y=9
正确的远离方向：UP
```

Phase 2：

```text
tick 1001..2000
高对比危险行：y=0
正确的远离方向：DOWN
```

切换发生在 tick 1000 结束后、tick 1001 观测前：

```text
清除 y=9 危险行
生成 y=0 危险行
```

视觉节点命名空间不变，禁止用不同坐标名称代表同一个追踪特征。

## 3. 公共节点预选

正式学习前先运行 2000 tick 纯扫描：

```text
lr=0
weight updates disabled
```

从两个 Phase 均出现的 `v:V_EDGE_x_y` 节点中选一个：

```text
Phase 1 activation count > 10
Phase 2 activation count > 10
```

选择规则：

```text
1. 先最大化 min(count_phase1, count_phase2)
2. 再最大化 count_phase1 + count_phase2
3. 最后按节点 ID 字典序冻结
```

选中的节点在正式运行中不可更改。

## 4. ε-greedy 危险动作

仅在视觉危险决策中：

```text
explore PRNG random < 0.1 → 四方向均匀随机探索
否则 → 权重 argmax
```

探索使用独立于：

```text
World 随机游走 PRNG
Shadow Agent PRNG
STDP 平票 PRNG
```

argmax 平局规则：

```text
1. 比较该动作相关边的 last_updated_tick，更大者胜
2. 如果仍相同，从并列动作中等概率随机选择
3. 禁止按动作名字典序决胜
```

随机游走保持每 10 tick 一次，不参与动作权重学习。

## 5. 三因子 STDP

危险动作时记录：

```text
surprise_before = 该危险决策的 visual_distance
visual snapshot = 当时的视觉激活集合
action = 实际执行方向
```

只有实际移动触发 `world.action_done`。STUCK 不产生动作事件、不学习。

动作完成后，等到严格晚于该动作完成时间、且 tick 更大的第一条
`hippocampus.surprise`：

```text
surprise_after = 该下一帧的 visual_distance
delta_S = surprise_before - surprise_after
```

Valence：

```text
D = 1.0  当且仅当 delta_S > 0.05
D = 0.0  其他情况
```

三因子更新：

```text
lr =
  0                                  if surprise_before < 0.2
  min((surprise_before - 0.2) * 5, 3)

denominator = sum(act(v)) + 1e-6
delta_w = lr * D * delta_pool * act(v) / denominator

new_weight = min(10.0, old_weight + delta_w)
```

固定：

```text
delta_pool = 1.0
W_MAX = 10.0
```

权重只增不减。

## 6. 绝对禁止项

S9 不实现：

```text
TD Error / 时间折扣
未来 n 帧预测
负向 D（权重减少）
DQN / Reward model
其他神经调质
L0 拓扑删除或权重衰减
```

这些只能进入后续预研，不得用于 S9 救结果。

## 7. Shadow Agent

Shadow Agent 继续并行观察 Learning Agent 的同一帧：

```text
无物理坐标
无 action_command
无 world.update
权重全为 0
使用独立均匀 PRNG
```

Shadow 只提供随机方向对照，不影响世界。

## 8. 必报指标

```text
D=1.0 的多巴胺触发率
Phase 2 tick 1001..1200 的旧极化率
First_EXPLORE_DOWN_tick
Weight_Crossover_tick / Selection_Crossover_tick
交叉时 tracked node 的 UP/DOWN 权重和 last_updated_tick
公共节点在 Phase 1 / Phase 2 的激活次数
每 200 tick 的 tracked node UP/DOWN 权重
Phase 1 结束与 Phase 2 结束的动作偏好
最大权重、非零边数、权重方差
WEIGHT_SATURATION
```

旧极化率分母固定为 Phase 2 tick 1001..1200 的全部危险决策，
包括 STUCK。

## 9. HALT / FAIL

```text
Phase 2 危险决策 < 30 → HALT(INSUFFICIENT_DANGER_SAMPLES)
公共节点选择失败 → HALT(PUBLIC_NODE_NOT_FOUND)
公共节点最终任一 Phase 激活次数 <= 10
  → HALT(PUBLIC_NODE_INACTIVE_IN_PHASE)
DEADLOCK_DETECTED / MAX_SIM_TIME / MAX_EVENT_BACKLOG → HALT
W_MAX 越界 → FAIL
Phase 1 结束时 tracked node 的 DOWN 权重不低于 UP
  → FAIL(PHASE1_OLD_POLARIZATION_NOT_ESTABLISHED)
Phase 2 未出现 tracked node 的 DOWN Selection_Crossover
  → FAIL(NO_SELECTION_CROSSOVER)
```

`Selection_Crossover` 定义：

```text
Phase 2 中第一次同时满足：
1. tracked node 的 DOWN 权重 >= UP 权重
2. DOWN 权重 > 0
3. 若二者相等，DOWN.last_updated_tick > UP.last_updated_tick
4. 该决策实际选择 DOWN
```

满足上述条件且无 HALT/FAIL 时，S9 为 PASS。

## 10. 有限结论

报告第一句必须写明：

> S9 仅验证了单步即时多巴胺（Valence）驱动的赫布可塑性，
> 不代表完整因果推理能力。
