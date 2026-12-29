# S16 S13 引擎与事件基线重构预注册

日期：2026-11-12

## 1. 目标

S16 验证：

> 恢复 S13 的集中式 argmax 行为，同时保留事件窗口基线和
> STUCK 方向衰减，能否在只增不减公理下复现 Top-5 宏观反超。

本阶段不验证因果推理或意识。

## 2. 动作调度

危险决策：

```text
ε = 0.2
80% argmax
20% 随机探索
```

Hunger 动作：

```text
100% argmax
```

在选取 argmax 前，将方向分数乘以逆 STUCK 权重：

```text
adjusted_score(direction) =
  score(direction) / (1.0 + stuck_count[direction])
```

不对方向做硬删除。

## 3. STUCK 清零

```text
边界 STUCK：stuck_count[direction] += 1，move_streak = 0

真实成功移动：
  必须发生坐标位移，并且 delta_pain != 0
  move_streak[direction] += 1

连续 2 次真实成功移动：
  stuck_count[direction] = 0
  move_streak[direction] = 0
```

仅同位置抖动或痛觉没有变化的水平移动不能清除 STUCK 计数。

## 4. 物理环境

```text
Phase 1：tick 1..2500，危险源 y=9
Phase 2：tick 2501..10500，危险带 y=0..2
Phase 2 Pain：max(0.0, (9.0 - y) / 7.0)
Phase 2 起点：(5, 7)
Hunger 增量：0.01 / tick
D 阈值：0.1
W_MAX：10.0
```

## 5. 基线与样本

Phase 1 最后 30 个危险事件使用 `deque(maxlen=30)`。

```text
Phase 1 危险决策 >= 30
Phase 2 正 D >= 18
```

不足 30 个 Phase 1 危险事件：

```text
HALT(HUNGER_INSUFFICIENT_EXPLORATION)
```

## 6. 主指标

```text
tick 10500：
DOWN Top-5 平均权重 > UP Top-5 平均权重
```

Top-5 为每方向最强 5 条非零边均值。总权重和仅参考。

## 7. 前置扫描

```text
seed = 20261110
world.tick = 200
start = (5, 0)
Phase 1 = tick 1..100
Phase 2 = tick 101..200
Phase 2 起点 = (5, 7)
```

## 8. 基础设施

```text
EventBus 逻辑时间安全上限：3000s
EventBus 事件安全上限：250000
固定时间轴，不因基线提前达成而缩短
```

## 9. 禁止项

```text
禁止视觉扰动
禁止 80% 大范围随机 Hunger 调度
禁止降低 D 阈值或样本门槛
禁止负向权重或 LTD
禁止用参考总权重替代 Top-5 主判据
```
