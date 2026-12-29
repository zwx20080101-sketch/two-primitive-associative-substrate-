# S15 Hunger 反惯性与路径缩短预注册

日期：2026-11-12

## 1. 目标

S15 验证：

> Hunger 动作放弃旧 argmax 惯性后，能否减少边界 STUCK，
> 在保持旧基线和统计门槛不变的情况下完成 Phase 2 Top-5 反超。

本阶段不验证因果推理或意识。

## 2. 危险与 Hunger 动作

视觉危险决策保持：

```text
ε = 0.2
80% argmax
20% 随机探索
```

Hunger 动作：

```text
80%：按逆 STUCK 权重采样
20%：沿用 argmax

weight(direction) = 1.0 / (1.0 + stuck_count[direction])
```

权重始终大于 0，不直接删除动作。

## 3. STUCK 衰减

```text
STUCK_AT_BOUNDARY：
  stuck_count[direction] += 1
  move_streak[direction] = 0

真实移动：
  move_streak[direction] += 1

连续 2 次真实移动：
  stuck_count[direction] = 0
  move_streak[direction] = 0
```

## 4. Phase 2 环境

```text
危险带：y=0..1
Pain：
  y <= 1：1.0
  y > 1：max(0.0, (9.0 - y) / 8.0)
Phase 2 起点：(5, 5)
Hunger 安全区增量：0.02 / tick
```

D 阈值 `0.1`、`W_MAX=10.0` 和单调权重规则不变。

## 5. 固定时间轴

```text
Phase 1：tick 1..2500
Phase 2：tick 2501..10500
EventBus 逻辑时间上限：1500s
EventBus 事件上限：250000
```

## 6. 基线

Phase 1 最后 30 个危险事件使用 `deque(maxlen=30)`。

不足 30：

```text
HALT(HUNGER_INSUFFICIENT_EXPLORATION)
```

安全区 Hunger 移动不计危险决策；危险区 Hunger 动作计危险决策。

## 7. 主判据

```text
Phase 1 危险决策 >= 30
Phase 2 正 D >= 18
tick 10500：DOWN Top-5 平均权重 > UP Top-5 平均权重
```

## 8. 前置扫描

```text
seed = 20261109
world.tick = 200
start = (5, 0)
Phase 1 = tick 1..100
Phase 2 = tick 101..200
Phase 2 起点 = (5, 5)
```

报告 Hunger 80/20 分支、移动、方向、STUCK 清除和热力图。

## 9. 禁止项

```text
禁止视觉扰动注入
禁止修改 D 阈值
禁止降低样本门槛
禁止动作执行前硬删除方向
禁止安全区 Hunger 移动污染 D
```
