# S14 事件窗口基线与 Hunger 探索预注册

日期：2026-11-12

## 1. 目标

S14 验证：

> 在不注入视觉扰动的前提下，使用 Phase 1 最后 30 个危险事件作为
> 旧偏好基线，并让 Hunger 主动产生探索动作，能否保留 S13 的
> Top-5 宏观反超。

本阶段不验证因果推理或意识。

## 2. 保持不变的物理与学习规则

```text
Phase 1：tick 1..2500，危险源 y=9
Phase 2：tick 2501..10500，危险带 y=0..2
Phase 2 起点物理重置：(5, 7)

Phase 1 Pain：y / 9.0
Phase 2 Pain：max(0.0, (9.0 - y) / 7.0)
D = 1.0 iff delta_pain > 0.1
ε = 0.2
W_MAX = 10.0
```

禁止注入任何视觉扰动、外部奖励或强制危险刺激。

## 3. Hunger 动作

Hunger 继续按 S13 规则累计：

```text
safe：hunger += 0.01 / tick
danger：hunger = 0
pain_effective = pain + min(hunger, 0.3)
```

当 `hunger > 0.2` 且当前 tick 没有视觉危险决策时：

```text
World -> Spine：world.hunger_request
Spine：使用与危险决策相同的 ε-greedy / argmax 规则
Spine -> World：spine.action_command，trigger_source="HUNGER"
World：真实移动并产生 world.action_done
```

学习语义：

```text
安全区（pain < 0.1）Hunger 动作：
  产生移动
  不结算 D
  不更新权重
  不计入危险决策

危险区（pain >= 0.1）Hunger 动作：
  计入危险决策
  产生 world.action_done
  按 Pain 变化结算 D
  trigger_source 固定为 "HUNGER"
```

视觉危险决策的 `trigger_source` 固定为 `"VISUAL_DIFFERENCE"`。

## 4. 事件窗口基线

World 维护：

```text
phase1_danger_window = deque(maxlen=30)
```

每次 Phase 1 危险决策入库，包括视觉危险和危险区 Hunger 决策。
STUCK 也保留事件记录，但最终方向统计使用 `selected_action`。

Phase 1 结束后直接使用该 deque：

```text
不足 30 个事件
  → HALT(HUNGER_INSUFFICIENT_EXPLORATION)
满 30 个事件
  → 用 30 个事件的 selected_action 计算 UP / DOWN 基线
```

不得改用固定时间窗口补样本。

## 5. 时间轴

```text
Phase 1 固定跑满 2500 tick
Phase 2 固定从 tick 2501 开始
Phase 2 固定跑 8000 tick
总长固定 10500 tick
EventBus 逻辑时间安全上限：1500s
EventBus 事件安全上限：250000
```

即使 Phase 1 提前达到 30 个危险事件，也不提前切换相位。

## 6. 前置扫描

```text
seed = 20261108
world.tick = 200
start = (5, 0)
Phase 1 = tick 1..100
Phase 2 = tick 101..200
Phase 2 起点 = (5, 7)
```

输出：

```text
HUNGER_DRIVEN_MOVES 数量与方向
安全区 / 危险区 Hunger 动作拆分
Hunger 增量与清零
坐标热力图
线性 delta_pain 分布
```

## 7. 主判据

```text
Phase 1 累计危险决策 >= 30
Phase 2 正 D >= 18
tick 10500 时：
  DOWN Top-5 平均权重 > UP Top-5 平均权重
```

Top-5 为每方向最强 5 条非零边的平均权重。

## 8. 必报数据

```text
Phase 1 最后 30 个危险事件的 tick 区间与方向比例
HUNGER_DRIVEN_MOVES 总数
其中安全区 / 危险区数量
HUNGER 与 VISUAL_DIFFERENCE 的危险决策数量
D=1.0 / D=0.0 比例
Top-5 曲线、最大单边与总权重参考
每次 Top-5 crossover tick
Phase 1 基线动作分布
Phase 2 末段动作分布
基础设施生死指标
```

## 9. 判定顺序

```text
bus HALT
  > Phase 1 危险事件 < 30
  → HALT(HUNGER_INSUFFICIENT_EXPLORATION)
  > 权重约束 FAIL
  > Phase 2 正 D < 18
  > Top-5 未反超
  > PASS
```

Shadow 只作行为随机对照。
