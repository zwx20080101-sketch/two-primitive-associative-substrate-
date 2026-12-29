# S13 宏观指标重构与饥饿稳态预注册

日期：2026-11-12

## 1. 目标

S13 验证：

> 在 Pain 公式和 D 阈值不变的前提下，内部 Hunger 稳态能否增加危险
> 接触，并按与 argmax 一致的 Top-5 边指标产生 Phase 2 宏观反超。

本阶段不验证因果推理、奖励最大化策略或意识。

## 2. 保持不变的物理与学习规则

Phase 1 危险源仍为 `y=9`，Phase 2 危险带仍为 `y=0..2`。

```text
Phase 1 Pain：pain = y / 9.0
Phase 2 Pain：pain = max(0.0, (9.0 - y) / 7.0)
D = 1.0 iff delta_pain > 0.1
W_MAX = 10.0
权重只增不减
```

危险动作：

```text
ε = 0.2
```

低痛觉方向新鲜度机制继续保持；S13 不扩大危险带。

## 3. Hunger 稳态

World 增加内部变量：

```text
hunger = 0.0
```

每个 `world.tick`：

```text
如果 current_pain < 0.1：
    hunger += 0.01
否则：
    hunger = 0.0
```

有效痛觉：

```text
pain_effective = current_pain + min(hunger, 0.3)
```

Hunger 只进入 `pain_before` / `pain_after` / `delta_pain` / D 计算，
不改变 Agent 坐标、视觉矩阵或动作执行规则。

进入危险区后立即清零 Hunger，并记录：

```text
RESET
RESET_ON_MOVE
```

安全区内每 10 tick 记录一次 `INCREMENT`，并保留 `SAFE_START`。

## 4. 正式运行

```text
seed = 20261103
world.tick = 10500
Phase 1 = tick 1..2500
Phase 2 = tick 2501..10500
Phase 2 起点物理重置 = (5, 7)
EventBus 逻辑时间安全上限 = 1500s
```

## 5. 前置扫描

```text
seed = 20261107
world.tick = 200
start = (5, 0)
Phase 1 = tick 1..100
Phase 2 = tick 101..200
Phase 2 起点 = (5, 7)
学习关闭
```

扫描必须显示：

```text
安全区 Hunger 增长
进入 Phase 2 或危险区后 Hunger 清零
线性 delta_pain 中位数 / P90 / 最大值
四方向移动次数
坐标热力图和静止告警
```

## 6. 宏观指标

对每个动作方向：

```text
主指标：
  V_EDGE -> ACTION 的非零边中，最强 5 条的平均权重
副指标：
  最大单边权重
参考指标：
  全部边权重总和，不参与 PASS/FAIL
```

主判据：

```text
tick 10500 时
DOWN Top-5 平均权重 > UP Top-5 平均权重
```

同时记录 Phase 2 内每一次从“不高于”跨到“高于”的 crossover tick。

## 7. 样本与基线底线

Phase 1 总危险决策：

```text
>= 30
```

Phase 1 最后 200 tick（2301..2500）：

```text
>= 10
```

否则：

```text
HALT(PHASE1_BASELINE_INSUFFICIENT)
```

Phase 2 正 D 次数目标：

```text
>= 18
```

不足时：

```text
FAIL(PHASE2_POSITIVE_D_BELOW_TARGET)
```

## 8. 必报数据

```text
D=1.0 / D=0.0 比例
UP / DOWN 动作的正 D 比例
Phase 1 末 200 tick 与 Phase 2 末 500 tick 动作占比
Top-5 平均权重曲线
最大单边权重曲线
总权重和参考曲线
crossover 记录
Hunger 峰值、增量记录、清零记录
EventBus 积压、死锁、fallback、逻辑时间
```

## 9. 判定优先级

```text
bus HALT / PHASE1_BASELINE_INSUFFICIENT
  > 样本不足 HALT
  > 权重约束 FAIL
  > Phase 2 正 D < 18 FAIL
  > Top-5 未反超 FAIL
  > PASS
```

Shadow 仅作行为随机对照，不参与宏观权重判据。
