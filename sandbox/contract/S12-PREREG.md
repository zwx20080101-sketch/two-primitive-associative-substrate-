# S12 线性痛觉与方向新鲜度预注册

日期：2026-11-12

## 1. 目标

S12 验证：

> 线性物理 Pain 梯度配合低痛觉状态下的方向新鲜度偏好，
> 能否在 3000 tick 内产生足够的危险决策，并形成可观测的
> 三因子赫布宏观动作权重漂移。

本阶段不验证因果推理、奖励最大化策略或意识。

## 2. Pain 物理

Pain 是 World 的连续物理量，视觉 Surprise 只负责触发危险决策。

Phase 1，危险源 `y=9`：

```text
pain = y / 9.0
```

Phase 2，危险带 `y=0..2`：

```text
pain = max(0.0, (9.0 - y) / 7.0)
```

说明：原始草案写作 `max(0, (y - 2) / 7)`，该公式会让 `y=0` 的 Pain 为
0、`y=9` 的 Pain 为 1，与“危险带 `y=0..2`”语义相反。S12 按物理语义
修正为 `(9-y)/7`：

```text
y <= 2：pain = 1.0
y = 9： pain = 0.0
```

Phase 1 每向安全方向移动一格的 Pain 收益约为 `0.1111`。
Phase 2 每向安全方向移动一格的 Pain 收益约为 `0.1429`。

## 3. Valence

```text
delta_pain = pain_before - pain_after
D = 1.0 iff delta_pain > 0.1
```

阈值固定为 `0.1`，正式运行期间不得修改。

`pain_before` 在危险命令触发时读取，`pain_after` 在
`world.update` 完成真实位移后读取。

STUCK 不产生 `world.action_done`，不计算 D，不更新权重。

## 4. 方向新鲜度偏好

该机制只作用于非危险的每 10 tick 随机游走。

如果 `current_pain < 0.1`：

```text
统计过去 100 tick 内四个方向的真实移动次数
优先从“未走过”的方向中等概率选择
如果四个方向都走过，则恢复四方向均匀 PRNG
```

如果 `current_pain >= 0.1`：

```text
保持原有四方向均匀 PRNG
```

不向 Agent 注入外部刺激，不强制朝危险源移动。

## 5. 危险动作

```text
ε = 0.2
80% argmax
20% 均匀随机探索
```

说明：指令同时出现“90% argmax / 10% 探索”和“ε-greedy 提升到 0.2”。
S12 采用更具体的运行配置 `ε=0.2`。

argmax 平局：

```text
last_updated_tick 较大者
仍相同则 PRNG 均匀选择
```

## 6. 正式运行

```text
seed = 20261103
world.tick = 3000
Phase 1 = tick 1..1500，危险源 y=9
Phase 2 = tick 1501..3000，危险带 y=0..2
Phase 2 起点物理重置 = (5, 7)
W_MAX = 10.0
权重只增不减
```

## 7. 前置扫描

```text
seed = 20261106
world.tick = 200
Phase 1 = tick 1..100
Phase 2 = tick 101..200
Phase 2 起点 = (5, 7)
学习关闭
```

必须报告：

```text
abs(delta_pain) 的中位数、P90、最大值
UP / DOWN / LEFT / RIGHT 的真实移动次数
10x10 坐标热力图
最长同坐标连续段
```

最大值 `< 0.1`：

```text
HALT(PAIN_GRADIENT_TOO_FLAT)
```

## 8. 样本底线

Phase 1 和 Phase 2 合并后的危险决策数都必须 `>= 30`。

任一不足：

```text
HALT(INSUFFICIENT_DANGER_SAMPLES)
```

不得通过降低样本门槛救结果。

## 9. 宏观判据

Phase 1 结束：

```text
V_EDGE -> UP 权重总和 > V_EDGE -> DOWN 权重总和
```

Phase 2 宏观极化破除要求：

```text
1. tick 1800、2100、2400、2700、3000 的 DOWN 权重总和严格递增
2. Phase 2 末段 DOWN 权重总和 > UP 权重总和
3. Phase 2 末段 DOWN 选择率 > Phase 2 初段 DOWN 选择率
4. Phase 2 末段 DOWN 选择率 > 50%
```

不满足时报告：

```text
FAIL(NO_LINEAR_PAIN_MACRO_SHIFT)
```

## 10. 禁止项

```text
禁止用视觉 Surprise 计算 D
禁止修改 D 阈值
禁止 STUCK 学习
禁止强制朝危险源移动
禁止注入 Agent 未感知的外部视觉刺激
禁止事后挑选单个节点
```
