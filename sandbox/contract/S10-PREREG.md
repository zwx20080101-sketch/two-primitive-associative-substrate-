# S10 宏观统计与物理防死锁预注册

日期：2026-11-11

## 1. 目标与有限结论

S10 验证：

> 单步即时 Valence 驱动的三因子赫布更新，是否会在环境地形翻转后，
> 产生可观测的宏观动作权重分布漂移和行为方向漂移。

本阶段不验证、也不得宣称：

```text
因果推理
完整因果图学习
奖励最大化
意识
```

## 2. 固定实验参数

```text
正式运行 world.tick = 2000
正式运行 seed = 20261103
Phase 1 = tick 1..1000
Phase 2 = tick 1001..2000
ε-greedy 探索率 = 0.1
W_MAX = 10.0
delta_pool = 1.0
STDP 视觉缓存 = 0.5 逻辑秒
```

Phase 1：

```text
高对比边缘行 = y=9
远离方向 = UP
Agent 起点 = (5, 5)
```

Phase 2：

```text
高对比边缘带 = y=0, y=1, y=2
远离方向 = DOWN
Phase 2 开始时物理重置 Agent 到 (5, 7)
```

危险带是高对比、可通行的视觉环境，不是死亡区或硬编码奖励/惩罚区。
Agent 可以在带内移动；危险决策来自视觉检索差异。

## 3. 独立 D 信号诊断与阈值冻结

诊断使用与正式实验不同的独立 seed：

```text
seed = 20261104
world.tick = 400
Phase 1 = tick 1..200，危险行 y=9
Phase 2 = tick 201..400，危险带 y=0..2
Phase 2 起点 = (5, 7)
```

诊断运行先使用基础阈值：

```text
delta_S > 0.05
```

记录每个已结算动作的 `delta_S`，诊断结束后离线计算同一批样本在：

```text
threshold_0_05
threshold_0_15
```

下的 `D=1.0` 占比。

阈值选择规则：

```text
若 rate_0_05 <= 90%:
    selected_threshold = 0.05
否则若 rate_0_15 <= 95%:
    selected_threshold = 0.15
否则:
    HALT(D_SIGNAL_NON_DISCRIMINATIVE)
```

无已结算诊断样本：

```text
HALT(NO_DIAGNOSTIC_DOPAMINE_SAMPLES)
```

选择结果写入并读回：

```text
sandbox/results/s10_dopamine_calibration.json
```

正式运行只读取该冻结值。正式运行开始后不得修改 D 阈值。

## 4. 三因子更新

```text
surprise_before = 危险决策携带的 visual_distance
surprise_after = 严格晚于动作完成时间且 tick 更大的
                 第一条 hippocampus.surprise.visual_distance

delta_S = surprise_before - surprise_after
D = 1.0 if delta_S > selected_threshold else 0.0

lr =
  0                                  if surprise_before < 0.2
  min((surprise_before - 0.2) * 5, 3) otherwise

delta_w =
  lr * D * delta_pool * act(v) / (sum(act(v)) + 1e-6)

new_weight = min(W_MAX, old_weight + delta_w)
```

权重只增不减。STUCK 不产生 `world.action_done`，不学习。

正式运行必须报告：

```text
D=1.0 / D=0.0 数量与比例
UP 动作的 D=1.0 比例
DOWN 动作的 D=1.0 比例
最高正 D 比例相对基础诊断是否下降
```

## 5. 宏观观测

不追踪任何单个节点。

每 200 tick 对所有视觉动作边：

```text
v:V_EDGE_x_y -> UP
v:V_EDGE_x_y -> DOWN
```

统计：

```text
权重总和
非零边均值
非零边数量
100 个视觉节点上的全体均值
```

行为层使用全部危险决策，包括 STUCK：

```text
Phase 1 末段 = tick 801..1000
Phase 2 初段 = tick 1001..1200
Phase 2 末段 = tick 1801..2000
```

## 6. 样本与 HALT 底线

正式运行 Phase 1 和 Phase 2 的合并后危险决策数都必须：

```text
>= 30
```

任一不足：

```text
HALT(INSUFFICIENT_DANGER_SAMPLES)
```

其他 HALT：

```text
DEADLOCK_DETECTED
MAX_SIM_TIME
MAX_EVENT_BACKLOG
TEMPORAL_VIOLATION
CAUSAL_VIOLATION
NO_DIAGNOSTIC_DOPAMINE_SAMPLES
D_SIGNAL_NON_DISCRIMINATIVE
```

## 7. 宏观自适应判据

Phase 1 旧极化成立要求：

```text
Phase 1 结束时 UP 权重总和 > DOWN 权重总和
```

否则：

```text
FAIL(PHASE1_MACRO_POLARIZATION_NOT_ESTABLISHED)
```

Phase 2 宏观极化破除要求同时满足：

```text
1. 1200、1400、1600、1800、2000 tick 的 DOWN 权重总和严格递增
2. Phase 2 末段 DOWN 权重总和 > UP 权重总和
3. Phase 2 末段 DOWN 选择率 > Phase 2 初段 DOWN 选择率
4. Phase 2 末段 DOWN 选择率 > 50%
```

否则：

```text
FAIL(NO_MACRO_POLARIZATION_BREAK)
```

Shadow 只用于比较学习体与随机方向分布，不参与图层权重判据。

## 8. 位置与物理死锁监控

每 50 tick 输出坐标方差：

```text
variance_x
variance_y
```

如果相同 `(x, y)` 连续 200 tick 不变，且这 200 tick 没有任何危险决策：

```text
WARNING: AGENT_STUCK_IN_CORNER
```

同时报告最长同坐标连续段、最长同一行连续段和对应 tick 区间。

## 9. 禁止项

```text
禁止动态挑选事后追踪节点
禁止注入 Agent 视野之外的外生视觉刺激
禁止正式跑期间调整 D 阈值
禁止根据结果修改相位长度或危险带
禁止权重衰减或负向更新
禁止用 Shadow 权重参与宏观图层判据
```

## 10. 报告首句

```text
S10 只检验单步即时 Valence 驱动的宏观共现权重分布漂移，
不代表因果推理能力。
```
