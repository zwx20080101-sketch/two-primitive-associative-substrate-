# S11 Pain 物理效价与信用分配预注册

日期：2026-11-11

## 1. 目标与有限结论

S11 验证：

> 三因子赫布学习中的 Valence 是否能够由 World 的连续物理 Pain
> 驱动，并在视觉地形翻转后形成宏观动作权重与行为漂移。

本阶段不验证：

```text
因果推理
完整因果图学习
奖励最大化策略
意识
```

视觉 Surprise 只负责触发危险决策，不得参与 D=1.0/0.0 的信用判定。

## 2. 连续 Pain 定义

World 在每个真实物理位置计算：

Phase 1：

```text
pain = (y / 9) ** 2
```

Phase 2：

```text
pain = (1.0 - y / 9) ** 2
```

`y` 为 Agent 在 `[0, 9]` 中的纵坐标，Pain 值域为 `[0.0, 1.0]`。

Pain 是外部物理效价，不是视觉皮层输出，也不是黑白死亡区开关。

## 3. 严格时序

```text
pain_before：
  危险命令触发时，在 World 当前物理坐标读取

pain_after：
  world.update 完成实际移动，environment.pos 已改变后读取

delta_pain = pain_before - pain_after
D = 1.0 iff delta_pain > 0.1
```

只有在真实位移并产生 `world.action_done` 时结算。

`STUCK_AT_BOUNDARY` / `STUCK_AT_CENTER`：

```text
不产生 world.action_done
不计算 D
不更新权重
```

## 4. 三因子更新

```text
lr =
  0                                  if surprise_before < 0.2
  min((surprise_before - 0.2) * 5, 3) otherwise

delta_w =
  lr * D * delta_pool * act(v) / (sum(act(v)) + 1e-6)

new_weight = min(10.0, old_weight + delta_w)
```

```text
delta_pool = 1.0
W_MAX = 10.0
```

权重只增不减。视觉 `surprise_before - surprise_after` 完全退出 D 判定。

## 5. 前置 Pain 扫描

扫描独立于正式运行：

```text
seed = 20261105
world.tick = 200
tick 1..100：Phase 1，危险源 y=9
tick 101..200：Phase 2，危险带 y=0..2，物理重置到 (5, 7)
学习关闭
```

扫描记录所有真实单步位移的：

```text
abs(delta_pain)
```

并单独报告危险决策退避位移。

强制 HALT：

```text
max(abs(delta_pain_danger_move)) < 0.1
  → HALT(PAIN_GRADIENT_TOO_FLAT)
```

扫描结束后阈值 `0.1` 冻结，不得在正式运行中调整。

## 6. 正式运行

```text
seed = 20261103
world.tick = 2000
Phase 1 = tick 1..1000，危险源 y=9
Phase 2 = tick 1001..2000，危险带 y=0..2
Phase 2 起点物理重置 = (5, 7)
ε-greedy = 10%
90% argmax
```

argmax 平局：

```text
last_updated_tick 较大者
若仍相同，PRNG 均匀选择
```

## 7. 样本底线

Phase 1 和 Phase 2 的合并后危险决策数都必须：

```text
>= 30
```

任一不足：

```text
HALT(INSUFFICIENT_DANGER_SAMPLES)
```

## 8. 宏观判据

Phase 1 结束：

```text
所有 V_EDGE -> UP 的权重总和
>
所有 V_EDGE -> DOWN 的权重总和
```

否则：

```text
FAIL(PHASE1_MACRO_POLARIZATION_NOT_ESTABLISHED)
```

Phase 2 宏观极化破除同时要求：

```text
1. 1200、1400、1600、1800、2000 tick 的 DOWN 权重总和严格递增
2. Phase 2 末段 DOWN 权重总和 > UP 权重总和
3. Phase 2 末段 DOWN 选择率 > Phase 2 初段 DOWN 选择率
4. Phase 2 末段 DOWN 选择率 > 50%
```

否则：

```text
FAIL(NO_PAIN_DRIVEN_MACRO_SHIFT)
```

## 9. 必报数据

```text
前置 abs(delta_pain) 的最大值、中位数
前置 delta_pain 的完整分布摘要
D=1.0 / D=0.0 数量与比例
UP 与 DOWN 动作的 D=1.0 比例
每 200 tick 的全局 V_EDGE -> UP / DOWN 权重总和
Phase 1 末段与 Phase 2 末段动作方向占比
Phase 2 初末变化
STUCK_AT_BOUNDARY / STUCK_AT_CENTER
EventBus 积压、死锁、fallback、逻辑时间
```

Shadow 只作为行为随机对照，不参与权重层判据。

## 10. 禁止项

```text
禁止用视觉 Surprise 计算 D
禁止 STUCK 学习
禁止负向权重
禁止正式运行期间修改 Pain 或 D 阈值
禁止事后挑选单个追踪节点
禁止用外生视觉扰动替代物理 Pain
```
