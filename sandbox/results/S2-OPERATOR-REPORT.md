# S2 算子填空与多脑区通水报告

状态：**基础设施通过；不对 A/B 算法优劣作结论。**

日期：2026-10-27

## 1. 范围

```text
S2：Gate 2 原始 t=201..600，共 400 个 world.tick
Retina：真实离散 Laplacian，先阈值后 Top-5
Spine：独立 L0Handle，二元共现 + Max 激活
Hippocampus：精确位置 ContextRecord 存取
Workspace：predictive / retrieval 两套公式壳
不运行新世界 tick
```

S2 的 10×10 输入场由 Gate 2 的位置轨迹重建：

```text
agent 所在格：1.0
历史足迹格：0.5
其他：0.0
```

## 2. S1 三个疑点的澄清

### 2.1 S1 最大队列积压 387/388

这不是死锁。S1 启动时一次性注入 200 个 `world.tick`，每个 tick 又会派生
Retina、Spine、Hippocampus、Glia 和 Workspace 的多个事件；Glia 每次处理
延迟 0.5 逻辑秒，因此队列峰值会短暂高于 tick 数。

两组最终都自然清空：

```text
empty_queue_exits=0
no_progress_cycles=0
fallback_trigger_count=0
```

因此 387/388 是逻辑延迟造成的瞬时积压，不是永久积压。

S1 Workspace done=980/981 的拆解：

```text
retina.output        200
proprio.output       200
hippocampus.context  200
glia.modulation      380 (A) / 381 (B1)
```

### 2.2 ROUTINE 的证据兜底

语义定义：

```text
若 diff 非空：evidence = diff 中的节点
若 diff 为空：evidence = 当前 actual 的前 2 个节点
若 actual 也为空：evidence 为空，记 EMPTY_EVIDENCE WARNING
```

ROUTINE 的 evidence 是“我依据当前看到的画面判断它正常”，不是伪造证据。
真实空输入仍会触发 `EMPTY_EVIDENCE`。S1 最终 `EMPTY_EVIDENCE=0`，
因为 S1 的 200 个 tick 都有非空视觉集合。

### 2.3 S1 FUSED 三次

S1 A/B 的 Surprise 使用上一 tick 的实际边缘集与当前实际边缘集：

```text
A：对称差归一化
B1：1 - Jaccard
```

S1 的输入并非常空或全满，FUSED 来自连续 20 个 tick 的集合变化超过阈值。
该次属于骨架链路验证，不作为算子优劣结论。

## 3. Retina 信号密度

| 指标 | A | B1 |
|---|---:|---:|
| 阈值后候选均值 | 68.27 | 68.27 |
| 候选 P50 | 72 | 72 |
| 候选 P90 | 77 | 77 |
| 候选 P99 | 77 | 77 |
| 候选最大 | 81 | 81 |
| 最终 V_EDGE 均值 | 5.0 | 5.0 |
| 最终 V_EDGE P50 | 5 | 5 |
| 最终 V_EDGE P90 | 5 | 5 |
| 零激活 tick | 0/400 | 0/400 |
| 顶满 Top-5 tick | **400/400** | **400/400** |

明确登记：

```text
RETINA_TOP5_SATURATION
```

在默认阈值 0.3 下，S2 每个 tick 都超过 5 个候选边缘，Top-5 截断
在全阶段顶满。该结果是信号映射诊断，不解释 A/B 优劣。

## 4. Surprise 时序

### A 组

```text
dt n=400
mean=0.05005s
p50=0.05s
p90=0.05s
p99=0.05s
max=0.07s
dt≤0.2：100%
STALE_PREDICTION：0
```

### B1 组

```text
dt n=321
mean=1.448287s
p50=0.05s
p90=4.7s
p99=18.4s
max=18.4s
dt≤0.2：71.9626%
STALE_PREDICTION：90
```

B1 的超时不是因为模块事件晚到，而是最近同位置历史记录的
`observation_time` 本身较旧；因此 90 次 Surprise 被规则作废。
B1 未达到“99% dt≤0.2s”的目标。

## 5. Situation 分布

| 阶段/组 | ROUTINE | SURPRISED | FUSED | IDLE |
|---|---:|---:|---:|---:|
| S2 A | 87.50% | 12.50% | 0% | 0% |
| S2 B1 | 80.25% | 19.75% | 0% | 0% |

两组都有非零 SURPRISED，也都未触发熔断。此处只登记分布。

## 6. 广播统计

| 指标 | A | B1 |
|---|---:|---:|
| 广播次数 | 50 | 79 |
| focus-node 熵 | 2.914303 | 0.956591 |
| WORKSPACE_FUSED_WARNING | 0 | 0 |

不做“谁更聪明”的解释。

## 7. 基础设施统计

| 指标 | A | B1 |
|---|---:|---:|
| world.tick | 400/400 | 400/400 |
| EventBus 事件数 | 3734 | 3792 |
| 最大队列积压 | 850 | 876 |
| 空队列退出 | 0 | 0 |
| 无推进循环 | 0 | 0 |
| 兜底触发 | 0 | 0 |
| 最终逻辑时间 | 364.12s | 378.62s |
| 峰值内存 | 2.505036 MiB | 2.528981 MiB |

外部测得两组总运行时间：**24.8841172 s**。

### done 计数

| 模块 | A | B1 |
|---|---:|---:|
| Retina | 400 | 400 |
| Spine | 678 | 678 |
| Hippocampus | 678 | 678 |
| Glia | 728 | 757 |
| Workspace | 1928 | 1957 |

## 8. 三条专线

```text
retina.flash_signal: 139
hippocampus.danger_signal: 139
spine.overload_signal: 单测覆盖
```

S2 未触发 overload 条件；该专线仍由单测验证白名单和优先级。

## 9. 硬约束与测试

```text
S1 骨架专项：25/25 PASS
全量测试：136/136 PASS
wall clock：0
Workspace 图引用：0
死锁：0
因果倒置：0
时间倒序：0
```

## 10. 边界声明

- 不比较 A/B 的逐 tick 差异。
- 不宣称 A 或 B1 “更好”。
- 不据 S2 结果调整算子参数。
- 不运行 S3 或新 tick。
- 当前只验证：算子链路可运行、信号密度可测、时序可审计。

