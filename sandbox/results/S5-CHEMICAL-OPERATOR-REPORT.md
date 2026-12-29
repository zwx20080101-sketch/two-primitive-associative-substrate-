# S5 化学参数下游注入报告

状态：**公式注入完成；两组均未死锁。A 组未发生热失控，B1 仅小幅增加惊讶。**

日期：2026-11-03

## 1. 实现公式

### 1.1 Spine

```text
base_activation = L0.activate(edges)[node]
final_activation = base_activation * glia.weight_scale
```

没有把结果硬钳到 1.0。Spine 输出：

```text
activation_values
base_activation_values
top_k_count
modulated_edges
```

top-K 按 `final_activation` 降序、节点 ID 字典序平票规则选取。

### 1.2 Hippocampus

此处使用“Jaccard 相似度”，数值越大越匹配。相似度阈值写死为：

```text
base_threshold = 0.5
delta = 0.5 - glia.rate_t
retrieval_threshold = base_threshold - delta * 0.5
```

因此：

```text
rate_t = 0.4 → threshold = 0.45（警戒升高，检索更宽松）
rate_t = 0.5 → threshold = 0.50
rate_t = 0.6 → threshold = 0.55（警戒降低，检索更严格）
```

候选记录必须满足 `Jaccard(actual, record) >= threshold`；
不满足时输出 `NO_RETRIEVAL`，不注入不存在的候选。

### 1.3 事件投递修正

S4 中 Glia 对每个 `spine.activation` 都广播一次参数快照。由于 Glia 的
0.5s 处理延迟和模块本地逻辑时钟，大量无变化快照会使化学消息严重滞后。
S5 模式因而只在实际调质或过载时广播 `glia.modulation`；Spine 根据事件携带的
`duration`、`decay_tau` 与 `bias_expires_at` 本地推进化学态。

S1–S4 默认仍保留原广播行为，不受此 S5 修正影响。

## 2. 与 S4 的 Situation 对比

| 阶段/组 | ROUTINE | SURPRISED | FUSED |
|---|---:|---:|---:|
| S4 A | 3.75% | 73.75% | 22.50% |
| **S5 A** | **98.00%** | **2.00%** | **0%** |
| S4 B1 | 90.00% | 10.00% | 0% |
| **S5 B1** | **89.00%** | **11.00%** | **0%** |

A 组：

```text
ROUTINE   392
SURPRISED   8
FUSED       0
```

B1 组：

```text
ROUTINE   356
SURPRISED  44
FUSED       0
```

## 3. A 组是否热失控

没有。

```text
DEADLOCK_DETECTED：未触发
MAX_SIM_TIME：未触发
fallback_trigger_count：0
empty_queue_exits：0
no_progress_cycles：0
最终逻辑时间：40.43s（上限 1000s）
WORKSPACE_FUSED_WARNING：0
```

A 组没有出现“高 Surprise → 高 weight_scale → 更高 Surprise”的正反馈。
相反，它从 S4 的 73.75% SURPRISED 降到 2%。

但这个结果不能直接归因于“化学倍率让 A 冷静”：

1. `weight_scale` 是所有节点共同乘以的正标量，不改变相对排序；
2. 当前 predictive/retrieval Surprise 使用节点集合，不使用 activation 幅值；
3. S5 为传播 Spine 输出，Hippocampus 改用了 `modulated_edges`，
   而 S4 使用的是原始 Retina `actual_edges`。

因此 S5-vs-S4 的 A 组变化混合了“输入集合改为 Spine top-K”和“化学倍率”
两个因素。由于共同倍率不改变 top-K 集合，当前数据不能证明倍率本身导致 A
变冷静。若需要严格拆分这两个因素，应另做固定化学态的消融控制；本轮不临时
增加规则救结果。

## 4. 化学淹死指标

仅统计 `weight_scale > 1.5` 的 Spine tick。

| 指标 | A | B1 |
|---|---:|---:|
| 高倍率 tick | 230 | 371 |
| Top-K 节点数均值 | 5.0 | 5.0 |
| Top-K 节点数 P50 | 5 | 5 |
| Top-K 节点数 P90 | 5 | 5 |
| Top-K 节点数最大 | 5 | 5 |
| 最大 activation 均值 | 1.964031 | 2.000000 |
| activation 最大值 | 2.0 | 2.0 |
| `activation > 1` 的节点数 | 684 / 1150 | 1106 / 1855 |
| Top-K 数全部相同的 tick | 0 | 0 |

结论：

- 高警戒时 Top-K 节点数确实全部为 5，容量被填满。
- 但并非所有值都塌成同一个 1.0：两组都有实数大于 1，且没有任何高倍率
  tick 的 Top-K 值全部相同。
- 当前实现保留了倍率后的数值分辨率；没有触发硬截断造成的全平票。

## 5. B1 的醒来程度

```text
S4 SURPRISED：40 / 400 = 10%
S5 SURPRISED：44 / 400 = 11%
增量：4 tick
```

检索侧：

```text
上下文事件：400
接受检索：356
因相似度阈值拒绝：4
NO_RETRIEVAL：44
有效预测：325
有效预测中的 SURPRISED：0
STALE_PREDICTION：31
```

S4 的 `NO_RETRIEVAL=40`，S5 增加到 44。正好新增的 4 次 SURPRISED
全部来自阈值拒绝后的 `NO_RETRIEVAL`，不是从历史中成功检索出更有判别力
的视觉模式。

因此准确表述是：

```text
B1 从 10% 升到 11%，
但“醒来”来自系统更频繁地判定“我找不到合格记忆”，
不是检索准确率恢复。
```

阈值确实按正确方向移动：

| 组 | threshold 均值 | threshold P50 | threshold P90 |
|---|---:|---:|---:|
| A | 0.471413 | 0.460273 | 0.500000 |
| B1 | 0.453625 | 0.450000 | 0.450000 |

A 的阈值在 predictive 路径不参与最终预测，仅作为同构审计数据保留。

## 6. 基础设施

| 指标 | A | B1 |
|---|---:|---:|
| world.tick 处理 | 400 / 400 | 400 / 400 |
| EventBus 事件数 | 2416 | 2440 |
| 最大队列积压 | 401 | 401 |
| 空队列退出 | 0 | 0 |
| 无推进循环 | 0 | 0 |
| 兜底触发 | 0 | 0 |
| 最终逻辑时间 | 40.43s | 40.43s |
| 峰值内存 | 2.285226 MiB | 2.286794 MiB |
| HALT | 无 | 无 |

### done 计数

| 模块 | A | B1 |
|---|---:|---:|
| Retina | 400 | 400 |
| Spine | 408 | 420 |
| Hippocampus | 406 | 406 |
| Glia | 408 | 420 |
| Workspace | 1202 | 1214 |

外部测得两组顺序执行总耗时：**2.9145088 s**。

## 7. 测试与红线

```text
多脑区专项测试：32/32 PASS
全量回归：143/143 PASS
Spine 实数倍率单测：PASS
检索阈值极性单测：PASS
警戒降低相似度阈值：PASS
A 组 DEADLOCK：无
A 组 MAX_SIM_TIME：无
参数越界：0
v3 哈希：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

## 8. 判定

```text
Spine 化学倍率注入：PASS
Hippocampus 相似度阈值注入：PASS
Soft-clamp 平票防御：PASS
A 组热失控：未发生
B1 显著醒来：未发生（仅 10% → 11%，且新增惊讶来自 NO_RETRIEVAL）
存活状态：PASS（无 HALT、无死锁、无时间上限触发）
```
