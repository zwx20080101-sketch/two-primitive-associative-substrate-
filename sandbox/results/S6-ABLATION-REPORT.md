# S6 消融与输出端感觉门控报告

状态：**消融完成；输入源是 A 组变安静的主因。输出端门控生效，无死锁。**

日期：2026-11-03

## 1. 结论先行

两个消融控制给出了直接证据：

| 对照组 | 输入源 | 固定化学态 | ROUTINE | SURPRISED | FUSED |
|---|---|---|---:|---:|---:|
| 对照 A | 原始 Retina 边缘 | `rate_t=0.5, weight_scale=2.0` | 3.75% | 73.75% | 22.50% |
| 对照 B | Spine top-K | `rate_t=0.5, weight_scale=1.0` | 98.00% | 2.00% | 0% |

对照 A 与 S4 完全相同；对照 B 与 S5 完全相同。

因此：

```text
A 组从 73.75% SURPRISED 降到 2% 的主因是
“Hippocampus 输入由原始 Retina 集合切换为 Spine top-K 稳定集合”，
不是 weight_scale=2.0。
```

共同正倍率 `weight_scale` 不改变节点相对排序，无法单独把第 6 名节点推进
Top-5。S5 报告中的这一数学判断已被消融实验复现。

## 2. 对照组定义

### 对照 A：纯化学倍率

```text
输入源：Retina actual_edges
Spine 化学倍率：固定 2.0
rate_t：固定 0.5
输出端 rate 门控：关闭
Hippocampus 相似度阈值：关闭
```

结果：

```text
ROUTINE   15
SURPRISED 295
FUSED     90
WORKSPACE_FUSED_WARNING: 9
```

与 S4 A 完全相同，证明强迫 `weight_scale=2.0` 不会改变集合型 Surprise。

### 对照 B：纯输入源

```text
输入源：Spine top-K
Spine 化学倍率：固定 1.0
rate_t：固定 0.5
输出端 rate 门控：关闭
Hippocampus 相似度阈值：关闭
```

结果：

```text
ROUTINE   392
SURPRISED   8
FUSED       0
```

与 S5 A 完全相同，证明 top-K 输入源切换本身足以让 A 组安静下来。

两个对照均无 HALT、空队列退出、无推进循环或兜底触发。

## 3. 正式 S6：输出端动态感觉门控

正式 S6 配置：

```text
L0.activate()：完整扩散，不做中途截断
final_activation = base_activation * weight_scale
gate = final_activation >= rate_t
top-K = 门控存活节点中分数最高的 5 个
```

门控只发生在 `activate()` 完成之后、输出打包之前。

### 3.1 L0 拓扑保护验证

新增单测比较同一输入下“开启门控”和“关闭门控”的 L0 状态快照：

```text
test_s6_output_gate_does_not_modify_l0_topology
```

两份 L0 快照完全一致，而门控版本确实过滤了节点。
因此 `rate_t` 没有截断扩散路径或改写拓扑。

### 3.2 Situation 变化

| 阶段/组 | ROUTINE | SURPRISED | FUSED |
|---|---:|---:|---:|
| S5 A | 98.00% | 2.00% | 0% |
| **S6 A** | **50.75%** | **39.25%** | **10.00%** |
| S5 B1 | 89.00% | 11.00% | 0% |
| **S6 B1** | **90.00%** | **10.00%** | **0%** |

A 组：

```text
ROUTINE   203
SURPRISED 157
FUSED      40
WORKSPACE_FUSED_WARNING: 4
```

B1 组：

```text
ROUTINE   360
SURPRISED  40
FUSED       0
STALE_PREDICTION: 40
NO_RETRIEVAL: 40
```

输出端感觉门控把 A 组从 S5 的 2% SURPRISED 拉回 39.25%，
但仍低于 S4 的 73.75%；没有达到“热失控”或全盘 FUSED。

## 4. 输出门控指标

正式 S6 的 A/B 组共享同一份 Spine 输入与化学时序，因此门控统计相同。

### 4.1 全部 400 tick

```text
门控前节点总数：11043
门控后节点总数：1490
最终 top-K 节点总数：1445
被 rate_t 丢弃：9553
```

平均每 tick：

```text
门控前：27.6075
门控后：3.7250
最终 top-K：3.6125
```

### 4.2 `rate_t < 0.45` 的警戒 tick

```text
tick 数：371 / 400
门控前节点总数：10738（均值 28.943396）
门控后节点总数：1402（均值 3.778976）
最终 top-K 节点总数：1357（均值 3.657682）
被丢弃节点：9336（均值 25.164420）
门控后 activation < 0.5 的弱信号：223（均值 0.601078）
```

### 4.3 `rate_t >= 0.45` 的非警戒 tick

```text
tick 数：29 / 400
门控前节点总数：305（均值 10.517241）
门控后节点总数：88（均值 3.034483）
最终 top-K 节点总数：88（均值 3.034483）
被丢弃节点：217（均值 7.482759）
门控后 activation < 0.5 的弱信号：0
```

警戒时：

```text
门控后均值：3.778976 > 3.034483
弱信号存活：0.601078/tick > 0/tick
```

方向符合预注册：`rate_t` 越低，门控越宽，更多微弱信号进入输出。

## 5. 恐慌测试

A 组：

```text
DEADLOCK_DETECTED：未触发
MAX_SIM_TIME：未触发
fallback_trigger_count：0
empty_queue_exits：0
no_progress_cycles：0
最终逻辑时间：40.43s（上限 1000s）
WORKSPACE_FUSED_WARNING：4
```

B1 组：

```text
DEADLOCK_DETECTED：未触发
MAX_SIM_TIME：未触发
fallback_trigger_count：0
empty_queue_exits：0
no_progress_cycles：0
最终逻辑时间：40.43s（上限 1000s）
WORKSPACE_FUSED_WARNING：0
```

没有出现感官过载事件风暴或死锁。A 组出现中等程度的高唤醒，
但没有演化为 S4 的 73.75% SURPRISED 或 9 次熔断警告。

## 6. 基础设施

| 运行 | EventBus 事件 | 最大积压 | 峰值内存 |
|---|---:|---:|---:|
| 对照 A | 2444 | 401 | 2.396171 MiB |
| 对照 B | 2414 | 401 | 2.378482 MiB |
| S6 A | 2450 | 401 | 2.379614 MiB |
| S6 B1 | 2438 | 401 | 2.374123 MiB |

四组均：

```text
world.tick = 400 / 400
empty_queue_exits = 0
no_progress_cycles = 0
fallback_trigger_count = 0
```

四次顺序执行总耗时：**5.6397535 s**。

## 7. 测试与红线

```text
多脑区专项测试：34/34 PASS
全量回归：145/145 PASS
新增 test_s6_output_gate_does_not_modify_l0_topology
新增 test_s6_alert_rate_passes_more_weak_activations
L0 activate 中途过滤：0
wall-clock API：0
v3 哈希：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

## 8. 判定

```text
消融归因：PASS
  → 输入源切换是 A 组变安静的主因
  → weight_scale=2.0 单独不改变集合型 Surprise
输出端 rate_t 门控：PASS
L0 拓扑保护：PASS
警戒时弱信号进入下游：PASS
死锁/热失控：未发生
S6 存活状态：PASS
```
