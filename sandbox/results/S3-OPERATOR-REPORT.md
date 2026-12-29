# S3 算子填空与稀疏输入报告

状态：**S3 基础设施通过；只报告统计分布，不判定 A/B 算子优劣。**

日期：2026-11-03

## 1. 结论先行

```text
S3：Gate 2 原始 tick t=601..1000，共 400 tick
最终 Retina 阈值：1.0
V_EDGE：mean=2.2625, p50=2, p90=3, p99=3, max=4
零激活 tick：0/400
Top-5 顶满 tick：0/400
死锁、空队列退出、无推进循环、兜底触发：均为 0
```

用户要求的 0.6 阈值已经实测，但仍使 Top-5 在 400/400 tick 顶满，
因此继续向上校准。阈值为 1.0 时首次满足 `V_EDGE mean ∈ [1, 3]`
且不再触发 Top-5 饱和。

S3 不是 100% ROUTINE，因此本次不触发“周期环境导致植物人”的免责声明。
不过 S3 仍是固定周期链语料，其可预测性仍会影响 A/B 分布。本报告不对
“谁更聪明”作结论。

## 2. 必须纠正的 B1 归因

上一轮认为“B1 的 `STALE_PREDICTION` 被错误算成了高 Surprise”。
逐代码和数据复核后，这个归因不成立。

当前实现是：

```text
dt > 0.2s
→ 记 STALE_PREDICTION WARNING
→ Surprise 强制置为 0
→ situation 记为 ROUTINE
```

S3 实测：

```text
B1 STALE_PREDICTION：34
stale_high_surprise_count：0
B1 原始 SURPRISED：40 / 400 = 10%
其中 NO_RETRIEVAL：40
B1 有效预测：326
有效预测中的 SURPRISED：0 / 326 = 0%
```

因此：

```text
B1 的 40 次原始 SURPRISED 全部来自 NO_RETRIEVAL（无历史候选），
不是 stale 记忆被放大成 Surprise。
34 次 stale 预测全部被系统作废为 ROUTINE。
```

`stale_surprise_amplification` 为 `null`，因为有效预测 Surprise 为 0，
不存在可计算的正放大倍数；该字段不能解释成“无限放大”。

## 3. 代码体检：Laplacian 使用局部邻域

`Retina._laplacian()` 实际读取：

```text
center = grid[x][y]
left   = grid[x-1][y]
right  = grid[x+1][y]
up     = grid[x][y-1]
down   = grid[x][y+1]

magnitude = abs(4*center - left - right - up - down)
```

访问范围仅是当前格及其上下左右四邻，全部位于当前格 3×3 邻域；
边界越界方向按 0 处理。没有读取 10×10 全图均值，也没有全图视野。

新增单测：

```text
test_retina_laplacian_uses_local_3x3_neighbors
```

该测试用单点脉冲验证：中心及四邻产生离散 Laplacian 响应，
而不是全图共同产生响应。

## 4. Retina 阈值扫描

扫描复用同一份 S3 400-tick 输入，只改变外部阈值参数：

| 阈值 | V_EDGE 均值 | 零激活 tick | Top-5 顶满 tick |
|---:|---:|---:|---:|
| 0.6 | 5.0000 | 0 | 400 |
| 0.8 | 5.0000 | 0 | 400 |
| **1.0** | **2.2625** | **0** | **0** |
| 1.2 | 2.2625 | 0 | 0 |
| 1.5 | 2.2500 | 0 | 0 |
| 2.0 | 0.1850 | 334 | 0 |

选择 1.0 的原因：

1. 0.6 和 0.8 仍属于全 tick 饱和，不能代表稀疏视觉输入。
2. 1.0 的均值在要求的 1–3 区间内。
3. 2.0 已经出现 334/400 个零激活 tick，进入另一端死寂。

最终分布：

| 指标 | A | B1 |
|---|---:|---:|
| n | 400 | 400 |
| mean | 2.2625 | 2.2625 |
| p50 | 2 | 2 |
| p90 | 3 | 3 |
| p99 | 3 | 3 |
| max | 4 | 4 |
| 零激活 tick | 0 | 0 |
| 顶满 Top-5 tick | 0 | 0 |

两组 Retina 输入与阈值相同，分布一致是预期结果。

## 5. Situation 分布

| 组 | ROUTINE | SURPRISED | FUSED | IDLE |
|---|---:|---:|---:|---:|
| A | 15 (3.75%) | 295 (73.75%) | 90 (22.50%) | 0 |
| B1 | 360 (90.00%) | 40 (10.00%) | 0 | 0 |

A 组 `WORKSPACE_FUSED_WARNING=9`；B1 为 0。
这里只登记分布，不把它解释成 A 或 B1 的算法优越性。

## 6. Surprise 时序与 B1 污染剥离

### A 组

```text
dt n=400
mean=0.050050s
p50=0.050000s
p90=0.050000s
p99=0.050000s
max=0.070000s
dt ≤ 0.2s：100%
STALE_PREDICTION：0
NO_RETRIEVAL：0
有效预测：400
有效 SURPRISED：295
有效 Surprise 均值：0.882083
```

### B1 组

原始统计：

```text
SURPRISED：40 / 400 = 10%
STALE_PREDICTION：34
NO_RETRIEVAL：40
dt n=360
mean=0.365278s
p50=0.200000s
p90=0.200000s
p99=4.250000s
max=6.250000s
dt ≤ 0.2s：90.5556%
```

只保留 `dt ≤ 0.2s` 的有效预测：

```text
有效预测：326
有效 SURPRISED：0 / 326 = 0%
有效 Surprise 均值：0.001022
有效 Surprise p50/p90/p99：0
有效 Surprise max：0.333333
```

原始组与有效预测组的差异来自两类不同记录：

```text
NO_RETRIEVAL：40，dt 为空，按 no-history 规则产生 SURPRISED
STALE_PREDICTION：34，dt > 0.2s，被作废为 ROUTINE
有效预测：326，dt ≤ 0.2s
```

三者合计 400 条 Workspace 解释记录。

## 7. EventBus 与模块负载

| 指标 | A | B1 |
|---|---:|---:|
| world.tick 注入/处理 | 400 / 400 | 400 / 400 |
| EventBus 事件总数 | 3408 | 2898 |
| 最大队列积压 | 720 | 591 |
| 空队列退出 | 0 | 0 |
| 无推进循环 | 0 | 0 |
| 兜底触发 | 0 | 0 |
| 最终逻辑时间 | 350.62s | 223.12s |
| 峰值内存 | 2.002617 MiB | 1.785545 MiB |

### done 计数

| 模块 | A | B1 |
|---|---:|---:|
| Retina | 400 | 400 |
| Spine | 406 | 406 |
| Hippocampus | 406 | 406 |
| Glia | 701 | 446 |
| Workspace | 1901 | 1646 |

本次外部测得两组顺序执行总耗时：**2.7306224 s**。

## 8. 专线与 WARNING

| 信号/WARNING | A | B1 |
|---|---:|---:|
| `retina.flash_signal` | 3 | 3 |
| `hippocampus.danger_signal` | 3 | 3 |
| `spine.overload_signal` | 0 | 0 |
| `WORKSPACE_FUSED_WARNING` | 9 | 0 |
| `STALE_PREDICTION` | 0 | 34 |

`spine.overload_signal` 本次未触发，仍由白名单与优先级单测覆盖。

## 9. 硬约束

```text
多脑区专项测试：26/26 PASS
全量回归：137/137 PASS
wall-clock API 静态扫描：0
Workspace 图对象/activate 引用：0
因果倒置 HALT 测试：通过
时间倒退 HALT 测试：通过
同时间戳优先级排序：通过
高优先级不抢占未来时间戳：通过
死锁、事件爆炸、最大逻辑时间防御：通过
Workspace 不产生感觉节点：通过
```

v3 文件：

```text
sandbox/vendor/synapse_net_v3.py
SHA256 = 085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

该文件为 git 未修改文件，哈希与预注册冻结值一致。

## 10. 边界声明

- S3 只验证稀疏视觉输入下的链路和统计分布。
- 不评价 A/B 组谁更聪明，不用逐 tick 瞬时值作算法结论。
- B1 的低有效 Surprise 不能归因于 stale 放大；stale 在当前实现中被作废。
- S3 是固定周期链语料；本轮没有出现 100% ROUTINE，因此不启用
  “周期环境植物人”免责声明。
- 不修改 v3 文件，不生成新世界 tick。
