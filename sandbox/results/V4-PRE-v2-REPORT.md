# V4-PRE-v2 只读回放报告

状态：**FAIL；v4 彻底止损，MVP 永久保留 L0-L2。**

日期：2026-10-27

## 0. 结论

```text
outcome: FAIL
hard_failures: ['D2_BELOW_CHANCE', 'D2_SEESAW_REGRESSION']
D2_SEESAW_REGRESSION: True
```

v2 修复了 RF 不对称和 Context 锚点被抑制的问题；RF 不对称拒绝已降为 0。但 D2 仍为跷跷板，S3=0.25 恰等于 chance，因此按最终止损规则终止 v4。

## 1. 执行口径

```text
范围：t=1..900
读取：v3 tick-start activation 作为 G1/G2 salience
MIN_EVENT=3，MAX_EVENT=12，K_gate=12
RF：坐标视觉格×类统一 3×3；动作/本体各自模态内
L0-base：G2 输出经 G3 对称过滤
L0-context：{P_POS_t,A_t} ∪ G2_output
D2：tick t+1 用 P_POS_t + 候选 A_c 查询 ContextRecord
L0-assembly：未启用
新世界 tick：0
新 tick：0
```

## 2. RF 与物理死守

| 死守 | 结果 | 判定 |
| --- | --- | --- |
| RF 边界：角/边/内部 | 16/24/36 | PASS |
| RF 不对称拒绝 | 0 | PASS |
| 平均查询耗时 | 0.074936 ms | PASS |
| S2 总查询耗时 | 145.1523 ms | PASS |
| tie-break | 597 tick 触发 | 已检验 |
| 侧抑制率 | 0.697417 | WARNING |
| CONTEXT_TOO_SMALL | True | WARNING |

## 3. 门控统计

| 阶段 | G1 | G2 | 抑制率 | 候选 pair | RF允许 | RF拒绝 | 不对称 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 1943 | 614 | 0.683994 | 642 | 0 | 642 | 0 |
| S2 | 3769 | 1339 | 0.644733 | 1617 | 0 | 1617 | 0 |
| S3 | 2981 | 902 | 0.697417 | 906 | 0 | 906 | 0 |

`SIDE_INHIBITION_WARNING=true`（最大 0.697417），但未超过 0.7 的硬失败线。

## 4. Context 与内存

| 阶段 | 记录数 | mean | p50 | p90 | p99 | max | 过小警告 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 814 | 3.085995 | 3 | 3 | 4 | 4 | 是 |
| S2 | 1739 | 3.399655 | 3 | 4 | 4 | 4 | 是 |
| S3 | 1202 | 3.008319 | 3 | 3 | 3 | 4 | 是 |

ContextRecord 总数：1925；重复率：0.48735。

峰值内存：2.780994 MiB ≤ 27.6 MiB，PASS。

## 5. 条件查询与 D2

| 阶段 | 最低动作覆盖率 | expected完整率 | 平均Jaccard | 空候选率 | 全平票率 |
| --- | --- | --- | --- | --- | --- |
| S1 | 0.44 | 0.124 | 0.103667 | 0.99 | 0.74 |
| S2 | 0.47 | 0.1945 | 0.168667 | 1 | 0.455 |
| S3 | 0.643333 | 0.024 | 0.018222 | 0.993333 | 0.96 |

S1/S2 的最低动作覆盖率分别为 0.44/0.47，低于 0.50；S3 为 0.643333，达到覆盖要求。但三阶段的 expected 完整率仅 0.124/0.1945/0.024，导致空候选率仍接近 100%。

D2：

| 阶段 | 准确率 | chance | 结果 |
| --- | --- | --- | --- |
| S1 | 0.205 | 0.215 | 仅报告 |
| S2 | 0.3975 | 0.26 | FAIL（<0.45；>chance） |
| S3 | 0.25 | 0.25 | FAIL（=chance） |

```text
条件A（S2>0.45 或 S3>0.167）: True
条件B（S2>0.260 且 S3>0.250）: False
D2_SEESAW_REGRESSION: True
```

条件 A 由 S3=0.25>0.167 满足；条件 B 不满足，S2 虽提高到 0.3975、但仍低于 0.45，S3 仅等于 chance。

### S1 混淆矩阵

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 39 | 0 | 1 | 0 | 0 |
| DOWN | 34 | 0 | 0 | 0 | 0 |
| LEFT | 40 | 0 | 1 | 1 | 0 |
| RIGHT | 41 | 0 | 0 | 0 | 0 |
| STAY | 23 | 12 | 3 | 4 | 1 |

### S2 混淆矩阵

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 53 | 1 | 2 | 5 | 0 |
| DOWN | 47 | 17 | 1 | 2 | 0 |
| LEFT | 62 | 0 | 41 | 1 | 0 |
| RIGHT | 55 | 1 | 1 | 42 | 0 |
| STAY | 29 | 29 | 3 | 2 | 6 |

### S3 混淆矩阵

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 75 | 0 | 0 | 0 | 0 |
| DOWN | 68 | 0 | 0 | 0 | 0 |
| LEFT | 75 | 0 | 0 | 0 | 0 |
| RIGHT | 73 | 0 | 0 | 0 | 0 |
| STAY | 4 | 3 | 0 | 2 | 0 |

### 每动作识别率与标准差

| 阶段 | UP | DOWN | LEFT | RIGHT | STAY | 标准差 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 0.975 | 0 | 0.02381 | 0 | 0.023256 | 0.385437 |
| S2 | 0.868852 | 0.253731 | 0.394231 | 0.424242 | 0.086957 | 0.260644 |
| S3 | 1 | 0 | 0 | 0 | 0 | 0.4 |

## 6. L0-base 与噪声对比

```text
v4 base nodes: 521
v4 base edges: 0
v4 cross-modal edges: 0
cross-modal zero as expected: True
v3 edges at t900: 6059
v4/v3 edge ratio: 0
```

跨模态边为 0 符合 v2 设计声明，未被当作失败。但 G2 侧抑制后同一模态也没有留下可成边 pair，因此 L0-base 仍为 0 边；D2 只依赖 Context。

## 7. 完整性

vendor v3 before：`085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f`  
vendor v3 after：`085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f`

边界校验：

| tick | source tick | source l0_tick | match |
| --- | --- | --- | --- |
| 1 | 0 | 1 | 是 |
| 200 | 199 | 200 | 是 |
| 600 | 599 | 600 | 是 |
| 900 | 899 | 900 | 是 |

```text
新世界 tick：0
新 tick：0
v4 assembly：未启用
V4 v2 behavior tests：14/14 PASS
```

## 8. 最终判定

**FAIL。** v2 修复了 RF 不对称和 Context 锚点抑制，工程边界、内存、查询性能均通过；但 D2 仍触发跷跷板，S3 仅等于 chance，同时侧抑制与 Context 过小软警告存在。

按预先写死的最终止损规则：

```text
v4 彻底止损。
MVP 永久保留 L0-L2。
不再做 v4 参数修补。
不写 DESIGN，不运行新 tick。
```

本结果不新增 CLAIMS-REGISTRY 条目。
