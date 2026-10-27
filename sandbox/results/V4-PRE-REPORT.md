# V4-PRE L0-EXT 只读回放报告

状态：**FAIL；v4 止损，L0 保留 v3，MVP 仍为 L0–L2。**

日期：2026-10-27

## 审阅归因更正

```text
V4-PRE FAIL 的程序判定成立；Codex 按预注册执行无偏离。

但失败归因不是“v4 方向被证伪”，而是 V4-PRE v1 预注册的两个
设计缺陷：
1. V_AGENT 的 3×3 RF 与非-agent 的全视觉 RF 不构成双向关系；
2. G2 作用于 context 集合，抑制了查询必需的 P_POS_t。

连锁结果：
RF_ASYMMETRIC_REJECT=1679
→ L0-base 允许边=0
→ Context 查询覆盖率=0
→ 全空候选 / distance=999 / 全平票
→ D2_SEESAW_REGRESSION。

因此 v1 FAIL 保留为程序事实，但不能据此判定 v4 方向不可行。
```

## 0. 结论

```text
outcome: FAIL
hard_failures: ['RF_ASYMMETRIC_REJECT']
D2_SEESAW_REGRESSION: True
```

V4 在真实 SELF 窗口中产生 1679 个 RF 不对称拒绝对，硬触发 `RF_ASYMMETRIC_REJECT`。同时 G3 允许的 L0-base 边为 0，Context 查询覆盖率为 0。

## 1. 前置输入诊断（SELF window_nodes）

| 阶段 | tick | |A|=1 | |A|=2 | 3≤|A|≤12 | |A|>12 | |A|<3 占比 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 200 | 0 | 0 | 200 | 0 | 0 |
| S2 | 400 | 0 | 0 | 400 | 0 | 0 |
| S3 | 300 | 0 | 0 | 300 | 0 | 0 |

三阶段 `|A_t|<3` 均为 0%，因此 `MIN_EVENT=3` 保留，不调整为 2。

## 2. 实现与回放口径

```text
v4 文件：sandbox/synapse_net_v4.py
范围：t=1..900
L0-base：v3 二元 learn + max activate
L0-context：稀疏 ContextRecord
L0-assembly：未启用
MIN_EVENT=3，MAX_EVENT=12，K_gate=12，MIN_CONTEXT=1
G1/G2 salience：v3 tick-start activate 结果，只读
G3：只过滤 L0-base pair；context 使用 G1/G2 活跃集
查询：{p:P_POS_t, a:A_c} ⊆ ContextRecord.context
```

## 3. 输入门控

### 原始与门控后长度

| 阶段 | raw p50/p90/p99/max | gated p50/p90/p99/max | gated≤12 | skip |
| --- | --- | --- | --- | --- |
| S1 | 10/11/11/11 | 4/4/4/4 | 1 | 0 |
| S2 | 9/11/11/11 | 4/4/4/4 | 1 | 0 |
| S3 | 10/10/10/11 | 4/4/4/4 | 1 | 0 |

G1 没有 skip，也没有超过 12 的原始窗口；三阶段门控后 `|A_t|≤12` 均为 1.0。

### 侧抑制与 tie-break

| 阶段 | G1 节点数 | G2 保留 | G2 抑制 | 抑制率 | tie-break tick | tie-break 抑制节点 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 1943 | 757 | 1186 | 0.610396 | 98 | 119 |
| S2 | 3769 | 1531 | 2238 | 0.593791 | 274 | 306 |
| S3 | 2981 | 1191 | 1790 | 0.60047 | 66 | 66 |

总体侧抑制率：0.599793。预注册建议侧抑制率应 >0 且 <0.5；本次约 0.60，门控偏严。

Tie-break 在 438 tick 实际触发，规则已被真实数据检验。

### G3 / RF

| 指标 | 值 |
| --- | --- |
| 原始候选 pair | 5037 |
| RF 允许 pair | 0 |
| RF 拒绝 pair | 3358 |
| RF 不对称拒绝 pair | 1679 |
| 跨模态拒绝 pair | 3358 |

硬失败 `RF_ASYMMETRIC_REJECT`。该结果不是实现异常：RF 定义本身使 agent↔非-agent 视觉节点成为单向包含。

tick=1 的直接证据：

```text
G2 保留：p:P_LAST_A_STAY, a:DOWN,
          v:V_AGENT_0_1, v:V_CELL_OFF_0_0
G2 已移除：p:P_POS_0_1
V_AGENT_0_1 与 V_CELL_OFF_0_0 的 RF 是单向包含，
因此计入 RF_ASYMMETRIC_REJECT。
```

## 4. ContextRecord 与内存

| 指标 | 值 |
| --- | ---: |
| ContextRecord 总数 | 1857 |
| 新记录总数 | 1857 |
| 重复命中总数 | 1622 |
| context_key 重复率 | 0.466226 |
| 每 tick 平均新增 | 2.063333 |
| context 过小跳过 | 0 |

内存（tracemalloc，单独回放，不含查询）：

```text
current=6.781802 MiB
peak=6.790883 MiB
limit=27.6 MiB
within_limit=True
```

## 5. 条件查询与 D2

| 阶段 | 每个动作最低覆盖率 | 完整 expected 率 | 平均 Jaccard | 空候选率 | 全平票率 |
| --- | --- | --- | --- | --- | --- |
| S1 | 0 | 0 | 0 | 1 | 1 |
| S2 | 0 | 0 | 0 | 1 | 1 |
| S3 | 0 | 0 | 0 | 1 | 1 |

Context 覆盖率为 0。原因是 G2 保留了 `P_LAST_A_*` 等本体节点，但移除了查询规定的 `P_POS_t`；因此任何 `(P_POS_t,A_c)` 都无法命中。

D2：

| 阶段 | 准确率 | chance | 原判定 | 说明 |
| --- | --- | --- | --- | --- |
| S1 | 0.2 | 0.215 | REPORT_ONLY | 仅报告 |
| S2 | 0.1525 | 0.26 | FAIL | <0.21 FAIL；>0.26 chance 门槛 |
| S3 | 0.25 | 0.25 | PARTIAL | 0.167–0.29 PARTIAL；>0.25 chance 门槛 |

跷跷板防御：

```text
条件A（S2>0.45 或 S3>0.167）: True
条件B（S2>0.260 且 S3>0.250）: False
D2_SEESAW_REGRESSION: True
```

条件 A 仅因 S3=0.25>0.167 而成立；S2=0.1525 低于 chance，S3=0.25 没有严格高于 chance，因此是跷跷板。

### S1 混淆矩阵

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 40 | 0 | 0 | 0 | 0 |
| DOWN | 34 | 0 | 0 | 0 | 0 |
| LEFT | 42 | 0 | 0 | 0 | 0 |
| RIGHT | 41 | 0 | 0 | 0 | 0 |
| STAY | 43 | 0 | 0 | 0 | 0 |

### S2 混淆矩阵

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 61 | 0 | 0 | 0 | 0 |
| DOWN | 67 | 0 | 0 | 0 | 0 |
| LEFT | 104 | 0 | 0 | 0 | 0 |
| RIGHT | 99 | 0 | 0 | 0 | 0 |
| STAY | 69 | 0 | 0 | 0 | 0 |

### S3 混淆矩阵

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 75 | 0 | 0 | 0 | 0 |
| DOWN | 68 | 0 | 0 | 0 | 0 |
| LEFT | 75 | 0 | 0 | 0 | 0 |
| RIGHT | 73 | 0 | 0 | 0 | 0 |
| STAY | 9 | 0 | 0 | 0 | 0 |

### 每动作识别率

| 阶段 | UP | DOWN | LEFT | RIGHT | STAY | 标准差 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 1 | 0 | 0 | 0 | 0 | 0.4 |
| S2 | 1 | 0 | 0 | 0 | 0 | 0.4 |
| S3 | 1 | 0 | 0 | 0 | 0 | 0.4 |

所有阶段 5 个候选全部为空，distance=999 全平票，tie-break 固定选 UP。

## 6. 物理死守

| 死守 | 结果 | 判定 |
| --- | --- | --- |
| 3×3 边界 | 角=4，边=6，内=9 | PASS |
| RF 不对称拒绝 | 1679 | FAIL |
| 单次查询平均 | 0.100397 ms | PASS |
| S2 查询总耗时 | 195.5729 ms | PASS |
| tie-break | 438 tick 触发 | 已检验 |

## 7. 门控防噪音对比

```text
v3 全部二元边（至 t900）: 6059
v4 L0-base 边: 0
v4/v3: 0
reduction: 1
```

边数确实减少 100%，但这是由于 G3 允许边为 0，不能解释为噪声被选择性过滤后仍保留有效结构。

## 8. 快照边界与完整性

| tick | source tick | source l0_tick | match |
| --- | --- | --- | --- |
| 1 | 0 | 1 | 是 |
| 200 | 199 | 200 | 是 |
| 600 | 599 | 600 | 是 |
| 900 | 899 | 900 | 是 |

vendor v3 before：`085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f`  
vendor v3 after：`085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f`

新世界 tick：0。新 tick：0。

## 9. 单测

```text
V4 behavior tests: 13/13 PASS
```

v3 sha256 作为运行前/后完整性硬校验，不混入 13 项行为单测。

## 10. 对照与最终判定

| 来源 | S2 | S3 |
| --- | ---: | ---: |
| v3 单体参考 | .200 | .250 |
| Q3C SUM 加法 | .210 | .290 |
| Q3C-v2 PMI | .450 | .167 |
| M2 模块化 | .1525 | .250 |
| V4-PRE | 0.1525 | 0.25 |

V4 判 **FAIL**：

1. `RF_ASYMMETRIC_REJECT=1679>0`，直接硬失败；
2. G3 允许边 0，L0-base 无结构；
3. G2 移除 `P_POS_t`，Context 覆盖和 expected 完整率均为 0；
4. D2 触发 `D2_SEESAW_REGRESSION`；
5. 内存、长度门控、查询耗时和 3×3 边界虽通过，不能抵消硬失败。

不写 DESIGN，不跑新 tick。
L0 保留 v3，MVP 仍为 L0–L2。

本结果只进沙盒报告，不新增 CLAIMS-REGISTRY 条目。
