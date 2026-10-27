# V4-PRE-v2 预注册草案

状态：**待审；不写代码、不跑回放。**

日期：2026-10-27

## 0. 前置裁定

```text
V4-PRE v1 的 FAIL 在程序上成立。
失败原因是预注册设计 bug，不是 v4 方向被证伪。

v1 主要设计缺陷：
1. V_AGENT 的 3×3 RF 与非-agent 的全视觉 RF 单向包含；
2. G2 同时作用于 base 和 context，移除了查询必需的 P_POS_t。

v2 只修复这两处设计及由此引出的阈值协调。
不修改 v3，不生成新 tick，不启用 L0-assembly。
```

## 1. 不可改前提

```text
v3 sha256：
085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f

数据：Gate 2 gate2_run.json
范围：t=1..900
S1=1..200，S2=201..600，S3=601..900
只读回放；t=901..1000 不跑。
v4 文件：synapse_net_v4.py
MIN_EVENT=3，MAX_EVENT=12，K_gate=12，MIN_CONTEXT=1
MAX_CONTEXT_RECORDS=12000
G1/G2 salience：v3 tick-start activate 结果
L0-base：v3 二元 learn + max activate
L0-context：稀疏 ContextRecord
```

## 2. 修复 1：统一对称 3×3 视觉 RF（格 × 类）

所有坐标型视觉节点统一使用位置网格的 3×3 邻域。RF 的单位是
**“格 × 类”**，不是只保留同类节点：

```text
节点类型：
  V_AGENT_x_y
  V_TRAIL_x_y
  V_CELL_ON_x_y
  V_CELL_OFF_x_y

RF(node_x_y) =
  {所有坐标型视觉节点 x'_y' |
   x'∈[x-1,x+1]∩[0,9],
   y'∈[y-1,y+1]∩[0,9]}
```

这里的 RF 不再按节点类型分开：

```text
V_AGENT_0_0 与 V_CELL_OFF_0_0 互相在 RF 内。
任一 agent 与非-agent 的同域 3×3 关系必须双向成立。
```

非坐标视觉节点：

```text
v:V_COLLISION 的 RF = {v:V_COLLISION}
v:V_OVERFLOW  的 RF = {v:V_OVERFLOW}
二者不获得全图 RF。
```

修正后的 RF 大小：

```text
坐标型视觉节点共 400 个，每个格子有 4 类。

角落如 V_AGENT_0_0：4 个格子 × 4 类 = 16
边缘如 V_AGENT_0_5：6 个格子 × 4 类 = 24
内部如 V_AGENT_5_5：9 个格子 × 4 类 = 36
```

v1 的角4/边6/内9测试必须替换为 v2 的角16/边24/内36。

因此，`V_CELL_OFF_0_0` 的 RF 与 `V_AGENT_0_0` 的 RF 互相包含，
关系严格对称。

## 3. 附加对称性修复：action / proprio

v1 仍有一个同类不对称：

```text
动作 RF 含本体，本体 RF 不含动作。
```

v2 写死为：

```text
动作节点 RF = 5 个动作节点
本体节点 RF = 114 个本体节点
```

因此：

```text
动作↔动作：对称
本体↔本体：对称
动作↔本体：双向都不在 RF，对称拒绝
视觉↔动作/本体：双向都不在 RF，对称拒绝
```

跨模态信息只进入 L0-context，不进入 L0-base。
这是保证 `RF_ASYMMETRIC_REJECT=0` 的必要修正。

## 3.1 L0-base 的分模态声明

```text
v4 的 L0-base 是分模态共现图：
  视觉↔视觉：3×3 对称 RF 内
  动作↔动作：动作 RF 内
  本体↔本体：本体 RF 内
  视觉↔动作：0
  视觉↔本体：0
  动作↔本体：0
```

写死：

```text
L0-base 跨模态边 = 0 是 v2 的预期行为，不是失败。
D2 不依赖 L0-base 的跨模态边。
L0-base.activate 只在各自模态内扩散。
跨模态条件关系完全由 L0-context 承载。
```

## 4. 修复 2：G2 是 base 写入门控，不是 context 门控

门控顺序：

```text
G1：raw event → top-K / min-max 检查
G2：仅产生 base_write_active
G3：仅过滤 L0-base pair
Context：使用锚点豁免集合
```

写死：

```text
L0-base 写入集合 = G2 输出
L0-context 集合   = {P_POS_t, A_c} ∪ {G2 输出集合}
```

写入时 `A_c` 指本 tick 实际动作 `A_t`；查询时 `A_c` 指候选动作。
`P_POS_t` 为该 tick 写入阶段、下一 tick 读阶段可见的位置节点。

Context 构建：

```text
context_event = {P_POS_t, A_c} ∪ G2_output
for anchor in context_event:
    context = context_event \ {anchor}
```

因此：

```text
P_POS_t 和 A_c 无条件豁免侧抑制。
即使二者被 G2 抑制，也必须进入 context_event。
G2 的侧抑制不得把查询锚点从 ContextRecord 删除。
```

### 4.1 P_POS 跨 tick 时序（写死）

```text
tick t 末尾写入 ContextRecord：
  P_POS 使用 P_POS_t
  A 使用该 tick 实际动作 A_t

tick t+1 做 D2 查询：
  P_POS 使用 P_POS_t（上一 tick 写入时的位置）
  动作使用该 tick 的候选 A_c

即：查询时使用“上一 tick 写入时的 P_POS”，
不得使用 tick t+1 动作执行后的新位置替换。
```

声明：

```text
D2 预测的误差天然包含一 tick 的物理位移误差，
这是条件前向预测的固有属性。
```

## 5. 修复 3：侧抑制率阈值

```text
side_inhibition_rate =
  G2 移除节点数 / G1 输出节点数

rate > 0.5 → SIDE_INHIBITION_WARNING，总判定最多 PARTIAL
rate > 0.7 → SIDE_INHIBITION_OVER_STRICT，硬失败
```

## 6. 其余判据保持不变

物理死守：

```text
RF_ASYMMETRIC_REJECT = 0
查询平均耗时 ≤10 ms
S2 总查询 ≤20 s
3×3 边界统一对称
tie-break 字典序靠前保留
```

内存：

```text
≤27.6 MiB
```

门控：

```text
门控后 |A_t|≤12 tick 占比 ≥90%
```

条件查询：

```text
每个候选动作的覆盖 tick 占比 ≥50%
```

Context 大小：

```text
mean_context_size =
  所有已写 ContextRecord 的 |context| 的平均值

mean_context_size < 4
→ CONTEXT_TOO_SMALL 软警告
→ 总判定最多 PARTIAL
```

G1 skip：

```text
任一阶段 skip>30% → GATE1_OVER_SKIP，最多 PARTIAL
S1 skip>30% → S1_STARVATION
```

D2：

```text
A：S2>0.45 或 S3>0.167
B：S2>0.260 且 S3>0.250
A 且 B 才通过
A 满足但 B 不满足 → D2_SEESAW_REGRESSION
```

## 7. 硬失败

```text
内存 >27.6 MiB
门控后 |A_t|≤12 占比 <90%
RF_ASYMMETRIC_REJECT >0
查询平均 >10 ms 或 S2 总查询 >20 s
侧抑制率 >0.7
3×3 对称边界错误
```

任一触发即 FAIL，不接受加注后继续。

若 v2 仍出现 D2 跷跷板或低于 chance：

```text
v4 彻底止损。
MVP 永久保留 L0-L2。
不再做 v4 参数修补。
```

## 7.1 D2 查询路径

```text
对候选 A_c：
  context_query = {p:P_POS_t, a:A_c}
  只检索 ContextRecord：
    context_query ⊆ record.context
  score(anchor) += record.count，anchor ∈ v: 视觉节点
  expected_set = 正分 top-N，N=|actual_t|

L0-base 的 activate 不参与 D2 expected_set 计算。
L0-base 跨模态边为 0 不影响 D2。
```

## 7.2 新增报告项

```text
锚点豁免后的 context 大小分布：
  mean / p50 / p90 / p99 / max

CONTEXT_TOO_SMALL:
  mean_context_size < 4 → 软警告，最多 PARTIAL
```

## 8. v2 单测调整

保留 14 项行为测试的结构，但更新：

```text
corner RF 16
edge RF 24
internal RF 36

新增/改写：
  V_AGENT↔V_CELL 同域双向 RF 必须 ALLOW
  action↔proprio 必须 RF_REJECT
  context 必须包含被 G2 抑制的 P_POS_t
  context_event 必须恰为 {P_POS_t,A_t} ∪ G2_output
  tick t+1 查询必须使用 P_POS_t，而非动作后的新位置
  CONTEXT_TOO_SMALL 阈值触发正确
  side inhibition rate >0.5 产生警告
  side inhibition rate >0.7 产生硬失败
  test_l0base_cross_modal_edges_zero：
    视觉↔动作边必须为 0
```

测试还必须验证：

```text
L0-base 的视觉/动作/本体跨模态边数均为 0；
D2 查询路径不调用 L0-base.activate。
```

必须先通过 14 项 v2 行为测试，才允许跑只读回放。

## 9. 运行前完整性

```text
v3 sha256 前后一致
不修改 Gate 2 数据
世界 tick=0
新 tick=0
不写 DESIGN
```

