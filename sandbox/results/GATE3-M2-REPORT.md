# Gate 3-M2 模块化只读回放报告

状态：**FAIL；L3-M 模块化止损，保留单体图 MVP。**

日期：2026-10-27

## 0. 结果摘要

```text
M2 result: FAIL
S2 preset outcome: FAIL
S3 preset outcome: PARTIAL
hard failures: ['BINDING_LOW_ACTIVATION']
```

Binding 最终图有 423/521 个孤立节点，`isolated_ratio=0.8119>0.5`，硬触发 `BINDING_LOW_ACTIVATION`，因此总判定为 FAIL。

## 1. 数据与完整性

```text
范围：t=1..900
动作 top-1 起点：t=2
Gate 2 回放记录：900
新世界 tick：0
新 tick：0
Binding writes in measured range：900
Initial Binding write：1
Total Binding learns：901
EXTERNAL in scope：False
P_EXT_1 in scope：False
```

模块词典：

| 模块 | 节点数 |
| --- | --- |
| L0-Visual | 402 |
| L0-Action | 5 |
| L0-Proprio | 114 |
| Binding | 521 |

## 附录 A：M1 测试覆盖映射

M1 验收时 13 个测试覆盖 14 个检查点；M2 预注册另加 `test_action_self_transition`。

| M1 测试函数 | 覆盖检查点 |
| --- | --- |
| test_four_independent_instances_and_fixed_dictionaries | #1 + #2 |
| test_reserved_multimodal_namespaces_are_empty | #3 |
| test_visual_rejects_action_node | #4 |
| test_action_rejects_visual_node | #5 |
| test_proprio_rejects_binding_node | #6 |
| test_binding_rejects_raw_visual_node | #7 |
| test_binding_rejects_multiple_nodes_from_same_modality | #8 |
| test_binding_rejects_unregistered_namespace_node | #9 |
| test_one_write_per_module_per_tick | #10 |
| test_module_connection_state_is_isolated | #11 |
| test_binding_to_visual_path_uses_visual_activation | #12 |
| test_visual_expectation_returns_empty_when_insufficient | #13 |
| test_top1_tie_breaks_by_node_id | #14 |
| test_action_self_transition | M2 新增动作自转移检查 |

## 附录 B：动作 top-1 分布（t>=2）

| 阶段 | UP | DOWN | LEFT | RIGHT | STAY | n | 最大占比 | 熵 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 39 | 34 | 42 | 41 | 43 | 199 | 0.21608 | 2.317174 | OK |
| S2 | 62 | 67 | 104 | 98 | 69 | 400 | 0.26 | 2.288447 | OK |
| S3 | 75 | 68 | 74 | 74 | 9 | 300 | 0.25 | 2.133361 | OK |

Binding 的 `b:a` 代表分布：

| 阶段 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| S1 | 39 | 34 | 42 | 41 | 43 |
| S2 | 62 | 67 | 104 | 98 | 69 |
| S3 | 75 | 68 | 74 | 74 | 9 |

三阶段的 Binding 动作代表分布均与动作子图 top-1 分布一致；动作子图本身没有触发 `ACTION_TOP1_LOCKED`。

## 附录 C：Binding 稀疏性

| 指标 | 值 | 阈值/说明 |
| --- | --- | --- |
| b: 总节点数 | 521 | 预注册 521 |
| 边数 | 389 | — |
| 孤立节点数 | 423 | — |
| isolated_ratio | 0.8119 | >0.5 FAIL |
| 平均度数 | 1.493282 | — |
| 最大连通分量 | 98 | — |
| 平均点亮率 | 0.1881 | <0.05 FAIL |
| 最小点亮率 | 0.1881 | 报告 |

每动作点亮率：

| 动作 | 非零节点 | 点亮率 |
| --- | --- | --- |
| UP | 98 | 0.1881 |
| DOWN | 98 | 0.1881 |
| LEFT | 98 | 0.1881 |
| RIGHT | 98 | 0.1881 |
| STAY | 98 | 0.1881 |

**BINDING_SPARSE_ISOLATED = True**

**BINDING_LOW_ACTIVATION = True**

## 附录 D：映射穿透率

| 阶段 | 平均 binding 激活 | 平均 S_v | 平均 visual 激活 | expected 完整率 | 平均 Jaccard |
| --- | --- | --- | --- | --- | --- |
| S1 | 33.756 | 26.878 | 107.628 | 0.984 | 0.013081 |
| S2 | 81.53 | 74.53 | 297.9925 | 1 | 0.031 |
| S3 | 97.66 | 90.66 | 362.65 | 1 | 0 |

## 附录 E：单模态缺失 / 空 tick

| 阶段 | 视觉缺失 | 动作缺失 | 本体缺失 | 单模态缺失 tick | 两模态缺失 tick | 三模态全空 tick |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3 | 0 | 0 | 0 | 0 | 0 | 0 |

## 附录 F：5×5 混淆矩阵

### S1

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 39 | 1 | 0 | 0 | 0 |
| DOWN | 33 | 1 | 0 | 0 | 0 |
| LEFT | 41 | 0 | 0 | 0 | 1 |
| RIGHT | 41 | 0 | 0 | 0 | 0 |
| STAY | 43 | 0 | 0 | 0 | 0 |

### S2

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 61 | 0 | 0 | 0 | 0 |
| DOWN | 67 | 0 | 0 | 0 | 0 |
| LEFT | 104 | 0 | 0 | 0 | 0 |
| RIGHT | 99 | 0 | 0 | 0 | 0 |
| STAY | 69 | 0 | 0 | 0 | 0 |

### S3

| 实际 \ 识别 | UP | DOWN | LEFT | RIGHT | STAY |
| --- | --- | --- | --- | --- | --- |
| UP | 75 | 0 | 0 | 0 | 0 |
| DOWN | 68 | 0 | 0 | 0 | 0 |
| LEFT | 75 | 0 | 0 | 0 | 0 |
| RIGHT | 73 | 0 | 0 | 0 | 0 |
| STAY | 9 | 0 | 0 | 0 | 0 |

## 附录 G：每动作识别率与标准差

| 阶段 | UP | DOWN | LEFT | RIGHT | STAY | 标准差 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 0.975 | 0.029412 | 0 | 0 | 0 | 0.387226 |
| S2 | 1 | 0 | 0 | 0 | 0 | 0.4 |
| S3 | 1 | 0 | 0 | 0 | 0 | 0.4 |

## 附录 H：D2 与判定基准

| 阶段 | 准确率 | chance | 预设判定 | 说明 |
| --- | --- | --- | --- | --- |
| S1 | 0.2 | 0.215 | REPORT_ONLY | 只报告，不参与总判定 |
| S2 | 0.1525 | 0.26 | FAIL | <0.21 FAIL；0.21–0.45 PARTIAL；>0.45 PASS |
| S3 | 0.25 | 0.25 | PARTIAL | <0.167 FAIL；0.167–0.29 PARTIAL；>0.29 PASS |

S2=0.1525 < 0.21，S2 FAIL。S3=0.25 位于 0.167–0.29，S3 PARTIAL。即使没有硬防御，按总判定规则 S2 与 S3 也都不满足 PASS。

## 附录 I：空候选、平票与 Jaccard

| 阶段 | 空候选 tick | 空候选率 | 平票 tick | 平票率 | 平均 Jaccard | 稀疏硬失败 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 6 | 0.03 | 195 | 0.975 | 0.013081 | 否 |
| S2 | 0 | 0 | 400 | 1 | 0.031 | 否 |
| S3 | 0 | 0 | 300 | 1 | 0 | 否 |

空候选率按阶段独立判定；S3=0，不存在被 S1/S2 平均稀释的问题。S2/S3 平票率均为 100%，tie-break 固定选 UP。

每候选空候选次数：

| 阶段 | UP | DOWN | LEFT | RIGHT | STAY | 空候选 tick 列表 |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 4 | 2 | 3 | 6 | 1 | 1, 2, 3, 4, 5, 6 |
| S2 | 0 | 0 | 0 | 0 | 0 | 无 |
| S3 | 0 | 0 | 0 | 0 | 0 | 无 |

## 附录 J：硬防御日志

```text
BINDING_LOW_ACTIVATION
```

动作 top-1 未锁死，空候选率未触发；总 FAIL 由 Binding 孤立率触发。

## 附录 K：快照边界校验

| tick | source tick | source l0_tick | 四模块 clock | 一致 |
| --- | --- | --- | --- | --- |
| 1 | 0 | 1 | 1.0/1.0/1.0/1.0 | 是 |
| 200 | 199 | 200 | 200.0/200.0/200.0/200.0 | 是 |
| 600 | 599 | 600 | 600.0/600.0/600.0/600.0 | 是 |
| 900 | 899 | 900 | 900.0/900.0/900.0/900.0 | 是 |

## 附录 L：vendor sha256

```text
before: 085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
after:  085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
match:  是
```

## 附录 M：调用计数

```text
Gate 2 records replayed: 900
world ticks generated: 0
new ticks generated: 0
initial binding write: 1
measured binding writes: 900
total binding learns: 901
```

回放是允许的只读操作；新世界 tick 和新 tick 均为 0。

## 附录 N：Q3C-v2 对照口径

```text
Q3C SUM加法：S2=0.21，S3=0.29
Q3C-v2 PMI：S2=0.45，S3=0.167
M2 S2=0.1525 < 0.21 → FAIL
M2 S3=0.25 ∈ [0.167,0.29] → PARTIAL
```

## 执行前与回归测试

```text
test_action_self_transition: PASS
module tests: 14/14 PASS
full sandbox regression: 74/74 PASS
```

`test_action_self_transition` 验证连续相同动作不产生 `(a:A, a:A)` 自环，同时动作节点计数增加。

## 结论

M2 判 **FAIL**。Binding 最终 423/521 节点孤立，触发硬防御 `BINDING_LOW_ACTIVATION`；同时 S2 D2 低于 0.21。模块化不改善跨模态识别，保留单体图 MVP。不写 DESIGN，不运行新 tick，不继续调 K_bind、模块划分或 b→v 路径。

本结果为沙盒观察，不新增 CLAIMS-REGISTRY 条目。
