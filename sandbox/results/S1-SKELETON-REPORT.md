# S1 多脑区骨架数据报告

状态：**基础设施骨架跑通；不评价 A/B 算子优劣。**

日期：2026-10-27

## 1. 范围

```text
World publisher：200 个 world.tick
A 组：predictive Surprise
B1 组：retrieval Surprise
两组其他模块与输入完全相同
未运行 S2/S3，未填 Laplacian/Max/Jaccard 优化器
```

本报告只列基础设施指标，不做 A/B 算法归因。

## 2. 总览

| 指标 | A 组 | B1 组 |
|---|---:|---:|
| world.tick 注入 | 200 | 200 |
| world.tick 处理 | 200 | 200 |
| EventBus 事件总数 | 1788 | 1790 |
| 最大队列积压 | 387 | 388 |
| 空队列退出 | 0 | 0 |
| 无新事件推进循环 | 0 | 0 |
| 兜底触发 | 0 | 0 |
| 最终逻辑时间 | 190.12 | 190.62 |
| Workspace 解释日志 | 200 | 200 |
| 峰值内存 | 0.922793 MiB | 0.924514 MiB |

两次 A/B 在同一进程内完成，外部测得总耗时：

```text
0.2907385 s
```

## 3. 五模块事件处理计数

| 模块 | A 组 done | B1 组 done |
|---|---:|---:|
| Retina | 200 | 200 |
| Spine | 228 | 228 |
| Glia | 380 | 381 |
| Hippocampus | 228 | 228 |
| Workspace | 980 | 981 |

差值来自 Workspace 在 B1 组多产生 1 次合法调制事件链，不构成算法效果结论。

## 4. EventBus 主题计数

| 主题 | A 组 | B1 组 |
|---|---:|---:|
| world.tick | 200 | 200 |
| retina.output | 200 | 200 |
| retina.flash_signal | 14 | 14 |
| spine.activation | 228 | 228 |
| proprio.output | 200 | 200 |
| hippocampus.context | 200 | 200 |
| hippocampus.danger_signal | 14 | 14 |
| glia.modulation | 380 | 381 |
| workspace.log | 200 | 200 |
| workspace.modulation_request | 152 | 153 |

三条专线均有真实事件通过；优先级仅用于同一时间戳排序。

## 5. WARNING

| WARNING | A 组 | B1 组 |
|---|---:|---:|
| `WORKSPACE_FUSED_WARNING` | 3 | 3 |

无 `EMPTY_EVIDENCE`，无 `INTERPRETATION_DRIFT`，无死锁或时间违规。

## 6. 骨架期发现并修复的问题

运行过程中真实遇到并修复：

1. Glia 浮点累加出现 `0.8000000000000003`，内部融合改为按
   预注册边界 clamp，同时保留外部非法参数的 HALT。
2. Workspace 普通 tick 曾因只从 diff 取证据而产生伪
   `EMPTY_EVIDENCE`；改为 diff 为空时使用 actual 的 top-2 证据。
3. 进入 FUSED 后连续 surprise 计数未清零；已按规范清零。

## 7. 静态与硬约束验证

```text
wall clock import/call：0（AST 扫描）
Workspace 直接引用 SynapseNet：0
Workspace 生成感觉节点：0
五模块以外模块注册：HALT
直接专线白名单外连接：HALT
因果倒流：HALT
时间倒退：HALT
空队列死锁：HALT
逻辑时间超限：HALT
事件爆炸：HALT
```

骨架单测：

```text
25/25 PASS
```

其中包含要求的：

```text
test_no_wall_clock
test_workspace_never_produces_sensory_nodes
test_evidence_drift_warning
test_priority_ordering_same_timestamp
test_causal_violation
test_no_priority_preemption
```

## 8. 边界声明

- 未实现 Retina Laplacian。
- 未实现 Spine Max 优化器。
- 未实现完整 Jaccard 检索器。
- A/B 仅验证事件链是否通畅。
- 不据此判断哪个 Surprise 算子更好。
- 未运行 S2/S3′。

