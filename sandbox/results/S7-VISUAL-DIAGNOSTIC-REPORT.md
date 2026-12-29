# S7 视觉断路诊断报告

日期：2026-11-03

状态：**历史诊断报告（视觉断路修复前）。断路位置已定位；未启动 S8，未加入 `learning_rate`。**

## 1. 结论先行

视觉链路没有“太安静”，也没有卡在 Retina 或检索阈值：

```text
Top-5 在 399 次相邻比较中变化 36 次（9.02%）
29 个不同的 Top-5 集合
最长连续不变 30 tick
Workspace 视觉 Surprise：A=18，B1=22
```

但正常 S7 中的 3 次 danger：

```text
tick 142、202、212
trigger_reason 全部为 COLLISION_FLAG_FALLBACK
与 Workspace SURPRISED tick 的交集为 0
```

关闭碰撞兜底后：

```text
Workspace Surprise：A 仍为 18，B1 仍为 22
Top-5 变化轨迹：完全不变
danger_signal：A 从 3 → 0，B1 从 3 → 0
```

因此断路点在：

```text
Environment collision flag
→ Retina collision
→ Hippocampus 的 collision fallback
→ danger_signal
```

而不是：

```text
视觉差异 / Surprise
→ danger_signal
```

Hippocampus 当前根本不读取 Workspace 的 Surprise 结果，也没有把检索差异
转成 danger。 Workspace 的 Surprise 是 Hippocampus 发完 context 之后才计算的。

## 2. 诊断 1：环境与 Top-5 变化

四个诊断运行（A/B1 × 碰撞开关）使用相同世界、相同 PRNG 和相同动作序列。
Retina Top-5 统计一致。

```text
相邻比较：399
发生变化的次数：36
变化率：9.0226%
不同 Top-5 集合：29
平均变化间隔：10.7838 tick
最长不变区间：30 tick
```

变化 tick 完整列表：

```text
12, 22, 32, 42, 52, 62, 72, 82, 92, 102,
112, 122, 132, 152, 162, 172, 182, 192,
222, 232, 242, 252, 262, 272, 282, 292,
302, 312, 322, 332, 342, 352, 362, 372,
382, 392
```

最高频 Top-5 集合：

| 出现次数 | 边缘集合 |
|---:|---|
| 50 | `V_EDGE_3_9, V_EDGE_3_8, V_EDGE_5_4` |
| 30 | `V_EDGE_5_8, V_EDGE_5_4` |
| 30 | `V_EDGE_3_7, V_EDGE_2_8, V_EDGE_2_9, V_EDGE_4_6, V_EDGE_5_4` |
| 21 | `V_EDGE_5_5` |

环境变化不频繁到噪声爆炸，也没有僵死。完整 400 tick 快照位于 JSON 的
`top5.series`，所有变化点及前后集合位于 `top5.changes`。

## 3. 诊断 2：Hippocampus 检索与 Surprise

S7 固定：

```text
rate_t = 0.5
base_threshold = 0.5
retrieval_threshold =
  0.5 - (0.5 - rate_t) * 0.5
= 0.5
```

视觉路径关闭碰撞触发时，400 tick 检索统计：

```text
有历史候选：381
无历史候选：19
接受检索：378
因阈值拒绝：3
```

Jaccard 距离 `1 - best_similarity`：

```text
n = 381（有候选的 tick）
mean = 0.011761
P50 = 0
P90 = 0
max = 0.571429
距离 > 0：12 tick
距离 ≥ 0.5：4 tick
```

这说明画面并非“完全没变化”，而且检索阈值确实在工作。

Workspace 结果：

```text
A 组 SURPRISED：18 / 400
B1 组 SURPRISED：22 / 400
```

A 的 18 次 Surprise 中，17 次与 Top-5 变化 tick 重合；唯一例外是 tick 80。
B1 的 22 次 Surprise 中，21 次与 Top-5 变化 tick 重合；唯一例外是 tick 1。

B1 的 22 次 Surprise 原因全部是 `NO_RETRIEVAL`：

```text
19 次：没有历史候选
3 次：候选相似度低于 0.5 阈值
```

不是 `RETRIEVAL_COMPARISON` 路径产生的高 Surprise。

完整 800 行逐 tick 数据：

```text
sandbox/results/s7_visual_per_tick.csv
字段：run, operator, tick, best_similarity, jaccard_distance,
      threshold, accepted, collision, danger_emitted, danger_reason
```

其中包括关闭碰撞触发后的 A/B1 各 400 tick，没有省略。

## 4. 诊断 3：3 次 danger 的真实源头

正常运行的 3 次 danger：

| tick | coordinate | trigger_reason | context_tick |
|---:|---|---|---:|
| 142 | `[4, 9]` | `COLLISION_FLAG_FALLBACK` | 141 |
| 202 | `[3, 9]` | `COLLISION_FLAG_FALLBACK` | 201 |
| 212 | `[3, 9]` | `COLLISION_FLAG_FALLBACK` | 211 |

三次全部来自碰撞标志兜底，没有一次来自视觉节点中的 `COLLISION`
节点，也没有一次来自视觉 Surprise tick。

关闭碰撞兜底后：

| 组 | Workspace Surprise | Top-5 变化 | danger_signal | collision-without-danger |
|---|---:|---:|---:|---:|
| A | 18 | 36 | 0 | 3 |
| B1 | 22 | 36 | 0 | 3 |

这排除了“环境太无聊”和“阈值太严导致完全没 Surprise”两种解释。
视觉 Surprise 确实存在，只是没有连线到 danger。

## 5. 断路代码

### 5.1 World 产生碰撞状态

```python
def _apply_action_record(self, record: dict, event: Event) -> None:
    action = str(record["action"])
    result = self.environment.step(action)
    ...
    self.last_collision = bool(result["collision"])
```

下一次观测把该状态写入 `flash`：

```python
payload = {
    ...
    "flash": self.last_collision,
    ...
}
```

### 5.2 Retina 转发为 collision

```python
self.emit(
    "retina.output",
    {
        ...
        "collision": bool(event.payload.get("flash", False)),
        ...
    },
)
```

### 5.3 Hippocampus 的兜底分支

```python
danger = next(
    (node for node in actual if "COLLISION" in node),
    None,
)
danger_reason = "VISUAL_NODE_COLLISION" if danger is not None else None
if (
    danger is None
    and event.payload.get("collision")
    and self.collision_danger_enabled
):
    danger = actual[0] if actual else None
    danger_reason = "COLLISION_FLAG_FALLBACK"
if danger is not None:
    danger_event = self.emit_danger(
        danger,
        tick,
        event,
        record=previous_record or record,
        reason=danger_reason,
    )
```

关键事实：

```text
if danger is not None:
```

之前的判断完全不读取：

```text
best_similarity
retrieval_threshold
1 - best_similarity
Workspace.surprise_value
Workspace.situation
```

Workspace 的 Surprise 计算发生在 Hippocampus 发出 context 之后：

```text
Hippocampus 决定是否发 danger
→ 发 hippocampus.context
→ Workspace 才计算 predictive/retrieval Surprise 并写 workspace.log
```

因此目前不存在“Workspace Surprise → danger”的反馈路径。

## 6. 碰撞兜底时下游链路是通的

以 tick 142 为例：

```text
danger_signal:
  timestamp = 14.319999999999967
  coordinate = [4, 9]
  trigger_reason = COLLISION_FLAG_FALLBACK

spine.action_command:
  timestamp = 14.370140999999997
  coordinate = [4, 9]
  merged_signal_count = 1

world.update / danger decision:
  timestamp = 14.500145999999996
  result = STUCK_AT_CENTER
```

这说明：

```text
Hippocampus → Spine → World
```

在碰撞触发时能够传递坐标并驱动退避决策。断开的不是下游执行链，而是
上游“视觉意外是否允许触发 danger”的判定。

## 7. S8 禁止项核验

```text
S8 启动：未启动
learning_rate 实现：0
新赫布更新：0
新 WTA：0
拓扑修改：0
```

本次只增加了诊断开关与观测字段：

```text
collision_danger_enabled=False
```

默认值仍为 `True`，因此没有改变 S7 原运行路径。

## 8. 基础设施

四次诊断均：

```text
world.tick = 400 / 400
DEADLOCK_DETECTED = 0
MAX_SIM_TIME = 0
fallback_trigger_count = 0
empty_queue_exits = 0
no_progress_cycles = 0
最大队列积压 = 10
```

| 运行 | EventBus 事件 | 峰值内存 |
|---|---:|---:|
| A + collision | 2897 | 3.062479 MiB |
| A visual-only | 2885 | 3.047801 MiB |
| B1 + collision | 2897 | 3.056765 MiB |
| B1 visual-only | 2885 | 3.046695 MiB |

外部总耗时：**3.3367328s**。

## 9. 测试

```text
多脑区专项测试：37/37 PASS
全量回归：148/148 PASS
test_s7_visual_only_disables_collision_danger_fallback：PASS
test_s7_danger_signal_does_not_modify_spine_l0_topology：PASS
v3 SHA256 保持：
085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

## 10. 最终诊断

```text
Retina/环境过静：否
Hippocampus 无视觉 Surprise：否
检索阈值导致完全断路：否
碰撞兜底劫持 danger：是
视觉 Surprise → danger 连线缺失：是
碰撞触发后的 Hippocampus → Spine → World 链：通
```

修复前不应启动 S8。当前只完成诊断，没有加入任何学习规则。
