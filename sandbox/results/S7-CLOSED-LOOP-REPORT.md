# S7 具身闭环报告

状态：**历史报告（视觉断路修复前）。路线 A 解耦通过，无死锁；危险退避全部由碰撞兜底触发并卡在中心。**

日期：2026-11-03

## 1. 存活底线

A 组与 B1 组都完成 400 个 `world.tick`。

| 指标 | A | B1 |
|---|---:|---:|
| `DEADLOCK_DETECTED` | 0 | 0 |
| `MAX_SIM_TIME` 触发 | 0 | 0 |
| `fallback_trigger_count` | 0 | 0 |
| `empty_queue_exits` | 0 | 0 |
| 无推进循环 | 0 | 0 |
| 最大队列积压 | 10 | 10 |
| 最终逻辑时间 | 40.43s | 40.43s |
| HALT | 无 | 无 |
| 时间倒退步数 | 0 | 0 |

时间戳按事件总线协议保持非递减，但不做“所有事件严格递增”的断言：

```text
非递减：PASS
倒退：0
相同时间戳相邻事件：345
```

同时刻事件由预注册优先级和 `event_seq` 排序，这是 EventBus 原有语义，
不是时间倒流。

## 2. 拓扑纯净

新增并执行：

```text
test_s7_danger_signal_does_not_modify_spine_l0_topology
```

测试向同一 tick 注入两条 `danger_signal`，只允许 Spine：

```text
记录原始信号数与合并数
按 event_seq 选择最大者
构造 spine.action_command
```

测试结果：

```text
Spine L0 snapshot before == after
合并后只产生 1 条 action_command
最终坐标取 event_seq 更大的 [4, 6]
PASS
```

`danger_signal` 没有进入 `activate()`，没有学习新边，也没有修改权重。

## 3. 路线 A 解耦证明

### 3.1 World 的依赖注入

```python
class ClosedLoopWorld(BrainModule):
    def __init__(
        self,
        start=(5, 5),
        prng_seed: int = 20261103,
        max_ticks: int = 400,
    ):
```

World 的构造签名不包含 Workspace 实例、Workspace 状态或 Workspace 回调。
A/B 的动作只由环境、PRNG、危险坐标和边界规则决定。

### 3.2 新增架构通路

```text
Hippocampus --hippocampus.danger_signal--> Spine
Spine --spine.action_command--> World
World --world.update (+0.1s)--> environment
World --world.tick (+1e-6s after sample)--> Retina
```

`Spine → World / spine.action_command` 是 S7 新增的必要专线。

### 3.3 X/Y 事件差异

| 配置 | EventBus 事件 |
|---|---:|
| X：Workspace 启用 | 2897 |
| Y：Workspace 完全禁用 | 2497 |
| 差值 | 400 |

按 topic 比较，X−Y 唯一非零差异：

```json
{"workspace.log": 400}
```

X/Y 各自使用独立 EventBus：

```text
X: initial event_seq=0, first=1, last=2897
Y: initial event_seq=0, first=1, last=2496
```

两者没有共享事件序号。动作决策序列和同 tick 合并后的危险坐标序列逐项一致：

```text
action_sequence_equal = true
danger_coordinate_sequence_equal = true
ROUTE_A_DECOUPLED = PASS
```

同 tick 危险坐标序列：

```text
(142, [4, 9])
(202, [3, 9])
(212, [3, 9])
```

## 4. 坐标保留证据

Hippocampus 发送危险事件时的真实代码：

```python
coordinate = list(record.position) if record.position is not None else None
return self.emit(
    "hippocampus.danger_signal",
    {
        "tick": tick,
        "danger_node": dangerous_node,
        "coordinate": coordinate,
        "coordinate_source": "ContextRecord.position",
        "context_tick": record.tick,
        ...
    },
    ...
)
```

这里的 `record.position` 是检索发生前的历史 `ContextRecord.position`。
它不是外部物理危险源坐标。

Spine 构造动作命令时原样读取坐标：

```python
coordinate = danger_event.payload.get("coordinate")
command = self.emit(
    "spine.action_command",
    {
        "tick": tick,
        "coordinate": coordinate,
        "coordinate_source": "ContextRecord.position",
        "source_event_seq": danger_event.event_seq,
        ...
    },
    target_module="World",
    caused_by=danger_event,
)
```

没有重新计算、截断或改写 `(x, y)`。

## 5. 动作与退避结果

| 指标 | A | B1 |
|---|---:|---:|
| 实际移动次数 | 37 | 37 |
| 随机尝试 | 40 | 40 |
| 随机实际移动 | 37 | 37 |
| 随机被边界挡住 | 3 | 3 |
| 原始 `danger_signal` | 3 | 3 |
| 合并后退避决策 | 3 | 3 |
| 实际移动退避 | 0 | 0 |
| `STUCK_AT_BOUNDARY` | 0 | 0 |
| `STUCK_AT_CENTER` | 3 | 3 |
| `effective_retreat_rate` | 0 / 3 = 0% | 0 / 3 = 0% |
| `WORLD_BOUNDARY_COLLISION` | 3 | 3 |
| 边界碰撞率（3 / 37 实际动作） | 8.1081% | 8.1081% |

动作源分布：

```text
随机游走 / 实际移动总数：100%
危险退避 / 实际移动总数：0%
STUCK_AT_BOUNDARY / 原始 danger_signal：0%
STUCK_AT_CENTER / 原始 danger_signal：100%
```

3 次危险决策中，历史坐标与 Agent 当前坐标完全重合：

```text
tick 142: agent=(4,9), danger=(4,9) → STUCK_AT_CENTER
tick 202: agent=(3,9), danger=(3,9) → STUCK_AT_CENTER
tick 212: agent=(3,9), danger=(3,9) → STUCK_AT_CENTER
```

这不是坐标丢失，而是规则本身的结果：当前感知异常对应的最近历史位置
与当前位置相同，因此 `dx=dy=0` 分支必须原地不动。

A/B 都收到 3 次危险信号，因为当前 `danger_signal` 由碰撞触发，
而不是由 Workspace 的 Surprise 触发。预期中的“A 组更多危险退避”没有出现。

## 6. 轨迹覆盖

| 指标 | A | B1 |
|---|---:|---:|
| 独立覆盖格数 | 20 | 20 |
| 覆盖率（20 / 37 实际动作） | 54.0541% | 54.0541% |
| 随机游走覆盖格数 | 20 | 20 |
| 退避覆盖格数 | 0 | 0 |

覆盖率分母严格使用“随机实际移动 + 危险实际移动”，STUCK 不计入分母。

前 20 个动作决策：

```text
(10, UP, RANDOM_WALK)
(20, DOWN, RANDOM_WALK)
(30, DOWN, RANDOM_WALK)
(40, DOWN, RANDOM_WALK)
(50, DOWN, RANDOM_WALK)
(60, DOWN, RANDOM_WALK)
(70, UP, RANDOM_WALK)
(80, LEFT, RANDOM_WALK)
(90, UP, RANDOM_WALK)
(100, DOWN, RANDOM_WALK)
(110, RIGHT, RANDOM_WALK)
(120, DOWN, RANDOM_WALK)
(130, LEFT, RANDOM_WALK)
(140, DOWN, RANDOM_WALK, blocked)
(142, STUCK, STUCK_AT_CENTER)
(150, LEFT, RANDOM_WALK)
(160, LEFT, RANDOM_WALK)
(170, RIGHT, RANDOM_WALK)
(180, LEFT, RANDOM_WALK)
(190, RIGHT, RANDOM_WALK)
```

“远离历史位置”会天然抑制回访，覆盖率会被规则结构性压低；
本轮 54.05% 不能解释成探索能力上限。

## 7. 自激与侧缘指标

Agent 自身边缘占比定义为：

```text
Agent 所在格及其 8 邻域的 Laplacian 响应之和
------------------------------------------------
全图 100 格 Laplacian 响应之和
```

400 tick 结果：

```text
均值：0.434479
P50：0.36
P90：0.727273
P99：1.0
最大：1.0
```

该比例没有持续贴近 1.0，说明视网膜没有被 Agent 自身完全淹没。

Workspace 叙事分布：

| 指标 | A | B1 |
|---|---:|---:|
| ROUTINE | 382 | 378 |
| SURPRISED | 18 | 22 |
| 广播次数 | 18 | 22 |
| focus-node 熵 | 3.350209 | 3.204448 |

## 8. 时序链

随机动作 tick 390：

```text
随机决策：39.2503889999999
world.update：39.3503899999999      (+0.100001s)
下一 world.tick：39.40039099999989  (> update)
Retina 输入：39.40039099999989      (> update)
Retina 输出：39.45039099999989      (> update)
```

危险动作 tick 142：

```text
danger_signal：14.319999999999967
action_command：14.370140999999997
world.update：14.500145999999996
```

`world.update` 使用预注册 `delay=0.1`。实际时间差为 0.130005s，
不小于 0.1s；差额来自模块本地逻辑时钟不得回退的约束。

## 9. 测试与资源

```text
多脑区专项测试：37/37 PASS
全量回归：148/148 PASS
test_s7_danger_signal_does_not_modify_spine_l0_topology：PASS
World 无 Workspace 构造依赖：PASS
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

资源：

| 配置 | 峰值内存 |
|---|---:|
| A / X | 2.928188 MiB |
| B1 | 2.923176 MiB |
| A / Y | 2.047610 MiB |

三次闭环顺序执行总耗时：**2.3364408s**。

## 10. 判定

```text
闭环通路：PASS
Spine → World 动作专线：PASS
L0 拓扑纯净：PASS
ROUTE_A_DECOUPLED：PASS
死锁/时间上限/队列爆炸：未触发
危险退避有效移动：0 / 3
轨迹探索：37 步，覆盖 20 格
```
