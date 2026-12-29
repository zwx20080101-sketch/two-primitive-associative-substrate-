# S8 赫布学习预注册

日期：2026-11-03

状态：**执行前冻结。**

## 1. 目的

验证视觉节点与危险动作之间的 STDP/WTA 权重，在相同初始 PRNG 种子下，
是否使学习组与冻结权重基线组的危险转向分布产生显著差异。

本轮只修改 S7 的动作方向选择与动作后学习，不加入 Reward/Loss，
不改变 World 的 10 tick 随机游走节律，不改变 S7 的视觉 danger 触发规则。

## 2. 状态与数据流

新增事件：

```text
World --world.action_done--> Spine
```

事件只在移动实际执行后广播。`STUCK_AT_BOUNDARY` 和
`STUCK_AT_CENTER` 不产生学习样本。

Spine 持久化：

```text
recent_active_visuals[(visual_node)] = (activation, timestamp)
action_weights[(visual_node, action)] = weight
```

视觉缓存窗口：

```text
0.5 逻辑秒
```

缓存超时清理由 Spine 自身完成，并通过事件时间戳判断。

## 3. STDP 学习公式

危险动作完成时，事件携带该次视觉危险的归一化
`surprise_value = visual_distance = 1 - best_similarity`。

学习率：

```text
if surprise_value < 0.2:
    lr = 0.0
else:
    lr = min((surprise_value - 0.2) * 5.0, 3.0)
```

对 0.5 秒窗口内每个视觉节点 `v`，WTA：

```text
activation_sum = sum(cached_activation[k] for k in cached_visuals) + 1e-6
delta_w = lr * DELTA_POOL * cached_activation[v] / activation_sum
new_weight = min(W_MAX, old_weight + delta_w)
```

固定参数：

```text
DELTA_POOL = 1.0
W_MAX = 10.0
```

`action_weights` 只增不减。旧的 L0 拓扑学习路径不删除边，也不降低边权。

## 4. 危险动作方向

Danger 仍由 S7 的 `VISUAL_DIFFERENCE` 触发。

动作得分：

```text
score(action) =
    sum(cached_activation[node] * action_weights[(node, action)]
        for node in recent_visuals)
```

如果四个动作得分全为 0：

```text
从 UP/DOWN/LEFT/RIGHT 中由独立 danger PRNG 随机选择
```

否则选择最高分动作；同分按 `UP, DOWN, LEFT, RIGHT` 字典序确定。

S7 的 dx/dy 退避只保留为旧模式；S8 模式下 World 使用 Spine 在
`spine.action_command.suggested_action` 中给出的动作，不再自行计算方向。

随机游走仍由 World 的独立 PRNG 控制，严格保持每 10 tick 一次。

## 5. 实验组

固定随机种子：

```text
20261103
```

每组运行 400 world tick：

```text
Baseline：learning_enabled=False，lr 恒为 0
Learning：learning_enabled=True，使用上述 STDP/WTA
```

两组使用相同的 World 随机游走 PRNG 种子和相同的 danger 方向 PRNG 种子。
闭环动作不同后环境可能分叉；报告必须明确这一事实，不能把后续环境差异
误称为统计噪声。

## 6. 样本与统计

危险样本定义为合并后的 `VISUAL_DIFFERENCE` 决策。

```text
如果 Baseline 或 Learning 的危险决策数 < 30：
    HALT(INSUFFICIENT_DANGER_SAMPLES)
```

转向分布只统计实际移动的危险动作，不把 STUCK 当作方向。

比较 Baseline 与 Learning 的四方向计数，使用 Pearson 卡方检验：

```text
chi2 = sum((observed - expected)^2 / expected)
df = 3
PASS = p < 0.05
```

样本量不足或任一期望频数不可计算时不伪造 p 值，直接 REPORT/HALT。

## 7. 必报数据

```text
Baseline / Learning 的危险决策数
实际退避移动数
四方向计数与转向比例
chi2、df、p
action_weights 非零边数、更新次数、最小值、最大值
被增加的具体边样例
学习组与基线组覆盖格数、动作源分布
事件积压、HALT、时间倒退、最大逻辑时间
```

## 8. 失败条件

```text
DEADLOCK_DETECTED
MAX_SIM_TIME
时间倒退
危险样本 < 30
action_weights 非零边数为 0
W_MAX 越界
```

任一条件出现即记录，不调参重跑。

## 9. 统计解释边界

`p < 0.05` 只证明在本次闭环、该种子下，学习组危险转向分布与冻结基线
存在统计差异；它不单独证明“理解”“意识”或通用智能。不同环境相位导致
的闭环分叉必须保留在解释中。
