# S8 赫布学习首轮回放报告

日期：2026-11-03

状态：**HALT(INSUFFICIENT_DANGER_SAMPLES)。未计算或宣称有效 p 值。**

## 1. 结论先行

STDP/WTA 已真实更新动作权重，但预注册的样本底线没有达到：

```text
Baseline 危险决策：19 < 30
Learning 危险决策：16 < 30
```

按 `S8-HEBBIAN-PREREG.md`，本次统计无效，状态为：

```text
HALT(INSUFFICIENT_DANGER_SAMPLES)
```

没有更换 seed、没有降低 30 次样本门槛、没有调学习参数重跑。

## 2. 两组设置

共同设置：

```text
400 world tick
seed = 20261103
Surprise = Hippocampus visual_distance = 1 - best_similarity
delta_pool = 1.0
W_MAX = 10.0
visual cache = 0.5s
Workspace→Glia 调制：关闭
```

Baseline：

```text
hebbian_learning = false
action_weights 始终为空
危险方向全部由独立 PRNG 随机选择
```

Learning：

```text
hebbian_learning = true
每次危险动作完成后执行 STDP/WTA
```

两组使用相同初始 seed，动作路径在 tick 152 首次分叉。

## 3. 学习公式

```text
surprise_value = visual_distance

if surprise_value < 0.2:
    lr = 0
else:
    lr = min((surprise_value - 0.2) * 5.0, 3.0)

activation_sum = sum(recent_visual_activation) + 1e-6
delta_w = lr * delta_pool * activation(v) / activation_sum
weight = min(10.0, weight + delta_w)
```

方向分数：

```text
score(A) = sum(activation(v) * weight(v, A))
```

所有权重为 0 时用独立危险 PRNG 随机选方向；否则选最高分动作。

## 4. 危险与转向

| 指标 | Baseline | Learning |
|---|---:|---:|
| 危险决策 | 19 | 16 |
| 危险实际移动 | 18 | 11 |
| `STUCK_AT_BOUNDARY` | 1 | 5 |
| `STUCK_AT_CENTER` | 0 | 0 |
| 有效退避率 | 18/19 = 94.74% | 11/16 = 68.75% |
| 危险触发率 | 19/400 = 4.75% | 16/400 = 4.00% |
| 危险动作占全部动作 | 18/52 = 34.62% | 11/41 = 26.83% |

四方向计数：

| 组 | UP | DOWN | LEFT | RIGHT |
|---|---:|---:|---:|---:|
| Baseline | 3 | 8 | 4 | 3 |
| Learning | 1 | 10 | 0 | 0 |

Learning：

```text
ZERO_WEIGHT_RANDOM：3
WEIGHTED_ARGMAX：13
学习后权重方向选择率：13 / 16 = 81.25%
```

Baseline 的 19 次危险决策全部为 `ZERO_WEIGHT_RANDOM`。

学习组呈现明显 DOWN 偏置，但只有 11 个实际危险移动方向样本；
这不是可用于显著性验证的充分样本。

## 5. 卡方检验

预注册门槛未通过，因此统计拒绝执行：

```text
危险样本不足
→ 不计算 chi-square
→ 不报告 p 值
```

结果字段：

```json
{
  "chi2": null,
  "df": 3,
  "p_value": null,
  "valid": false,
  "reason": "INSUFFICIENT_DANGER_SAMPLES"
}
```

即使四方向计数表面上差异很大，也不能将这次结果判为 PASS。

## 6. 权重变化

Learning 组：

```text
权重更新次数：40
非零 action-weight 边：14
权重均值：1.846938
P50：1.321154
P90：3.332741
P99：6.746294
最大权重：6.746294
最小单次增量：0.341108
最大单次增量：1.499999
```

所有更新满足：

```text
new_weight >= previous_weight
new_weight <= W_MAX = 10.0
```

部分被增加的边：

| visual node | action | final weight |
|---|---|---:|
| `V_EDGE_5_4` | DOWN | 6.746294 |
| `V_EDGE_4_7` | DOWN | 3.332741 |
| `V_EDGE_5_6` | DOWN | 2.431033 |
| `V_EDGE_3_8` | DOWN | 1.992619 |
| `V_EDGE_5_9` | DOWN | 1.800058 |

没有发生 W_MAX 饱和，权重并非全图等值。

`action_weights` 是 Spine 实例的持久属性；单测验证跨更新保留、只增不减，
且 `world.action_done → Spine` 的学习更新不修改 L0 拓扑快照。

## 7. 学习动作链样例

第一次真正更新权重的危险动作发生在 tick 32：

```text
visual cache 节点数：2
surprise_value：1.0
learning_rate：3.0
changed_weight_count：2
```

后续到 tick 152，Baseline 与 Learning 的轨迹开始分叉。之后 Learning
越来越多地选择已有权重的 DOWN 方向，并出现 5 次边界 STUCK。

## 8. 资源与存活

| 指标 | Baseline | Learning |
|---|---:|---:|
| world.tick | 400 / 400 | 400 / 400 |
| EventBus 事件 | 2967 | 3004 |
| 最大队列积压 | 11 | 11 |
| 空队列退出 | 0 | 0 |
| 无推进循环 | 0 | 0 |
| 兜底触发 | 0 | 0 |
| 最终逻辑时间 | 42.03s | 41.73s |
| 峰值内存 | 3.093639 MiB | 3.070985 MiB |
| HALT | 无 | 无 |

两组外部顺序执行总耗时：**1.6230801s**。

## 9. 测试

```text
多脑区专项测试：41/41 PASS
全量回归：152/152 PASS
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

新增单测：

```text
test_s8_learning_rate_and_wta_update
test_s8_weights_persist_clamp_and_drive_choice
test_s8_baseline_does_not_learn
test_s8_world_uses_spine_suggested_action
```

## 10. 判定

```text
STDP/WTA 实现：PASS
权重持久化与只增不减：PASS
Baseline 不学习：PASS
Learning 产生行为漂移：观察到
危险样本充分性：FAIL（19 / 16，门槛 30）
统计显著性：NOT EVALUATED
总判定：HALT(INSUFFICIENT_DANGER_SAMPLES)
```

不能把本次方向集中度当作已证明的学习效应。正确下一步只能是重新预注册
“如何获得足够危险样本”，不能事后调参或换 seed 追 p 值。
