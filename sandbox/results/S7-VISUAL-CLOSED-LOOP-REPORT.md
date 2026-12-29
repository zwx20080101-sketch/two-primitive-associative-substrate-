# S7 纯视觉驱动闭环修复报告

日期：2026-11-03

状态：**视觉断路已修复；3 个种子均满足触发与存活红线。未启动 S8。**

## 1. 修复内容

### 1.1 Danger 触发改为视觉差异

Hippocampus 现在计算：

```text
best_similarity
visual_distance = 1 - best_similarity
```

没有历史候选时：

```text
best_similarity = None
visual_distance = 1.0
```

判定：

```text
visual_distance > retrieval_threshold
且
current_tick - last_visual_danger_tick >= 5
```

满足时：

```text
trigger_reason = VISUAL_DIFFERENCE
last_visual_danger_tick = current_tick
```

5 tick 不应期已生效。三个种子中相邻危险触发的最小间隔均为 **7 tick**，
不是每 tick 抖动。

### 1.2 空视觉集合的安全边界

当 `actual` 为空时，不访问 `actual[0]`，而是使用：

```text
danger_node = v:V_EDGE_VIRTUAL_DANGER
coordinate = current Agent position
```

坐标始终为合法的 `[x, y]`，不会被 `None` 传到 Spine。

新增单测：

```text
test_s7_visual_difference_uses_virtual_node_without_retrieval
```

结果为 PASS。

### 1.3 碰撞兜底

`COLLISION_FLAG_FALLBACK` 不再参与 danger 判定。碰撞仍由 World 记录为
`WORLD_BOUNDARY_COLLISION`，但不会直接触发海马危险信号。

## 2. 三 seed 汇总

命令入口：

```powershell
python -m sandbox.s7_closed_loop_run --seed <seed> --output <file>
```

种子：

```text
20261103, 42, 999
```

| seed | 组 | 实际移动 | 随机移动 | 视觉退避移动 | 视觉 danger | 碰撞兜底 |
|---:|---|---:|---:|---:|---:|---:|
| 20261103 | A | 59 | 35 | 24 | 30 | 0 |
| 20261103 | B1 | 59 | 35 | 24 | 30 | 0 |
| 42 | A | 56 | 37 | 19 | 24 | 0 |
| 42 | B1 | 56 | 37 | 19 | 24 | 0 |
| 999 | A | 62 | 40 | 22 | 30 | 0 |
| 999 | B1 | 62 | 40 | 22 | 30 | 0 |

三个种子的视觉触发次数均满足：

```text
0 < VISUAL_DIFFERENCE < 100
```

碰撞兜底次数全部：

```text
COLLISION_FLAG_FALLBACK = 0
```

## 3. 动作源分布

随机/视觉动作百分比分母为实际动作数；STUCK 百分比分母为原始 danger 数。

| seed | 随机游走 | 视觉退避 | STUCK_AT_BOUNDARY | STUCK_AT_CENTER |
|---:|---:|---:|---:|---:|
| 20261103 | 59.3220% | 40.6780% | 6.6667% | 13.3333% |
| 42 | 66.0714% | 33.9286% | 12.5000% | 8.3333% |
| 999 | 64.5161% | 35.4839% | 10.0000% | 16.6667% |

视觉退避有效率：

| seed | 视觉移动 / 合并决策 | 有效率 |
|---:|---:|---:|
| 20261103 | 24 / 30 | 80.0000% |
| 42 | 19 / 24 | 79.1667% |
| 999 | 22 / 30 | 73.3333% |

合计：

```text
实际动作：177
随机移动：112（63.2768%）
视觉退避移动：65（36.7232%）
合并后的视觉 danger：84
原始视觉 danger：84
视觉退避有效率：65 / 84 = 77.3810%
```

## 4. 轨迹覆盖

覆盖率分母严格为实际动作数，STUCK 不计入：

| seed | 总移动 | 覆盖格数 | 总覆盖率 | 随机覆盖 | 随机覆盖率 | 退避覆盖 | 退避覆盖率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261103 | 59 | 44 | 74.5763% | 27 | 77.1429% | 22 | 91.6667% |
| 42 | 56 | 35 | 62.5000% | 24 | 64.8649% | 16 | 84.2105% |
| 999 | 62 | 37 | 59.6774% | 27 | 67.5000% | 19 | 86.3636% |

合计：

```text
覆盖格数：44 + 35 + 37 = 116
实际动作：59 + 56 + 62 = 177
汇总覆盖率：116 / 177 = 65.5367%
```

旧碰撞兜底版本单 seed 为 20 / 37。修复后，视觉退避真正产生了有效位移，
三个 seed 的覆盖格数均高于旧单 seed。

“远离历史位置”规则会天然抑制回访，覆盖率仍应视为规则约束下的结果，
不能直接当作通用探索能力。

## 5. 一条真实的视觉退避时序链

seed `20261103`，tick 32：

```text
前一个 Retina 集合：
  [v:V_EDGE_5_4]

当前 Retina 集合：
  [v:V_EDGE_5_3, v:V_EDGE_5_5]

Retina 输出时间：
  3.4500309999999996

Hippocampus：
  best_similarity = 0.0
  visual_distance = 1.0
  retrieval_threshold = 0.5
  trigger_reason = VISUAL_DIFFERENCE
  danger coordinate = [5, 5]
  danger_signal timestamp = 3.6200000000000023

Spine：
  action_command timestamp = 3.6700339999999994
  coordinate = [5, 5]
  trigger_reason = VISUAL_DIFFERENCE

World：
  Agent before = [5, 5]
  dx = 5 - 5 = 0
  dy = 5 - 4 = 1
  action = DOWN
  world.update timestamp = 3.8000359999999995
  Agent after = [5, 6]

下一次 Retina 输入/输出：
  3.8000369999999997
  3.8500369999999995
```

时间关系：

```text
Retina 当前输出
< danger_signal
< action_command
< world.update
< 下一次 world.tick / Retina 输入
< 下一次 Retina 输出
```

这证明链路为：

```text
Retina
→ Hippocampus VISUAL_DIFFERENCE
→ Spine action_command
→ World movement
→ next Retina observation
```

## 6. A/B1 结果

| seed | A ROUTINE | A SURPRISED | B1 ROUTINE | B1 SURPRISED |
|---:|---:|---:|---:|---:|
| 20261103 | 376 | 24 | 354 | 46 |
| 42 | 374 | 26 | 360 | 40 |
| 999 | 374 | 26 | 354 | 46 |

三个 seed 中，A/B1 的动作序列、危险坐标和移动结果完全一致。
危险触发不再依赖 Workspace 的算法选择，而依赖 Hippocampus 的视觉差异。

## 7. 自身边缘占比

Agent 位置及 8 邻域 Laplacian 能量 / 全图 Laplacian 能量：

| seed | 均值 | P50 | P90 | P99 | max |
|---:|---:|---:|---:|---:|---:|
| 20261103 | 0.319468 | 0.25 | 0.615385 | 1.0 | 1.0 |
| 42 | 0.272834 | 0.220588 | 0.447368 | 1.0 | 1.0 |
| 999 | 0.303825 | 0.235294 | 0.470588 | 1.0 | 1.0 |

没有持续性自激淹没。

## 8. 存活底线

三个 seed、A/B1 共 6 次闭环运行：

```text
world.tick：400 / 400
DEADLOCK_DETECTED：0
MAX_SIM_TIME：0
fallback_trigger_count：0
empty_queue_exits：0
no_progress_cycles：0
最大队列积压：11
时间倒退：0
HALT：0
```

EventBus 事件数：

```text
seed 20261103：3009
seed 42：2979
seed 999：2999
```

## 9. 路线 A 解耦与拓扑

三个 seed 均保持：

```text
ROUTE_A_DECOUPLED = PASS
Event topic 差异 = {"workspace.log": 400}
```

X/Y action sequence 与危险坐标序列仍然逐项一致。

```text
test_s7_danger_signal_does_not_modify_spine_l0_topology：PASS
Spine L0 拓扑修改：0
```

## 10. 测试与资源

```text
多脑区专项测试：37/37 PASS
全量回归：148/148 PASS
visual-only 模式 learning_rate：0
S8 新学习代码：0
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

三次多 seed 顺序执行总耗时：**17.0433s**。

## 11. 判定

```text
视觉断路修复：PASS
碰撞兜底触发：0
视觉 danger：3 seed 均 > 0 且 < 100
5 tick 不应期：PASS（最小实际间隔 7 tick）
死亡/时间上限：未触发
视觉退避产生真实位移：PASS
碰撞触发后的 World 指令链：PASS
3 seed 稳定性：PASS
```

本轮没有启动 S8，也没有实现学习率、赫布更新或 WTA。
