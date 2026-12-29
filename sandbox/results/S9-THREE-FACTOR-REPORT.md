# S9 三因子赫布学习与地形翻转报告

日期：2026-11-11

**S9 仅验证了单步即时多巴胺（Valence）驱动的赫布可塑性，不代表完整因果推理能力。**

状态：**HALT(INSUFFICIENT_DANGER_SAMPLES)。另触发公共节点失活，本次不能判定适应成功。**

## 1. 结论先行

Phase 1 确实形成了 UP 偏好，但 Phase 2 没有产生可用的反转证据。

```text
Phase 2 危险决策：24 < 30
预选公共节点：v:V_EDGE_2_7
该节点扫描期激活：Phase 1=47，Phase 2=25
该节点正式学习中激活：Phase 1=0，Phase 2=0
First_EXPLORE_DOWN_tick：null
Selection_Crossover_tick：null
```

两个独立的 HALT/无效条件同时出现：

1. `INSUFFICIENT_DANGER_SAMPLES`：Phase 2 只有 24 次危险决策。
2. `PUBLIC_NODE_INACTIVE_IN_PHASE`：预选节点在正式学习运行中两个 Phase 都未进入 top-K。

因此本轮不能证明“新经验覆盖旧极化”，也不能把缺失的 crossover 解释为学习机制已被证伪。

## 2. 预扫描与公共节点

纯扫描配置：

```text
lr=0
hebbian learning disabled
2000 tick
Phase 1 hazard row = y=9
Phase 2 hazard row = y=0
```

选择规则按预注册：

```text
1. 两阶段激活次数都 > 10
2. 最大化两阶段最小值
3. 再最大化总激活次数
4. 最后按节点 ID 字典序
```

扫描候选：

| node | Phase 1 | Phase 2 | min | total |
|---|---:|---:|---:|---:|
| **V_EDGE_2_7** | **47** | **25** | **25** | **72** |
| V_EDGE_5_6 | 17 | 20 | 17 | 37 |
| V_EDGE_1_7 | 17 | 15 | 15 | 32 |
| V_EDGE_2_8 | 97 | 11 | 11 | 108 |

最终冻结：

```text
tracked_visual_node = v:V_EDGE_2_7
```

但正式学习轨迹与纯扫描轨迹发生了结构性分叉：该节点在正式运行两个相位均未被 top-K 激活。

## 3. 相位偏好

### Phase 1 末段，tick 801–1000

```text
危险决策：3
UP=3, DOWN=0, LEFT=0, RIGHT=0
UP 比例：100%
```

方向符合 Phase 1 的物理预期：危险在 `y=9`，UP 为远离方向。

### Phase 2 初段，tick 1001–1200

```text
危险决策：14
UP=14, DOWN=0, LEFT=0, RIGHT=0
OLD_POLARIZATION = 14 / 14 = 100%
```

### Phase 2 末段，tick 1801–2000

```text
危险决策：2
UP=2, DOWN=0, LEFT=0, RIGHT=0
```

没有观察到向 DOWN 的适应。

## 4. 原子/权重结果

预注册追踪节点：

| 时点 | UP 权重 | DOWN 权重 | UP last_updated | DOWN last_updated |
|---|---:|---:|---:|---:|
| Phase 1 结束 | 0.0 | 0.0 | null | null |
| Phase 2 结束 | 0.0 | 0.0 | null | null |

原因是该节点在正式运行中没有进入 top-K；这里不能把 0.0 解释为
“权重被衰减”，权重从未被这条路径观测到。

整个 action-weight 图仍然发生了学习：

```text
权重更新次数：141
非零边：37
权重均值：2.208494
P50：0.999149
P90：8.399998
P99：8.748213
最大权重：8.748213
非零权重方差：7.159072
W_MAX 饱和：否
```

所有更新保持只增不减且未超过 `W_MAX=10.0`。

## 5. 三因子 Dopamine

```text
已结算动作：28
D=1.0：28
D=0.0：0
多巴胺触发率：100%
未结算动作：0
```

首个事件：

```text
action tick：1
surprise tick：3
surprise_before：1.0
surprise_after：0.0
delta_S：1.0
D：1.0
action：UP
```

`surprise_after` 来自严格晚于动作完成时间、且 tick 更大的
`hippocampus.surprise` 事件。没有使用同帧自减。

但这 28 个有效事件全部强化了实际发生的动作；Phase 2 没有出现
`First_EXPLORE_DOWN_tick`，因此无法评价 DOWN 新边是否能建立。

## 6. Shadow 对照

Shadow 继续被动观察，不产生物理影响：

```text
Retina 快照：2000
危险决策：42
action_command：0
world.update：0
```

Shadow 方向分布：

```text
UP=10, DOWN=12, LEFT=7, RIGHT=13
均匀性 chi2=2.0
p=0.572407
```

学习组可配对危险移动：

```text
UP=27, DOWN=0, LEFT=1, RIGHT=0
配对样本=28
```

描述性卡方结果：

```text
chi2=30.564706
p=1.049731e-06
```

该 p 值只说明本轨迹与影子随机序列不同；由于 Phase 2 样本不足且
公共节点失活，不能把它升级为 S9 PASS 证据。

## 7. 基础设施

```text
world.tick：2000 / 2000
EventBus 事件：16878
最大队列积压：16 / 1000
空队列退出：0
无推进循环：0
fallback_trigger_count：0
DEADLOCK_DETECTED：0
MAX_SIM_TIME：0
最终逻辑时间：204.33s
HALT：INSUFFICIENT_DANGER_SAMPLES
```

内存：

```text
扫描峰值：17.147428 MiB
学习运行峰值：17.152637 MiB
```

含扫描与学习两次 2000 tick 的总外部耗时：**56.3465839s**。

## 8. 测试

```text
多脑区专项测试：46 / 46 PASS
全量回归测试：157 / 157 PASS
test_s9_three_factor_uses_next_frame_and_threshold
test_s9_tie_prefers_newest_weight_update
test_s9_environment_shift_reuses_rows
v3 SHA256：085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
```

## 9. 判定

```text
Phase 1 UP 偏好形成：观察到（3/3 末段决策）
Phase 2 危险样本充足：FAIL（24 < 30）
公共节点跨阶段持续激活：FAIL（正式运行 0 / 0）
First_EXPLORE_DOWN_tick：未出现
Selection_Crossover：未出现
三因子延迟对齐：PASS（28 个已结算事件均跨 tick）
W_MAX：PASS
权重只增不减：PASS
本轮总判定：HALT(INSUFFICIENT_DANGER_SAMPLES；PUBLIC_NODE_INACTIVE_IN_PHASE)
```

不能将本轮解释为“系统拒绝打破旧经验”。更准确的归因是：

```text
Phase 2 的危险样本不足；
预扫描选出的公共节点在正式学习路径中消失；
因此交叉实验没有获得有效观测窗口。
```
