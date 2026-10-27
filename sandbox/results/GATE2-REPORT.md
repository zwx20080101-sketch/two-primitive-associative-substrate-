# Gate 2 报告（L2 SpineFSM / TaskState=IDLE）

状态：**完成；G2-M1–M4 全过**。日期：2026-10-27。
数据：`sandbox/results/gate2_run.json`（1,063,699 B，1001 条记录）。

## 参数与基线

```text
gate2_baseline = 67b1492df1075bf654773483ad340ca9cfed656755a5673bf734264f2567a657
baseline: 522 nodes / 0 edges / clock=0.0
TICKS=1001（t=0..1000）
S1: t=1..200；S2: t=201..600；S3: t=601..1000
PRNG: random.Random(20261026)，每 tick 2 次抽取
动作映射: ACTIONS[int(r2*5)]，ACTIONS=[UP,DOWN,LEFT,RIGHT,STAY]
窗口: 全程 SELF，无 EXTERNAL
```

## G2-M1–M4

| 指标 | 结果 | 实测 |
| --- | --- | --- |
| G2-M1 A–V 边 ≥ 740 | **PASS** | **830**；敏感带 616–862，标签“在敏感带内” |
| G2-M2 移动动作各 ≥3 视觉邻居 | **PASS** | UP=269, DOWN=272, LEFT=268, RIGHT=265 |
| G2-M2 A_STAY | 不适用（单独记录） | **92** 个不同视觉邻居 |
| G2-M3 每次 learn 后 hash 变化 | **PASS** | 1001/1001 |
| G2-M4 每 tick 唯一写者/唯一 learn | **PASS** | 1001/1001（Heartbeat） |

**G2 总判定：PASS。**

## A–V 边增长

```text
t=0     A–V = 2
t=200   A–V = 361
t=600   A–V = 736     ← S2 结束时仍低于 740
t=1000  A–V = 830     ← S3 追加 94 条后通过
```

对照 Gate 1 的 1000 tick 线性外推：1231；实际 830 = **67.4%**，
落在预注册 50–70% 敏感带内。S3 周期链是越过 740 的关键阶段。

**擦边通过（必须记录）**：S1+S2 结束（t=600）时 A–V 边 = **736**，
低于阈值 740；S3（t=601..1000）追加 **94** 条，t=1000 达到 830 才通过。
**若 Gate 2 只跑 600 tick（S1+S2），M1 会失败。**
S3 的周期链虽然动作重复性高，但仍产生了新的 A–V 共现边（94 条），
说明周期动作与不同视觉事件的组合仍在扩展共现结构。

## SpineFSM / PRNG

```text
draws = 2000
INIT: ticks=0（Gate2Runner 在 t=0 直接处理，未调用 FSM；PRNG 消耗 0）
S1:   ticks=200  waste=200  effective=200
S2:   ticks=400  waste=288  effective=112   → 延续 72.0%
S3:   ticks=400  waste=356  effective=44    → 周期 89.0%

S1 动作分布：UP=40 DOWN=34 LEFT=42 RIGHT=41 STAY=43（max−min=9）
```

偏差说明：

```text
S2 72% vs 70%：8 次，sd≈9.17 → 0.87σ
S3 89% vs 90%：4 次，sd≈6.0  → 0.67σ
均为正常波动。
```

**INIT ticks=0 说明**：Gate2Runner 在 t=0 直接生成确定性 STAY，
不调用 SpineFSM；FSM 的 INIT 计数只在单独单测中为 1。
PRNG 在 t=0 消耗 0 次，总消耗 2000 次，与预注册一致。

写死表述：**t=0 的 INIT 不经过 SpineFSM，PRNG 消费 0 次；
SpineFSM 从 t=1 起接管，S1 的 200 tick 是 t=1..200。
“INIT ticks=0”指 FSM 在 t=0 未被调用，不是“t=0 没有动作”；
t=0 的动作是 STAY（INIT），由 Gate2Runner 直接生成。**

## 运行中暴露并修复的问题

```text
首次 1001 tick 运行在汇总阶段 KeyError：
  per_action 的键是原始动作名（"STAY"），代码取了 "A_STAY"。
修复：per_action["STAY"]。
防回归：把 test_l0_tick_monotone 改为调用 run(5) 并检查
  summary["G2-M2_A_STAY_edges"]，覆盖汇总路径。
修复后全量 47/47 单测通过，再跑本次 1001 tick。
```

## 观察结论

```text
1. SpineFSM 的 S1/S2/S3 三阶段动作策略按预注册执行；
   S2/S3 分支比例与 70%/90% 的偏差均在 1σ 内。
2. 1001 tick 后 A–V 边 830，超过 740 阈值，落在 50–70% 敏感带；
   S3 周期链贡献了从 736 到 830 的关键增量。
3. A_STAY 的独立视觉邻居 92，单列记录，不参与 M2。
4. 每 tick 唯一 Heartbeat 写者、唯一 learn，hash 每 tick 变化。
```

## 待附（Linux CI）

```text
· canonical_state 跨平台复跑（C.7 ⑨）
· check_inhibition_writes.sh 复跑（C.7 ⑩ / C.8.5）
```
