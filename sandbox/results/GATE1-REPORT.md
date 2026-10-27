# Gate 1 报告（L1 三锚点 + RANDOM 动作源）

状态：**已跑满 500 tick；M1–M7 全过（M6 按修正后计数 9/9 判 PASS）**。
数据：`sandbox/results/gate1_run.json`（741,855 B，500 条记录）。

## 参数

```text
gate1_baseline = 67b1492df1075bf654773483ad340ca9cfed656755a5673bf734264f2567a657
baseline: 522 nodes / 0 edges / clock=0.0
TICKS=500  K=16  W=5  TAU_L4=0.5  hop_decay=0.9  lambda=0  g=0
action: t=0 STAY(INIT); t>=1 random.Random(20261026) 第 t 次抽取
windows: SELF 普通 tick; EXTERNAL [50,100,150,200,250,300,350,400,450]（9 次）
```

## M1–M7

| 指标 | 结果 | 数据 |
| --- | --- | --- |
| M1 画布覆盖 > 1 格 | PASS | 500 tick 内访问多格 |
| M2 前 10 tick edge_count 严格增加 | PASS | 28,58,113,158,203,248,260,308,349,390；0 次失败 |
| M3 每次 learn 后 hash 变化 | PASS | 500/500 次变化 |
| M4 非固定 | PASS | overlap<1 的 tick = **488**；最长连续 =1 段落 = **2** |
| M5 动作 3-gram 多样性 | PASS | 123 种 |
| M6 SELF/EXTERNAL 可分 | **PASS（修正后）** | 9/9 EXTERNAL tick 的 (a)(b)(c) 全过；45 个对称差全 >0；min=21 |
| M7 单写点 | PASS | 500/500 tick 单写 |

## M6 的实质结果与算术错误

预注册写的是：

```text
EXTERNAL t=50,100,...,450（“共 10 次”）
10 次 × 5 A_id = 50 个对称差
```

实际：

```text
EXTERNAL ticks = 50,100,150,200,250,300,350,400,450
→ 9 次，不是 10 次

9 × 5 = 45 个对称差
min = 21, max = 240, zero count = 0
```

**逐次 (a)(b)(c)：9/9 全过。**

所以 `M6_pass=false` 的根因是代码要求 `len(m6) == 10`，而 50..450 只有 9 个 tick。
**这不是 L1 行为失败，是预注册的算术错误（10 应为 9，50 应为 45）。**

**裁定：选 A（已执行）。** 9 次 EXTERNAL / 45 个对称差是正确结果；
10 次 / 50 个是预注册算术错误。当前 500 tick 数据有效，不重跑。

**M6 判定说明**：

```text
原始 JSON 的 M6_pass=false 是代码要求 len(m6)==10，
而预注册写“共 10 次”是算术错误（50..450 实为 9 次）。
实质结果：9/9 次 (a)(b)(c) 全过，45 个对称差全 > 0，
min=21, max=240, zero count=0。
按修正后的预注册（9 次 / 45 个），M6 判为 PASS。
原始 M6_pass=false 保留为证据链，不修改 JSON。
```

**min=21 是关键证据**：如果 M6 (c) 只是构造保证的弱判据，对称差应接近
1–2 个节点；实测最小 21，说明 P_EXT_1 的邻居集与任一 A_id 的邻居集
至少差 21 个节点 —— EXTERNAL 确实建立了独立于 SELF 的边结构。

## M2 观察

前 10 tick 的 edge_count 严格增加，没有出现“窗口重复导致不增”的风险：

```text
28 → 58 → 113 → 158 → 203 → 248 → 260 → 308 → 349 → 390
```

## Gate 1 观察结论

> 1. L1 三锚点闭环（RANDOM 动作 → 世界状态机 → 视觉事件/本体感觉
>    → L0 learn → 下一 tick 种子含外部状态）产生了**非固定点系统级动力学**。
> 2. 与 Gate 0.0/0.1 的纯 L0 自指（tick 1 复读）形成对照：
>    **外部世界状态进入种子是打破固定点的充分条件。**
> 3. M4 实测：overlap<1 的 tick = 488/500，最长连续 =1 段落 = 2。
>    不是准固定点，是持续变化的动力学。
> 4. M6 实测：EXTERNAL 边结构独立于 SELF，45 个对称差 min=21，
>    不是构造保证的弱信号。
> 5. M2 前 10 tick edge_count 严格增加，
>    RANDOM 动作在前 10 tick 内未产生窗口重复。
> 6. 预注册算术错误（10 次应为 9 次）已修正；
>    原始 `M6_pass=false` 保留为证据链。

## 预注册教训

```text
“t=50,100,...,450（共 10 次）”这种省略写法易出错。
以后预注册 tick 列表必须用显式列表：
  [50,100,150,200,250,300,350,400,450]（9 个）
不用“50i, i=1..10”或“...,450（共 N 次）”。
```

## 附件

```text
· 500 tick 完整记录（action / pos / visual / proprio / window / topK /
  edge_count / l0_state_hash / overlap / support / max_act）
· M6 的 9 次 (a)(b)(c) 与 45 个对称差
· M2 的 edge_count 前 10 序列与失败列表（空）
```

## 待附（Linux CI）

```text
· canonical_state 跨平台复跑（C.7 ⑨）
· check_inhibition_writes.sh 复跑（C.7 ⑩ / C.8.5）
```
