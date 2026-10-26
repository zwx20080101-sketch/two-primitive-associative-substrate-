# REPORT-E80-PRE-v2：A1 方向位的四层报告

状态：**v2 实验结果报告**（按 DESIGN-E80-PRE-v2.md 预注册运行）。日期：2026-10-26。
运行：`main.py exp80_pre_v2` → **23/23 PASS**。
数据：`outputs/exp80_pre_v2.json`。
审核状态：**commit HOLD / Claims Registry HOLD**（等 OBSERVED 裁定）。

---

## 0. 运行中暴露的问题与修法（两处，先记录）

```text
问题 1（实现缺陷，已修）：Soft 读取端缺少种子闭包检查
  首轮 C05/C07（Role=无 的 Soft 格）查询未学的 M_AGENT 时【没有报 KeyError】，
  而是静默返回 {M_AGENT: 1.0} —— B05/B21 家族的"不报错"。
  修法：soft_activate 增加 seed ∈ obj.nodes 检查（与 L0/L1 的 activate 一致）。
  修后：C05/C07 记录 "marker not in vocabulary (Role=无) — B05 negative control"。
  影响：T3 的布尔结果不变（False）；改变的是阴性对照的证据质量。

问题 2（参考值偏差，不改判据）：C04 的 Max 参考值
  DESIGN §3.3 预写 "Max dog=cat≈0.452239"（只算了直连一跳）。
  实测 dog=cat=0.81 —— 两跳路径 M_AGENT→M_PATIENT→dog 的 0.81 压过直连的 0.4522。
  判据是 dog == cat（不看绝对值），因此不构成判据变更；
  §3.3 已声明参考值"非判据，跑后核对"，这里如实报告偏差。
```

**问题 1 的正式措辞（审核要求，写死）**：

> 首轮 C05/C07 暴露 Soft 读取端对未学种子的静默返回（B05/B21 家族），已修。
> 修后 C05/C07 的 T3=False 是 **B05 阴性对照下的 False**，不是"读数相等下的 False"。
> 两者证据等级不同，不得混用。

**问题 2 的正式措辞（审核要求，写死）**：

> §3.3 预写 Max `dog=cat≈0.452239` 是直连一跳的估计值。实测 **0.81/0.81** 是两跳
> `M_AGENT→M_PATIENT→dog` 压过直连的结果。判据只看 `dog == cat`，两者均成立。
> 预写值不是实现错误，是**低估了 Max 扩散的多跳效应**。
> E80-PRE-v2 的正式参考值以实测 **0.81/0.81** 为准。

---

## 1. Capability（能做什么）

### 1.1 8 格矩阵（A1 方向位）

| 格子 | T1 顺序 | T2 多路 | T3 单标记 | T4 直接绑定 |
| --- | --- | --- | --- | --- |
| Max · 无角色 · 无向 | F | F | F（KeyError） | T |
| Max · 有角色 · 无向 | F | F | F（0.9/0.9） | T |
| Max · 无角色 · 有向(A1) | T | F | F（KeyError） | T |
| Max · 有角色 · 有向(A1) | T | F | F（0.81/0.81） | T |
| Soft · 无角色 · 无向 | F | T | F（KeyError） | T |
| Soft · 有角色 · 无向 | F | T | F（1.0/1.0） | T |
| Soft · 无角色 · 有向(A1) | T | T | F（KeyError） | T |
| Soft · 有角色 · 有向(A1) | T | T | F（1.0/1.0） | T |

关键数字：

```text
T1  无向：{a,b} 与 {b,a} 状态相同 → False
    A1  ：{(a,b):100} vs {(b,a):100} → True
T2  Max ：单路 0.9 / 双路 0.9
    Soft：单路 0.9 / 双路 1.0（未封顶原始和 1.71）
T3  Role=有：dog 与 cat 严格相等（Max 0.9/0.9 或 0.81/0.81；Soft 1.0/1.0）
    Role=无：M_AGENT 未学 → KeyError（B05 阴性对照）
T4  无向与 A1 都是 a→b=100 → 8 格全 True
```

**T4 注明**：A1 下 T4 全 True，**失去区分能力**；它不是方向判据，不占 E80 结论。
**方向判据只剩 T1。**

### 1.2 T3 的边界（写死）

```text
T3=False 是【条件性】结论：
  在预注册的字典序升序遍历下（M_PATIENT 先出队，把 0.81 同时给 cat/dog），
  单标记不足以消歧。
  该结论依赖 Soft 的队列遍历顺序（B03 型顺序依赖）。
  换序可能导致 dog ≠ cat，但那是【遍历顺序】造成的，不是单标记语义造成的。
  ⇒ 不得写成"单标记在任何遍历顺序下都不足以消歧"。
```

### 1.3 P1a（4 项已知性质复现 + 2 项方向结果）

```text
链：波次顺序 == 真实顺序                        【已知性质复现】
叉：波次 {a0,b1,c1,d2} → 相容线性顺序 2 个       【已知性质复现】
只看 wave：正向/反向完全相同（方向盲）            【已知性质复现】
只看振幅：无向正/反相同
          L1 正向 x1/x2 = 0.9 / 0.81
          L1 反向 x1/x2 = 0.9 / 0.008019802
末态重建波次：错配 0                            【已知性质复现】

存储边界：P1a 的"有向"= L1；不切换到 A1。
```

### 1.4 P4（5 项已知性质复现）

```text
L0：E1/E2 的 a–b 计数都是 100（关系不标在边上）   【已知性质复现】
L1：a→R=100、R→b=100、a→b=0（中介节点）          【已知性质复现】
正反三元组：L0 同状态；L1 不同计数                 【已知性质复现】
L2：count(a,R,b)=100、count(b,R,a)=0               【已知性质复现】
填词：L0 a–b=100；L2 a,R,b=0（a,x,R=100）          【已知性质复现】
```

---

### 1.5 C02 的数值路径（审核要求，逐步核算）

**结论**：C02（Max·有角色·无向）= 0.9/0.9 与 C04（Max·有角色·A1）= 0.81/0.81
的差异**来自计数结构，不是实现差异**。

无向 L0 的六条边（E1/E2 各 ×100 后）：

```text
M_AGENT--M_PATIENT: 200    M_AGENT--cat: 200    M_AGENT--dog: 200
M_PATIENT--cat: 200        M_PATIENT--dog: 200  cat--dog: 200
⇒ 所有邻居的 count 相同（200）⇒ 所有 strength = 200/200 = 1.0
```

无向路径核算（seed = M_AGENT）：

```text
直连   M_AGENT→dog : 1.0 × 1.0 × 0.9 = 0.9
两跳   M_AGENT→M_PATIENT (0.9) → dog : 0.9 × 1.0 × 0.9 = 0.81
Max = max(0.9, 0.81) = 0.9      ← C02 的 0.9 来源（一跳压过两跳）
```

A1 的 ordered_count（E1/E2 各 ×100 后）：

```text
M_AGENT→dog        = 100   （只有 E2 的 M_AGENT→dog）
M_AGENT→cat        = 100   （只有 E1 的 M_AGENT→cat）
M_AGENT→M_PATIENT  = 200   （E1、E2 都有）
M_PATIENT 的出边   = 0     （M_PATIENT 在两个事件里都在最后）
floor = 1.0（方案 A：所有 raw 都加）
```

A1 路径核算（seed = M_AGENT）：

```text
strength(M_AGENT→dog)       = (100+1)/(200+1) = 101/201 ≈ 0.502487562
strength(M_AGENT→M_PATIENT) = (200+1)/(200+1) = 1.0
strength(M_PATIENT→dog)     = (0+1)/(0+1)     = 1.0   （floor 反向弱可达）

直连   M_AGENT→dog : 1.0 × 101/201 × 0.9 ≈ 0.452238806
两跳   M_AGENT→M_PATIENT (0.9) → dog : 0.9 × 1.0 × 0.9 = 0.81
Max = max(0.452238806, 0.81) = 0.81   ← C04 的 0.81 来源（两跳压过一跳）
```

**为什么无向是 0.9、A1 是 0.81**：无向把 E1/E2 的所有对都累计到同一条边上（每条 200），
所以从 M_AGENT 出发的每条边强度都是 1.0，直连 0.9 最大；A1 区分方向后
`M_AGENT→dog` 只在 E2 出现（100），而 `M_AGENT→M_PATIENT` 在两个事件都出现（200），
直连强度被归一化压低到 101/201，于是两跳 0.81 反超。

**判据不受影响**：C02 与 C04 的 dog 与 cat 都严格相等（0.9/0.9 与 0.81/0.81），
T3 均为 False。

---

## 2. Representation（存了什么）

| 结构 | 存储形态 | 等价类 |
| --- | --- | --- |
| L0 | 无序对计数 | 同一事件内任意排列 → 同一状态 |
| A1 | 事件内所有 i<j 有序对 + floor=1.0 | 顺序决定方向；反向只弱可达，不是反向边 |
| L1 | 相邻有向对计数 | 事件顺序有意义；非相邻对不记录 |
| L2 | 相邻有序三元组 | 要求 a,b,c 相邻 |
| 角色标记 | 普通节点 | 无角色语义；单标记查询不消歧 |

---

## 3. Attribution（功劳归谁）

```text
顺序（T1）      → Direction 轴：无向 → A1 的方向位（不换层）
多路证据（T2）   → Aggregation 轴：Max → Soft（读侧规则）
角色（T3）       → 仅单标记测试：8 格全 False；双槽位未测，E80 核心假设未决
三元组（P4）     → 显式中介节点 + 方向（L1 路径）或 L2 有序三元组；不是边标签
T4              → A1 的事件内全对语义；不参与方向归因
```

---

## 4. Minimality（最小充分条件）

| 能力 | 最小充分条件 | 代价 |
| --- | --- | --- |
| 顺序 | L0 同一事件窗口 + 1 个方向位（A1） | 1 个方向位；不换层 |
| 多路证据 | Soft 读取规则（单次发射 + 冻结 + 累加 + cap） | **0 个额外存储** |
| 角色 | **未验证**（双槽位未测） | — |
| 三元组 | 1 个中介节点 + 方向，或 L2 三元组键 | 比一对多 1 个节点位置 |

---

## 5. 边界与注记（写死）

```text
5.1 `_adj` 依赖
Soft 的无向读取端只读依赖 L0 私有属性 `_adj`（E28 同源既有耦合）；
若 L0 内部邻接表示变更，Soft 需同步。本实验不做任何写操作。

5.2 Soft cap
cap=1.0 是 E28 人为上限；未封顶原始和 1.71（E28 T5 记录；封顶损失 0.71）。
T2 支持"Soft 能累积多路证据"，不支持"1.0 是自然饱和"。

5.3 Role 范围
T3 只测单标记；subject/object 双槽位没有实现、没有预注册。
⇒ 不支持"角色不可表示"或"Role 轴无能力"；E80 核心假设仍【未决】。

5.4 floor=1.0
语义是"反向弱可达"，不是"反向边存在"；它压低方向区分度（正向 1 次 raw=2 vs 反向 raw=1），
但不改变 T1–T4 的布尔判据。方案 A：floor 加在所有 raw 上（count=100 → 101）。
```

---

## 6. 只读证据（v2-C23）

```text
跑前 = 跑后：
  synapse_net.py                       cf99a07a0e60fd4d
  synapse_net_v2.py                    ee6df589eb2f6983
  synapse_net_v3.py                    085be73a06f0694c
  order_layer.py                       419d54745a9eb795
  context_layer.py                     bd029d7bbdc345be
  chunk_layer.py                       46f5857be0fc7c7e
  compose_layer.py                     81e350497e9e9960
  experiments/exp34_working_memory.py  e821f0df7ca165c3
```

回归：`main.py all` 全部 PASS；`verify_claims` 101/101；`scan_norms` 0 FAIL / 0 WARN。

---

## 7. 23 条 checks（逐条）

```text
v2-C01  M1 Max×absent×undirected      PASS  (F,F,F,T)
v2-C02  M1 Max×present×undirected     PASS  (F,F,F,T)
v2-C03  M1 Max×absent×directed(A1)    PASS  (T,F,F,T)
v2-C04  M1 Max×present×directed(A1)   PASS  (T,F,F,T)
v2-C05  M1 Soft×absent×undirected     PASS  (F,T,F,T)
v2-C06  M1 Soft×present×undirected    PASS  (F,T,F,T)
v2-C07  M1 Soft×absent×directed(A1)   PASS  (T,T,F,T)
v2-C08  M1 Soft×present×directed(A1)  PASS  (T,T,F,T)
v2-C09  M2 Role 四位逐项相等           PASS
v2-C10  M3 只翻转 T1；T4 两端 True     PASS
v2-C11  M4 翻转 T2                    PASS
v2-C12  P1a-1 链顺序                  PASS  【已知性质复现】
v2-C13  P1a-2 叉的顺序数 = 2           PASS  【已知性质复现】
v2-C14  P1a-3 wave 方向盲              PASS  【已知性质复现】
v2-C15  P1a-4a 无向振幅相同            PASS
v2-C16  P1a-4b L1 振幅不同             PASS
v2-C17  P1a-5 末态重建 wave 错配 0     PASS  【已知性质复现】
v2-C18  P4-1 L0 不标关系               PASS  【已知性质复现】
v2-C19  P4-2 L1 中介结构               PASS  【已知性质复现】
v2-C20  P4-3 正反三元组                PASS  【已知性质复现】
v2-C21  P4-4 L2 有序三元组             PASS  【已知性质复现】
v2-C22  P4-5 填词                      PASS  【已知性质复现】
v2-C23  R0 八文件哈希                  PASS
```

**9 条已知性质复现**：C12 / C13 / C14 / C17 / C18 / C19 / C20 / C21 / C22。

---

## 8. 结论的强度

```text
可支持：
· 在 A1（同一事件窗口 + 方向位）下，T1 翻转、T2 由 Soft 翻转、T4 全 True；
· Soft 能累积多路证据（原始和 1.71；cap 后 1.0）；
· 单标记在 8 格中不消歧（且该结论依赖预注册升序遍历）；
· P4 的结构性事实（L0 不标关系；L1 靠中介；L2 原生三元组）。

不可支持：
· "Role 轴无能力"或"角色不可表示"（双槽位未测）；
· 任何超出所考察受控语料的推广；
· 把 T4 当方向证据。
```
