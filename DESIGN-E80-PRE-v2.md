# DESIGN-E80-PRE-v2：A1（L0 全对 + 方向位）的 8 格矩阵

状态：**v2 预注册（先于代码与运行）**。日期：2026-10-26。
关系：`DESIGN-E80-PRE.md` **冻结**（v1 记录，含 §8 事后注记）；
本文件**只取代 v1 的矩阵 Direction 轴**，P1a / P4 的判据原样重新预注册。

---

## §0 一句话

```text
Direction 轴的两端都必须是 L0 存储：
  无向 = 现有 L0（无序对）
  有向 = A1：L0 的【事件内全对】+ 一个方向位（不是 L1，L1 只记相邻）
其余（Aggregation / Role / P1a / P4）与 v1 的已放行部分保持一致。
```

---

## §1 A1 的操作定义（写死）

### 1.1 存储

```text
DirectedL0（仅在 experiments/exp80_pre_v2.py 内实现；不改 synapse_net.py）

learn(event, t=None):
  labels = list(dict.fromkeys(event))          # 与 L0 完全一致：去重保序
  节点簿记：first_seen / last_seen / appear_count（与 L0 同）
  for i in range(len(labels)):
    for j in range(i+1, len(labels)):
      ordered_count[(labels[i], labels[j])] += 1

⇒ 对事件 [a, f, b]：记录 a→f、a→b、f→b（事件内【所有】有序对）
⇒ 与 L1 的区别：L1 只记相邻（a→f、f→b）；A1 保留 L0 的"任意两节点都绑定"
⇒ 反向不落账：不记录 b→a；反向只在读取端由 floor 提供弱可达
```

### 1.2 读取（Max / Soft 共用）

```text
neighbors(u) = out(u) ∪ in(u)
raw(u→v)     = ordered_count.get((u,v), 0) + floor   # 方案 A：所有 raw 都加（含 count > 0）
strength(u→v)= raw(u→v) / max_{w ∈ neighbors(u)} raw(u→w)
arrival      = a(u) × strength(u→v) × hop_decay

Max  = best-path（max 吸收）
Soft = E28 语义（单次发射 + 出队冻结 + 累加 + cap=1.0）
```

### 1.3 `floor = 1.0` 的三句语义（写死）

```text
① floor = 1.0 的语义是【反向弱可达】，不是【反向边存在】。
   raw(u→v) = 0 + floor = 1.0 只表示"读取端允许弱反向传播"，
   存储里并没有 v→u 这条计数。
② floor = 1.0 会【压低方向区分度】：
   正向出现 1 次时 raw = 2，反向 raw = 1 —— 方向可区分，但差距小。
   它不改变 T1–T4 的布尔判据（逐项核对见 §5），但改变数值解释。
③ 若未来需要高精度方向区分，应改用 floor = 0，
   或单独记录未 floor 的 raw（不得用 floor 后的比值反推原始计数）。
④ floor 的加法口径 = 【方案 A：全加】：
   raw = count + 1（count = 100 → raw = 101；count = 0 → raw = 1）。
   不采用方案 B（仅 count = 0 时加 1）。§3.3 的 101/201 与 1.71 均按方案 A 计算。
```

---

## §2 测试协议

### 2.1 矩阵（T1–T4）

```text
公共参数：REPS=100  HOP=0.9  CAP=1.0  FLOOR=1.0  TOL=1e-9
Soft 邻居遍历顺序 = 字典序升序（E28 默认口径）

T1 order_shadow
  [a,b]×REPS vs [b,a]×REPS
  签名：无向 = {(u,v): N}；A1 = {(u,v): ordered_count}
  能力 = 状态不同

T2 multipath
  单路 = [A,B]+[A,C]；双路 = [A,B]+[B,C]+[A,C]（各 ×REPS）
  测量 seed=A 时 C 的读数；能力 = |单路 − 双路| > TOL

T3 role_query（单标记——不是双槽位）
  Role=有：语料 [dog,M_AGENT,cat,M_PATIENT] +
           [cat,M_AGENT,dog,M_PATIENT]（各 ×REPS）
  Role=无：语料 [dog,cat]×REPS；M_AGENT 未学（B05 阴性对照）
  测量 seed=M_AGENT 时 dog 与 cat 的读数；能力 = |v(dog) − v(cat)| > TOL

T4 adjacency_binding
  [a,f,b]×REPS
  测量：A1 中 ordered_count[(a,b)] > 0（无向用 connection_count(a,b) > 0）
  能力 = 直接记录存在
```

**T4 注明（写死）**：A1 下 `[a,f,b]` 记录 `a→b`，所以 T4 在 8 格**全为 True**，
**失去区分能力**。它不是方向判据，只是"事件内全对绑定"的判据；**不占 E80 结论**。

### 2.2 P1a（沿用 v1 的操作定义，重新预注册）

```text
注意：P1a 的 Direction 轴【沿用 v1 的 L1 口径，不切换到 A1】。
      两条测试线不混用存储；报告里必须标出每个测试块用的存储
      （矩阵 = L0 / A1；P1a = L0 / L1；P4 = L0 / L1 / L2）。

链：x0–…–x5；无向 / L1 正向 / L1 反向；seed=x0
叉：a–{b,c}–d
测量同 v1：
  P1a-1 链上波次顺序 == 真实顺序
  P1a-2 与波次相容的线性顺序数 == 2
  P1a-3 只看 wave：正/反相同（方向盲）
  P1a-4 只看振幅：无向相同；L1 不同
  P1a-5 末态排名重建 wave：错配 0（Max）
```

### 2.3 P4（沿用 v1 的操作定义，重新预注册）

```text
E1=[a,R1,b]  E2=[a,R2,b]  E3=[b,R1,a]  E4=[a,x,R1,b]（各 ×REPS）
P4-1 L0：E1/E2 的 connection_count(a,b) 相同
P4-2 L1：count(a→R)=100、count(R→b)=100、count(a→b)=0
P4-3 L0 正反同状态；L1 正反不同计数
P4-4 L2：count(a,R,b)=100、count(b,R,a)=0
P4-5 E4：L0 connection_count(a,b)=100；L2 count(a,R,b)=0
```

---

## §3 预注册判据

### 3.1 M1（修正版预测表，8 格 × 4 项）

```text
格子                      T1 order  T2 multipath  T3 single-marker  T4 direct-bind
Max  · 无角色 · 无向          False       False          False             True
Max  · 有角色 · 无向          False       False          False             True
Max  · 无角色 · 有向(A1)      True        False          False             True
Max  · 有角色 · 有向(A1)      True        False          False             True
Soft · 无角色 · 无向          False       True           False             True
Soft · 有角色 · 无向          False       True           False             True
Soft · 无角色 · 有向(A1)      True        True           False             True
Soft · 有角色 · 有向(A1)      True        True           False             True
```

### 3.2 M2 / M3 / M4

```text
M2 Role 两取值在 T1–T4 上逐项相等（操作范围仅【单标记】；不代表角色轴结论）
M3 Direction 轴只翻转 T1（False→True）；T4 在两端均为 True（不翻转）
M4 Aggregation 轴翻转 T2（False→True），在两种 Direction 与两种 Role 下均成立
```

### 3.3 参考值（非判据，跑后核对）

```text
M1 的 T2：Max 0.9/0.9；Soft 0.9/1.0（未封顶原始和 1.71 —— 见 §5.3）
M1 的 T3（Role=有）：Max dog=cat=0.9×101/201 ≈ 0.452239
                     Soft dog=cat=1.0（经 M_PATIENT 累加后封顶）
                     —— 判据只看 dog == cat，不看绝对值
```

> **跑后更正（2026-10-26；不改判据）**：本节预写的 Max `dog=cat≈0.452239` 是只算
> **直连一跳**的估计。实测为 **0.81/0.81** —— 两跳 `M_AGENT→M_PATIENT→dog` 的 0.81
> 压过直连的 0.4522。判据只看 `dog == cat`，不受影响；**正式参考值以实测 0.81/0.81 为准**。
> 预写值原文保留，作为"低估 Max 多跳效应"的记录（不是实现错误）。

---

## §4 23 条 checks（v2 重新预注册，编号 v2-C01…v2-C23）

```text
v2-C01  M1: Max  × absent  × undirected   → 期望 (F,F,F,T)
v2-C02  M1: Max  × present × undirected   → 期望 (F,F,F,T)
v2-C03  M1: Max  × absent  × directed(A1) → 期望 (T,F,F,T)
v2-C04  M1: Max  × present × directed(A1) → 期望 (T,F,F,T)
v2-C05  M1: Soft × absent  × undirected   → 期望 (F,T,F,T)
v2-C06  M1: Soft × present × undirected   → 期望 (F,T,F,T)
v2-C07  M1: Soft × absent  × directed(A1) → 期望 (T,T,F,T)
v2-C08  M1: Soft × present × directed(A1) → 期望 (T,T,F,T)
v2-C09  M2: Role 两取值四位逐项相等（4 对；仅单标记）
v2-C10  M3: Direction 只翻转 T1；T4 两端均 True（4 对）
v2-C11  M4: Aggregation 翻转 T2（4 对）
v2-C12  P1a-1 链顺序 == 真实顺序           【已知性质复现：BFS 波次】
v2-C13  P1a-2 叉的一致顺序数 == 2          【已知性质复现：BFS 波次】
v2-C14  P1a-3 wave 正/反相同（方向盲）      【已知性质复现：BFS 不区分正反】
v2-C15  P1a-4a 无向振幅正/反相同
v2-C16  P1a-4b L1 振幅正/反不同
v2-C17  P1a-5 末态重建 wave 错配 == 0      【已知性质复现：max 路径单调】
v2-C18  P4-1 L0 不标关系                  【已知性质复现：L0 公理一】
v2-C19  P4-2 L1 中介结构 100/100/0        【已知性质复现：E5/E13】
v2-C20  P4-3 L0 同状态 / L1 不同计数       【已知性质复现：E5/E13】
v2-C21  P4-4 L2 有序三元组 100/0          【已知性质复现：E15】
v2-C22  P4-5 填词：L0 100 / L2 0          【已知性质复现：E15】
v2-C23  R0 八文件哈希前后一致 + 登记值一致
```

**映射声明**：v2-C01…C08 是 M1 的 8 行逐格展开；v2-C12…C17 是 P1a 的 5 项
（P1a-4 拆为 4a/4b 两个子例）；v2-C18…C22 是 P4 的 5 项；v2-C23 是 R0。
**以上 23 条全部为本文件新写死，不复用 v1 的编号或预测表。**

---

## §5 三条方法论注记（写死）

### 5.1 `_adj` 私有属性依赖

```text
Soft 读取端（无向 Level）依赖 L0 的私有属性 `_adj` 枚举邻居；
这是与 E28 同源的【既有耦合】。若 L0 内部邻接表示变更，Soft 需同步修改。
本实验不修改 L0，也不把该耦合伪装成公有接口。
```

### 5.2 T4 的地位

```text
T4 在 A1 下 8 格全 True，失去区分能力；它是"事件内全对绑定"的判据，
不是方向判据。E80 的方向判据只剩 T1。check 名称中保留 "direct-bind"，
报告与结论中不得把 T4 计入方向证据。
```

### 5.3 Soft 的 cap

```text
cap = 1.0 是 E28 的人为上限（CAP=1.0），不是自然饱和。
同一三角语料的未封顶原始和 = 1.71（E28 T5 记录；封顶损失 0.71）。
T2 支持"Soft 能累积多路证据"；不支持"1.0 是自然饱和"。
```

---

## §6 范围注记（沿用 v1 §8，写死）

```text
T3 只测【单个标记作种子】；subject/object 双槽位没有实现、没有预注册。
⇒ 本实验只支持"单标记不足以消歧"；
  不支持"角色不可表示"或"Role 轴无能力"；E80 核心假设仍【未决】。
```

---

## §7 只读与不做

```text
R0 八文件哈希前后一致且等于登记值：
   synapse_net.py / synapse_net_v2.py / synapse_net_v3.py
   order_layer.py / context_layer.py / chunk_layer.py
   compose_layer.py / experiments/exp34_working_memory.py

不做：
· 不改 synapse_net.py / order_layer.py / context_layer.py / 其他已验收文件；
· 不新增层文件（DirectedL0 只在实验文件内，测试用）；
· 不跑双槽位角色、不做训练/优化；
· 不把 floor 后的比值当原始计数使用。
```

---

## §8 双向落点与产物

```text
若 23 条全过 → 矩阵结论成立（Direction = L0 内的方向位；T4 不参与方向结论）；
               P1a/P4 按"已知性质复现"入报告。
若任一不过 → 先查实现（A1 计数、floor、归一化、cap），再谈机制；不修改本预注册。
不预分配 B 编号。

产物（待终审通过后创建/运行）：
· DESIGN-E80-PRE-v2.md（本文件）
· experiments/exp80_pre_v2.py
· outputs/exp80_pre_v2.json
· REPORT-E80-PRE-v2.md
```
