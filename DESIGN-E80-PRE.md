# DESIGN-E80-PRE：L0 基底的 8 格能力矩阵 + 轨迹顺序 + 三元组承载

状态：**设计稿（先于代码与运行；判据预注册）**。日期：2026-10-26。
性质：**理论测试**。不涉及沙盒、调度器、多循环；只测 L0 基底与既有上层（L1/L2）的**存储/读取能力**。
依赖：`synapse_net.py`（L0 v1，冻结）、`order_layer.py`（L1 方向）、`context_layer.py`（L2 三元组）、
E28（max / sum 读取端语义）、E16（角色标记）、C28 / C30 / B03 / B37。

---

## §0 一句话

```text
把"聚合（Max/Soft）× 角色（无/有）× 方向（无向/有向）"的 8 个格子全部跑一遍，
用同一组受控语料测每个格子"能区分什么、不能区分什么"；
再用 P1a（单步扩散的中间态轨迹）与 P4（(a,R,b) 三元组）各钉一个机制问题。
输出四层报告：Capability / Representation / Attribution / Minimality。
```

---

## §1 8 格的操作定义

```text
Aggregation ∈ {Max, Soft}
  Max  = L0/ L1 自带的 activate（best-path，max 吸收，hop_decay = 0.9）
  Soft = E28 的 sum 读取端语义（单次发射 + 出队冻结 + 累加 + cap = 1.0），
         仅在实验文件中实现，不改任何已验收文件

Role ∈ {无, 有}
  无 = 语料是裸 token 序列
  有 = 角色标记作为【输入侧 token】显式出现（同 E16 的"把"）
       —— 标记不新增机制，只新增词表项

Direction ∈ {无向, 有向}
  无向 = L0 `SynapseNet.learn(event)`（一次事件内的无序对，N 永久累计）
  有向 = L1 `OrderLayer.learn(ordered_event)`（相邻有序对，分方向计数）
```

8 个格子：

```text
Max × 无角色 × 无向      Max × 无角色 × 有向
Max × 有角色 × 无向      Max × 有角色 × 有向
Soft × 无角色 × 无向     Soft × 无角色 × 有向
Soft × 有角色 × 无向     Soft × 有角色 × 有向
```

---

## §2 语料与测量协议（全部固定）

公共参数（跑后不改）：

```text
REPS = 100     HOP = 0.9     CAP = 1.0     TOL = 1e-9
Soft 的邻居遍历顺序 = 字典序升序（E28 默认口径）
```

### 2.1 矩阵的四个能力测试（T1–T4）

```text
T1 order_shadow（存储能否区分 a→b 与 b→a）
  语料 A = 事件 [a,b] ×REPS；语料 B = 事件 [b,a] ×REPS
  测量：两份【存储状态签名】是否不同
  签名：无向 = {(u,v): N}；有向 = {(u,v): n(u→v)}
  能力 = (状态不同)

T2 multipath（读取能否区分"单路"与"两条等强路"）
  单路语料 = [A,B]×REPS + [A,C]×REPS
  双路语料 = [A,B]×REPS + [B,C]×REPS + [A,C]×REPS
  测量：seed=A 时 C 的读数
  Max = activate(A)；Soft = sum_activate(A)
  能力 = |v_单路(C) − v_双路(C)| > TOL

T3 role_query（角色标记【单独】能否消歧）
  语料 = [dog, M_AGENT, cat, M_PATIENT] ×REPS
       + [cat, M_AGENT, dog, M_PATIENT] ×REPS
  测量：seed = M_AGENT 时 dog 与 cat 的读数
  能力 = |v(dog) − v(cat)| > TOL
  注：本测试只用【一个】标记作种子；用前缀 [dog,M_AGENT] 查询属 L2，不属本测试

T4 adjacency_binding（事件内"隔着填词"是否直接绑定）
  语料 = [a, f, b] ×REPS
  测量：存储中是否直接存在 a–b 记录（L0：connection_count(a,b) > 0；
        L1：count(a→b) > 0）
  能力 = 直接记录存在
```

### 2.2 P1a：单步扩散的中间态轨迹

```text
仪器：复制一份 max 扩散的遍历过程，按 BFS 波次记录快照（不改 L0 文件）
输出：wave[v] = v 第一次被点亮的波次；final[v] = 末态值

链语料（长度 6）：x0–x1–…–x5
  无向：事件 [xi, xi+1] ×REPS
  有向：事件 [x0,x1,x2,x3,x4,x5] ×REPS
  反向有向对照：事件 [x5,x4,x3,x2,x1,x0] ×REPS
叉语料：a–b, a–c, b–d, c–d（波次 a0 / b1,c1 / d2）

测量：
  P1a-1 链上"波次序列"是否等于真实顺序（给定 seed = x0）
  P1a-2 叉上"与波次相容的线性顺序"有几个（并列波次可互换）
  P1a-3 波次结构能否区分正向 / 反向（只看 wave 向量，不看振幅）
  P1a-4 振幅能否区分正向 / 反向（只看 final 值；无向 vs 有向分别测）
  P1a-5 末态能否重建波次（Max：按值降序排名 vs wave；错配数）
```

### 2.3 P4：`(a, R, b)` 三元组

```text
语料：
  E1 = [a, R1, b] ×REPS
  E2 = [a, R2, b] ×REPS
  E3 = [b, R, a]  ×REPS
  E4 = [a, x, R, b] ×REPS

测量：
  P4-1 关系是否"标注在 a–b 边上"：E1 / E2 两份 L0 的 connection_count(a,b) 是否相同
  P4-2 关系是否以"中介节点"可达：L1 中 count(a→R)=? count(R→b)=? count(a→b)=?
  P4-3 正反三元组（a,R,b）vs（b,R,a）能否区分：L0 状态签名 / L1 计数
  P4-4 L2 是否原生存储有序三元组：count(a,R,b) 与 count(b,R,a)
  P4-5 填词打断邻接后：L0 的 connection_count(a,b) 与 L2 的 count(a,R,b)
```

---

## §3 预注册判据（跑后不改）

### 3.1 矩阵预测（M）——逐格核对

```text
M1 每一格的 4 位能力向量必须等于下表（8 格 × 4 项）：

  格子                  T1 order   T2 multipath   T3 role   T4 direct-bind
  Max · 无角色 · 无向      False       False         False        True
  Max · 有角色 · 无向      False       False         False        True
  Max · 无角色 · 有向      True        False         False        False
  Max · 有角色 · 有向      True        False         False        False
  Soft · 无角色 · 无向     False       True          False        True
  Soft · 有角色 · 无向     False       True          False        True
  Soft · 无角色 · 有向     True        True          False        False
  Soft · 有角色 · 有向     True        True          False        False

M2 Role 轴不改变任何一列（角色=无 vs 有 的四行逐项相等）
   —— 预算：这是"角色标记不是存储维度"的判据
M3 Direction 轴必须同时翻转两列：T1 False→True、T4 True→False
   —— 在 Max/Soft × 角色两取值下均成立（4 对）
M4 Aggregation 轴必须翻转 T2：False→True
   —— 在 方向/角色 四组合下均成立
```

### 3.2 P1a 判据

```text
P1a-1 链（seed 固定为 x0）：由 wave 得到的顺序 == 真实顺序            → 预期 True
P1a-2 叉：与 wave 相容的线性顺序数 == 2（b,c 可互换）                 → 预期 2
P1a-3 正向 vs 反向（只看 wave 向量）完全相同                          → 预期 True（不可区分）
P1a-4 正向 vs 反向（只看 final 振幅）：
        无向 → 完全相同（不可区分，预期 True）
        有向 → 不同（可区分，预期 True）
P1a-5 末态排名重建 wave：错配数 == 0（Max 口径）                       → 预期 0
```

### 3.3 P4 判据

```text
P4-1 E1 / E2 的 connection_count(a,b) 相同（L0 不标注关系）            → 预期 True
P4-2 L1：count(a→R)=REPS、count(R→b)=REPS、count(a→b)=0                → 预期 (100,100,0)
P4-3 正反三元组：
        L0 状态签名相同（不可区分）                                    → 预期 True
        L1 计数不同（可区分）                                          → 预期 True
P4-4 L2：count(a,R,b)=REPS、count(b,R,a)=0                            → 预期 (100,0)
P4-5 E4：L0 connection_count(a,b)=REPS；L2 count(a,R,b)=0              → 预期 (100,0)
```

### 3.4 只读与基线

```text
R0 八文件哈希前后一致：
   synapse_net.py / synapse_net_v2.py / synapse_net_v3.py
   order_layer.py / context_layer.py / chunk_layer.py
   compose_layer.py / experiments/exp34_working_memory.py
R1 L0 语料签名（节点数/边数）与构造方式一致，实验只读不写回
R2 不新增层、不改任何已验收文件；Soft 只在实验文件内实现
```

---

## §4 四层报告（输出结构，预先定义）

```text
1. Capability（能做什么）
   8 格 × T1–T4 的布尔矩阵 + P1a 的五项 + P4 的五项。

2. Representation（存了什么）
   L0：无序对计数（同一事件内任意排列 → 同一状态）；
   L1：相邻有向对计数（事件顺序有意义；非相邻对不记录）；
   L2：相邻有序三元组 (a,b)->c（精确的相邻 token 顺序）；
   角色标记：只是普通节点，无角色语义。

3. Attribution（功劳归谁）
   顺序/方向           → L1 的方向计数（不是聚合方式）
   多路证据            → Soft 读取端（不是存储）
   角色消歧            → 输入词表（标记）+ 需要前缀/三元组读取端；标记本身在 L0/L1 读数下不产生能力
   三元组              → 显式中介节点 + 方向（L1 路径）或 L2 的有序三元组；从不作为"边标签"

4. Minimality（最小充分条件）
   顺序：只需方向维度（1 个额外计数轴）
   多路：只需换读取规则（0 个额外存储）
   角色：1 个标记 token + 一个双 token 前缀读取端（L2）；单标记不够（T3 全 8 格为 False）
   三元组：1 个中介节点 + 方向，或 L2 的三元组键；不可能是"两个节点 + 一个标签"的原生边
```

---

## §5 双向落点（跑前写死）

```text
若 M1–M4 / P1a / P4 全部符合预测 → 四层报告成立，形成 E80-PRE 的基线结论；
若任一不符合 → 先查实现（语料、归一化、cap、邻接），再谈机制；
            不符合的项按实测记录，不修改预测表。
不预分配 B 编号；若出现机制性边界，跑完后按规定新立。
```

---

## §6 不做

```text
· 不引入沙盒 / 调度器 / 多循环 / 新层；
· 不改 L0 / L1 / L2 / L4 / L5 的任何已验收文件；
· 不做"训练/优化/学习率"类内容——本文件是基底能力测试，不是训练实验；
· 不把 Soft 的 cap 语义偷换成 max（严格照 E28：单次发射 + 出队冻结 + cap=1.0）；
· 不声称"基底理解角色/关系"——只测可区分性。
```

---

## §7 产物

```text
· DESIGN-E80-PRE.md（本文件，先于代码）
· experiments/exp80_pre.py
· outputs/exp80_pre.json（含 checks + 原始数字 + 四层报告）
```

---

## §8 事后范围注记（2026-10-26 追加；**不修改 §1–§7 的任何预注册判据**）

```text
审核发现：报告曾把 T3 的结果表述为"Role 轴零贡献"。该表述【撤回】。

· §3.1 M2 与 §4 中所有与"角色"有关的句子，其操作范围只到【单个标记作种子】；
  它们没有实现、也没有预注册 subject/object 双槽位查询。
· 因此本设计只能支持："单标记在 L0/L1 读数下不足以消歧"。
  不能支持："角色不可表示"或"Role 轴无能力"。
· E80 核心假设（Role 可分离性 / Max+Role 能否解决关系绑定）在本设计中【未决】。
· 若将来补测，须新增 T3'（双槽位）并单独预注册；不得用本文件的 M2 代替。
```
