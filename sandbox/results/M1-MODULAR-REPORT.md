# M1 模块化拓扑实现报告

状态：**PASS；可进入 M2 预注册，但 M2 尚未运行。**

日期：2026-10-27

## 1. 范围

```text
已实现：ModuleRegistry、四个独立 L0Handle、命名空间硬隔离、
        b:→v: 查询路径、模拟 tick 单测。

未运行：世界状态机、Gate 2 回放、新 tick、长实验。
```

M0 规范：

- `sandbox/contract/v2.0-MODULAR-M0.md`

实现：

- `sandbox/module_registry.py`
- `sandbox/tests/test_module_registry.py`

## 2. 模块与固定词典

| 模块 | 命名空间 | 词典节点数 |
| --- | --- | ---: |
| `L0-Visual` | `v:` | 402 |
| `L0-Action` | `a:` | 5 |
| `L0-Proprio` | `p:` | 114 |
| `Binding` | `b:` | 521 |

四个模块分别持有独立 `L0Handle` 实例，不共享底层网络。
`P_EXT_1` 不属于本体感觉词典，因此 Proprio 为 114 而不是 115。

smell/touch 仅保留命名空间：

```text
smell → s:
touch → t:
```

词典为空；M1 不创建对应实例，也不允许运行时造节点。

## 3. 隔离行为

普通子图越界：

```text
ERROR: MODULE_ISOLATION_VIOLATION
```

覆盖：

- Visual 接收 `a:UP`；
- Action 接收 `v:` 节点；
- Proprio 接收 `b:` 节点；
- 未预注册节点。

绑定层越界：

```text
ERROR: BINDING_NAMESPACE_VIOLATION
```

覆盖：

- 直接喂原始 `v:V_AGENT_0_0`；
- 同一次绑定事件出现两个同模态节点；
- 未预注册 `b:` 节点。

每个模块每个 tick 至多一次 `learn`；重复写入：

```text
ERROR: MODULE_WRITE_LIMIT_VIOLATION
```

## 4. `b:→v:` 查询路径

```text
binding.activate({b:a:A_c: 1.0})
  → 收集非零 b:v: 节点
  → strip "b:"，得到 S_v
  → visual.activate(S_v)
  → 视觉激活值降序 top-N，N=|actual_t|
  → activated visual 数 < N 时返回空候选
```

禁止路径没有实现：

- 不用 `b:` 层激活值直接计算视觉 distance；
- 不把 `S_v` 直接当作 expected_set；
- 不跨过视觉层二次传播。

单元测试构造：

```text
Binding 只含 b:a:UP + b:v:V_AGENT_0_0
Visual 含 edge(V_AGENT_0_0, V_CELL_ON_0_0)
查询 a:UP，N=2
```

结果正确经过：

```text
b:a:UP → b:v:V_AGENT_0_0
       → v:V_AGENT_0_0
       → visual.activate
       → {v:V_AGENT_0_0, v:V_CELL_ON_0_0}
```

这证明 `S_v` 只是视觉层 seed，不是最终预期。

## 5. 动作代表

`top1()` 按以下规则选择：

```text
最高激活值；平票按节点 ID 字典序升序
```

动作节点使用 `a:UP` 等 5 个固定节点。
动作转移写入接口接受 `[a:A_{t-1}, a:A_t]`，超过两个动作节点的输入被拒绝。
M1 不运行 S1/S2/S3，因此动作 top-1 死锁诊断留到 M2。

## 6. 单测结果

模块隔离专项：

```text
Ran 13 tests
OK
```

覆盖：

1. 四个独立实例；
2. 固定词典规模；
3. smell/touch 空词典预留；
4. Visual 越界；
5. Action 越界；
6. Proprio 越界；
7. Binding 拒绝原始视觉节点；
8. Binding 拒绝同模态多节点；
9. Binding 拒绝未注册节点；
10. 每模块每 tick 单写；
11. 模块连接状态隔离；
12. `b:→v:` + visual 二次扩散；
13. 视觉激活不足时返回空候选；
14. top-1 字典序 tie-break。

全量回归：

```text
Ran 73 tests
OK
```

首轮单测实际发现并修正两处契约错误：

```text
1. P_EXT_1 被误归入 Proprio，导致词典 115；
   已排除，恢复预注册的 114。

2. b:v: 节点把前缀 v 当成了 modality 名 visual；
   已改为显式 v/a/p 前缀映射。
```

## 7. 完整性

```text
vendor sha256:
085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f

synapse_net_v3.py：未改
世界运行：未执行
Gate 2 回放：未执行
新 tick：未生成
```

M1 门禁通过。M2 必须在单独预注册后执行，并包含：

- 动作 top-1 分布、最大占比、熵；
- Binding 孤立率、平均点亮率；
- 空候选率、平票率、Jaccard；
- `ACTION_TOP1_LOCKED` / `BINDING_LOW_ACTIVATION` 的阶段硬失败；
- 与 Q3C-v2 最佳值 S2=0.45、S3=0.167 的对照。
