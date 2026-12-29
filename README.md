# Synapse-Net

> **一个只用两条规则的最小联想基底**：共现绑定（learn）+ 激活扩散（activate）。
> 往上逐层加能力、往下逐条证边界——全部结论带预注册判据、可复现数据与证据登记。
> A minimal two-primitive associative substrate, layered on top of a frozen core, with a pre-registered empirical boundary map.

<p>
  <img alt="experiments" src="https://img.shields.io/badge/experiments-48%20modules%20PASS-brightgreen">
  <img alt="claims" src="https://img.shields.io/badge/claims-42%20C%20%2F%2031%20B-blue">
  <img alt="sandbox" src="https://img.shields.io/badge/sandbox-S1%E2%80%93S16-orange">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

- **交互演示（纯网页、离线可玩）**：[playground.html](./playground.html)（或根目录 [index.html](./index.html) 自动跳转）
- **结论-证据登记表（唯一结论来源）**：[CLAIMS-REGISTRY.md](./CLAIMS-REGISTRY.md)
- **当前架构的能 / 不能边界**：[STAGE-REPORT.md](./STAGE-REPORT.md)
- **中文研究报告**：[REPORT-zh.md](./REPORT-zh.md) · [REPORT-zh.pdf](./outputs/pdf/REPORT-zh.pdf)

---

## 这是什么

`Synapse-Net` 在探索一个问题：**一个极简的联想基底，加上明确声明的上层与外部模块，能长出什么、长不出什么。**

```text
L0  synapse_net.py    共现绑定 + 激活扩散（冻结；无状态、无时间轴、不写回）
 ├─ L1 order_layer.py    方向 / 顺序（相邻有向计数）
 ├─ L2 context_layer.py  上下文（双前缀三元组）
 ├─ L4 chunk_layer.py    组块（成块 / 顺序记录 / 块级序列）
 ├─ L5 compose_layer.py  组合符号（由共现触发，可嵌套）
 └─ stub：language / motor / emotion（外部模块，明确不冒充基底）
```

它不是：
- ❌ 一个大模型或神经网络训练框架（没有梯度下降、没有嵌入向量、没有 Transformer）
- ❌ “人脑就是这样”的断言（BOUNDARY / scan_norms 把这类措辞列为红线）
- ❌ 一个已发表结论的宣称；它是**一个公开的、可复现的实验记录**

**协作方式**：方案提出由专门的方案 AI 负责，执行由 Codex 负责，人类作者负责立规矩与裁决；所有设计先预注册、再跑、再把正负结果一并登记。

---

## 现在做到哪了

| 模块 | 状态 | 入口 |
| --- | --- | --- |
| 主架构与实验套件 | **48 个实验模块全部 PASS**（E0–E48 的 45 个编号 / 46 个模块 + E80-PRE、E80-PRE-v2） | [main.py](./main.py) · [experiments/](./experiments/) |
| 结论登记 | **42 条 C（能力）+ 31 条 B（边界 / 负结果）** | [CLAIMS-REGISTRY.md](./CLAIMS-REGISTRY.md) |
| 自动核对 | `verify_claims` 101/101 PASS · `verify_playground` 7/7 PASS · `scan_norms` 0 FAIL / 0 WARN | 见下方「复现」 |
| 阶段收束 | 三条结构性论证 + 五条**显式缺失**（须由外部接口补足） | [STAGE-REPORT.md](./STAGE-REPORT.md) · [NEXT-PLAN.md](./NEXT-PLAN.md) §9 |
| 沙盒（多脑区 / 闭环学习） | S1–S16 已归档；v1.1 MVP 边界 = **L0–L2**；S16 PASS（Top-5 首次反超 tick 4682） | [sandbox/](./sandbox/) · [S16 报告](./sandbox/results/S16-FOCUSED-HUNGER-REPORT.md) |
| 交互演示 | 26 字母链、Hello 正倒、双前缀、角色、组块、叠词、情绪等场景；单文件离线 | [playground.html](./playground.html) |

> 阶段报告里最值得先读的一句话：
> **L0 是“无状态、无时间轴、不写回”的纯函数层——这既是所有实验可复现的原因，也是机制探索的边界所在。**

---

## 快速开始

### 1. 先玩一下（零依赖）

克隆后直接双击打开 [playground.html](./playground.html)。或部署到 GitHub Pages：`https://<你的用户名>.github.io/<仓库名>/`（根目录 `index.html` 会自动跳转）。

三步上手：顶部「实验场景」选一个 → 点「激活」看波纹逐跳扩散 → 读「本次实验结果」与“证明了什么”。

### 2. 跑全部实验与核对

```powershell
$env:PYTHONHASHSEED = 0        # 固定字符串哈希顺序（顺序类结论可复现）
$env:PYTHONIOENCODING = "utf-8" # Windows 默认 GBK 控制台打印 ≫ 需要

python main.py all             # 48 个实验模块（依赖：标准库；E24–E26 需要 numpy）
python main.py exp1_chain      # 只跑单个实验
python verify_claims.py        # 草稿数值 / 红线 / 数据一致性 101 项
python verify_playground.py    # 网页分析面板：快照 ↔ JSON 逐字段一致 7 项
python scan_norms.py           # 措辞规范扫描
python benchmark.py            # 复杂度基准 -> outputs/benchmark.json

python -m unittest sandbox.tests.test_multi_brain_skeleton   # 沙盒硬约束单测 60 项
```

环境：Python 3.13 实测通过；除 numpy 外仅标准库。每次运行会覆盖 `outputs/<exp>.json`（确定性生成，可复现）。

---

## 仓库地图

```text
synapse_net.py            L0 共现基底（冻结）：learn / activate
order_layer.py            L1 方向 / 顺序层（含有序自转移 = 重复标记）
context_layer.py          L2 上下文层（双前缀三元组）
chunk_layer.py            L4 组块层（成块 / 顺序记录 / 块级序列）
compose_layer.py          L5 组合符号层（由共现触发的 CMP_n 符号）
attention.py              读取端：attention_filter 纯函数
language_stub.py          外部 stub：叠词判定 / 渲染
motor_stub.py             外部 stub：块 -> 字母输出
emotion_stub.py           外部 stub：情绪（读取端增益 / 阈值）
experiments/              E0–E80 全部实验模块（索引见 experiments/README.md）
outputs/                  每次运行的 JSON 数据报告（结论证据）
tests/                    测试
playground.html           单文件交互演示（含只读分析面板）
index.html                跳转到 playground.html

docs/                     研究文档（Stage-2 方向笔记、Phase 1 / 2A 设计与报告、迁移审计等）
STAGE-REPORT.md           阶段收束：能做什么 / 做不了什么（按根因分组）/ 三条结构性论证
OVERVIEW.md               全景总览
HANDOFF.md                接手入口（从哪读起、怎么跑）
CLAIMS-REGISTRY.md        结论-证据登记表（C / B / OBSERVED；唯一结论来源）
BOUNDARY.md               边界宪章（什么不算 / 不能宣称）
L0-SPEC.md / LAYERS-SPEC.md   基底规格 / 上层建设规则
NEXT-PLAN.md              后续计划 + §9 L0 的显式缺失与外部接口需求
REPORT-zh.md              中文研究报告（完整版）
DESIGN*.md / REPORT*.md   各实验的预注册设计（DESIGN-E*）与研究进展报告

sandbox/                  独立沙盒（不改变主架构边界）
 ├─ contract/             预注册、v1.1-MVP-SCOPE、v2.0-MULTI-BRAIN-SPEC、EPISTEMOLOGY-MEMO
 ├─ modules/              Retina / Spine / Glia / Hippocampus / Workspace / World / Shadow
 ├─ operators/            Surprise 算子（predictive / retrieval）
 ├─ event_bus.py          确定性离散事件总线（逻辑时间，无 wall clock）
 ├─ s1_skeleton.py … s16_focused_hunger_run.py   各轮实验入口
 ├─ results/              S1–S16 报告与数据
 └─ tests/                硬约束单测
```

---

## 实验地图

| 轮次 | 实验 | 主题 | 产物 |
| --- | --- | --- | --- |
| **第一轮** | E0–E22 | 单层能力目录：一次一层、每层一个现象 + 消融 / 规模 / 统计 | C01–C22 · B01–B07 |
| **第二轮** | E23–E26 | 组合律 + S1/S2/S3：多层共存与归因、模块分化、模块内动力学、模块间协调 | C23–C26 · B08–B19 |
| **边界量化** | E27–E31 | 上下文窗口边界；max 精确不叠加 / sum 封顶；多尺度读出；闭包审计；自动尺度（弱版本） | C27–C31 · B01–B05 |
| **生成 / 工作记忆 / 抑制** | E32–E43 | 条件与无条件采样、组合符号、轨迹压制等（失败的归档为 `*_FAIL`） | C33–C42 · B21–B36 |
| **嵌套与方向位** | E48 / E80-PRE-v2 | 组合的嵌套（符号本身可再当模式）；A1 方向位 8 格矩阵 | C43 · OBS01 |
| **沙盒 S1–S16** | S1–S16 | 多脑区骨架 → 算子 / 调制 / 闭环 → 三因子赫布、痛觉 D、饥饿门控、事件窗口、STUCK 调整 | 见 `sandbox/results/` |

**沙盒的结论（照实记录）**：
- **S16 PASS**：10500 tick 时 DOWN Top-5 `9.673301` > UP Top-5 `7.159999`，首次反超 tick `4682`；权重只增不减（W_MAX=10）、正 D 门控、20% ε-greedy。
- **按预注册保留的 HALT / FAIL**：S10（D 信号无区分度）、S11 / S12（危险样本不足）、S13（Phase 1 基线不足）、S14（Phase 2 正 D 不足）、S15（Top-5 未反超）。
- **v1.1 MVP 边界**：L0–L2 共现 + 自指闭环；L3/L4–L6 未通过，v4/v5 系列止损，不再参数修补。
- **v2.0 多脑区**：`Retina / Spine / Glia / Hippocampus / Workspace` 五模块 + 确定性事件总线，S1 骨架跑通（A/B 算子只验链路，不评价优劣）。

---

## 研究纪律（这个仓库真正特别的地方）

1. **L0 冻结**：`synapse_net.py` 不再修改；任何新能力必须以“上一层”的形式添加。
2. **C / B 双登记**：能力（C）与边界 / 负结果（B）同样正式、同样编号；负结果不可以删。
3. **先预注册，再运行**：每个实验先写 `DESIGN-*.md`，判据在跑之前写死；跑完只按预注册读法报告。
4. **封箱**：有些命题在只读预检阶段就被判为“结构性不可能”或“没有新内容”，不占实验号但写明理由。
5. **功劳记账**：新增结构必须显式声明是“外部模块”还是“新增层”，不得伪装成 L0 涌现。
6. **数学必然 ≠ 涌现**：例如 `hop_decay^d` 的衰减规律明确标注为 MATHEMATICAL NECESSITY。
7. **机械核对**：`verify_claims.py` / `verify_playground.py` / `scan_norms.py` / 只读文件哈希证据。
8. **措辞红线**：禁止“这说明人类/人脑就是这样”式断言；外部 stub 必须有边界标记；预设参数必须声明。

---

## 核心接口

```python
net = SynapseNet()            # 空网络：0 nodes / 0 connections
net.learn(["A", "B"])         # 共现绑定（事件内两两连接）
acts = net.activate("A")      # 全量激活扩散，弱节点也返回
attention_filter(acts, threshold=0.5)   # 读取端过滤
```

设计原则：**所有信息都是提示词**；**基底不写回**；**读取端选择（max / sum）是两种选择，不是对错**。

---

## 阅读顺序

1. [OVERVIEW.md](./OVERVIEW.md) — 全景总览
2. [STAGE-REPORT.md](./STAGE-REPORT.md) — 能做什么 / 做不了什么（按根因）/ 三条结构性论证
3. [CLAIMS-REGISTRY.md](./CLAIMS-REGISTRY.md) — 唯一结论来源（C / B / OBSERVED）
4. [HANDOFF.md](./HANDOFF.md) — 接手入口：怎么跑、怎么提交、编号约定
5. [NEXT-PLAN.md](./NEXT-PLAN.md) §9 — L0 的五条显式缺失与外部接口需求
6. 沙盒：[v1.1-MVP-SCOPE.md](./sandbox/contract/v1.1-MVP-SCOPE.md) · [v2.0-MULTI-BRAIN-SPEC.md](./sandbox/contract/v2.0-MULTI-BRAIN-SPEC.md) · [S16 报告](./sandbox/results/S16-FOCUSED-HUNGER-REPORT.md)

---

## 边界声明（请不要替它说它没证明的话）

- 所有结论的范围都限定在**所考察的受控输入族 / 玩具世界**内；不外推到真实大脑、真实语言或通用智能。
- 沙盒实验的 PASS 只说明预注册判据成立（例如 S16 只说明权重反超与行为偏好形成），**不证明因果推理或意识**。
- 多模态在当前阶段已明确“不做”；抑制控制已收口；自动化命题（自动选点 / 自动建边）在 L0 信息层不可能非平凡。
- 这是研究记录，不是产品；欢迎复现、质疑、开 issue。

---

## License

[MIT](./LICENSE) © zwx20080101-sketch
