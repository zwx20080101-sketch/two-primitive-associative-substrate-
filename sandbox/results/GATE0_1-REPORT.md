# Gate 0.1 报告

状态：**完成（负结果）**。日期：2026-10-26。
数据：`sandbox/results/gate0_1_run.json`（3.68 MB，6 组 × 500 tick）。

## 参数

```text
baseline_hash_gate00 = 37a1fe6e7dd15b8bb490e9e79ddbd4c85b24d9fd4fe5bc6f4ddaf54c9acda393
G1 = {"N0":1.0}   G2 = {"N32":1.0}   G3 = {"N0":1.0,"N63":1.0}
TICKS=500  K=16  W=5  TAU_L4=0.5  hop_decay=0.9  lambda=0  g=0
NOISE_N=2  NOISE_EPS=0.1  NOISE_SEED=20261026  ALPHA=0.7
```

## 结果：全干预 vs 只关噪声

| 组 | 模式 | 首次越界 | crash_form | 越界指标 |
| --- | --- | --- | --- | --- |
| G1 | full | 1 | 复读 | overlap>0.9 |
| G1 | no_noise | 1 | 复读 | overlap>0.9 |
| G2 | full | 1 | 复读 | overlap>0.9 |
| G2 | no_noise | 1 | 复读 | overlap>0.9 |
| G3 | full | 1 | 复读 | overlap>0.9 |
| G3 | no_noise | 1 | 复读 | overlap>0.9 |

**六组全部在 tick 1 触发复读；full 与 no_noise 的崩溃 tick 与形态逐项相同。
干预没有改变任何结果。**

## 机制：为什么 ε_noise=0.1 是 no-op

tick 0 的 topK_16 最小值（第 16 名）：

```text
G1: 0.205891132095
G2: 0.43046721
G3: 0.4782969
```

噪声种子值为 **0.1**，低于三组的 topK_16 截断值。下一 tick 的 topK_16
仍然只包含原来的 16 个高值节点，噪声节点被截掉。

另外两条干预也不起作用：

```text
· 低通滤波 α=0.7：固定点上 seed_t = seed_{t-1}，滤波后仍相同（数学上 no-op）。
· 支撑集监控 + 探索种子：条件是“|S| 不变且未越界”；
  tick 1 起 overlap>0.9 已越界，条件不成立，从未触发。
```

⇒ **Gate 0.1 按预注册的 ε_noise=0.1 无法打破固定点。这是负结果，不是实现 bug。**

## 结论

```text
1. 全干预（noise + lowpass + truncation + support/exploration）
   与只关噪声（lowpass + truncation + support/exploration）在 3 组上完全相同。
2. 没有任何一组进入 500 tick 不越界；全部 tick 1 复读。
3. 原因不是“干预代码没跑”，而是 ε_noise=0.1 低于 topK_16 的截断值，
   噪声永远进不了下一 tick 的种子集。
4. 这确认了 Gate 0.0 的结论：naive 自指迭代是固定点；要打破它，
   必须让扰动进入 topK 保留集，而不是只在 topK 之外注入。
```

## 结构性结论（用户裁定，与 Gate 0.0 合并）

> 1. 纯 L0 自指（topK 回喂）是**固定点**，三组种子在 tick 1 即复读。
> 2. 机制是 **max 吸收 + 幂等传播**：`f(f(x)) = f(x)`，数学必然；
>    不是参数问题，不是数值振荡。
> 3. Gate 0.1 干预无法打破固定点：噪声 0.1 低于 topK 截断值
>    （0.206 / 0.430 / 0.478），低通对固定点是 no-op，探索种子条件未触发。
> 4. **失败的不是 L0，是“纯自指能产生动力学”这个假设。**
>    L1–L6 的外部闭环是打破固定点的必要条件。
> 5. 裁定：接受 C 方向的结构结论，**但进入 Gate 1**（L1 三锚点闭环）；
>    A/B 作为 Gate 0.2 可选路径，当前不做。

## 建议（不改预注册，等你拍板）

```text
方案 A：提高 ε_noise 到高于 topK_16 截断值（如 0.5 或 1.0），
        需重新预注册；这会直接改变 |S|，必须重新评估健康区间。
方案 B：给噪声保留固定槽位（seed 集 = topK_14 + 2 个噪声节点，
        噪声节点跨 tick 持久），需重新预注册；这改变 topK 规则。
方案 C：接受“L0 内部自指无法产生探索”为结构性结论，
        不进入 Gate 1；把对外部调度/世界状态的需求写入报告。
```

**用户裁定：C 的方向 + 进入 Gate 1；Gate 0.2（A/B）不在 MVP 路径上。**

## 待附（Linux CI）

```text
· canonical_state 的跨平台确定性复跑（C.7 ⑨）
· check_inhibition_writes.sh 复跑（C.7 ⑩ / C.8.5）
```
