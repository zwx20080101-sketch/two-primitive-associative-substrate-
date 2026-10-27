"""Build the V4-PRE report from v4_precheck.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "results" / "v4_precheck.json"
OUTPUT = ROOT / "results" / "V4-PRE-REPORT.md"
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")
STAGES = ("S1", "S2", "S3")


def fmt(value) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.6f}".rstrip("0").rstrip(".")


def table(rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join("---" for _ in rows[0]) + " |",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def build() -> str:
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    stages = data["stage_results"]
    physical = data["physical_guards"]
    context = data["context"]
    memory = context["memory"]
    rows = data["tick_records"]
    lines = [
        "# V4-PRE L0-EXT 只读回放报告",
        "",
        f"状态：**{data['outcome']}；v4 止损，L0 保留 v3，MVP 仍为 L0–L2。**",
        "",
        "日期：2026-10-27",
        "",
        "## 0. 结论",
        "",
        "```text",
        f"outcome: {data['outcome']}",
        f"hard_failures: {data['hard_failures']}",
        f"D2_SEESAW_REGRESSION: {data['D2']['D2_SEESAW_REGRESSION']}",
        "```",
        "",
        "V4 在真实 SELF 窗口中产生 1679 个 RF 不对称拒绝对，"
        "硬触发 `RF_ASYMMETRIC_REJECT`。同时 G3 允许的 L0-base 边为 0，"
        "Context 查询覆盖率为 0。",
        "",
        "## 1. 前置输入诊断（SELF window_nodes）",
        "",
    ]
    raw = [["阶段", "tick", "|A|=1", "|A|=2", "3≤|A|≤12", "|A|>12", "|A|<3 占比"]]
    for stage in STAGES:
        dist = stages[stage]["raw_length_distribution"]
        raw.append([
            stage,
            str(stages[stage]["n"]),
            str(dist["counts"]["1"]),
            str(dist["counts"]["2"]),
            str(dist["counts"]["3-12"]),
            str(dist["counts"][">12"]),
            fmt(dist["ratios"]["1"] + dist["ratios"]["2"]),
        ])
    lines.extend(table(raw))
    lines.extend([
        "",
        "三阶段 `|A_t|<3` 均为 0%，因此 `MIN_EVENT=3` 保留，不调整为 2。",
        "",
        "## 2. 实现与回放口径",
        "",
        "```text",
        "v4 文件：sandbox/synapse_net_v4.py",
        "范围：t=1..900",
        "L0-base：v3 二元 learn + max activate",
        "L0-context：稀疏 ContextRecord",
        "L0-assembly：未启用",
        "MIN_EVENT=3，MAX_EVENT=12，K_gate=12，MIN_CONTEXT=1",
        "G1/G2 salience：v3 tick-start activate 结果，只读",
        "G3：只过滤 L0-base pair；context 使用 G1/G2 活跃集",
        "查询：{p:P_POS_t, a:A_c} ⊆ ContextRecord.context",
        "```",
        "",
        "## 3. 输入门控",
        "",
        "### 原始与门控后长度",
        "",
    ])
    lengths = [[
        "阶段",
        "raw p50/p90/p99/max",
        "gated p50/p90/p99/max",
        "gated≤12",
        "skip",
    ]]
    for stage in STAGES:
        value = stages[stage]
        raw_p = value["raw_length_percentiles"]
        gated_p = value["gated_length_percentiles"]
        lengths.append([
            stage,
            f"{raw_p['p50']}/{raw_p['p90']}/{raw_p['p99']}/{raw_p['max']}",
            f"{gated_p['p50']}/{gated_p['p90']}/{gated_p['p99']}/{gated_p['max']}",
            fmt(value["gated_le_12_rate"]),
            fmt(value["skip"]["ratio"]),
        ])
    lines.extend(table(lengths))
    lines.extend([
        "",
        "G1 没有 skip，也没有超过 12 的原始窗口；三阶段门控后 `|A_t|≤12` 均为 1.0。",
        "",
        "### 侧抑制与 tie-break",
        "",
    ])
    gating = [[
        "阶段",
        "G1 节点数",
        "G2 保留",
        "G2 抑制",
        "抑制率",
        "tie-break tick",
        "tie-break 抑制节点",
    ]]
    total_g1 = 0
    total_g2_suppressed = 0
    for stage in STAGES:
        stage_rows = [row for row in rows if row["stage"] == stage]
        g1 = sum(row["g1_count"] for row in stage_rows)
        g2 = sum(row["g2_count"] for row in stage_rows)
        suppressed = sum(row["g2_suppressed"] for row in stage_rows)
        total_g1 += g1
        total_g2_suppressed += suppressed
        gating.append([
            stage,
            str(g1),
            str(g2),
            str(suppressed),
            fmt(suppressed / g1),
            str(sum(row["tiebreak_triggered"] for row in stage_rows)),
            str(sum(row["tiebreak_suppressed"] for row in stage_rows)),
        ])
    lines.extend(table(gating))
    lines.extend([
        "",
        f"总体侧抑制率：{fmt(total_g2_suppressed / total_g1)}。"
        "预注册建议侧抑制率应 >0 且 <0.5；本次约 0.60，门控偏严。",
        "",
        "Tie-break 在 438 tick 实际触发，规则已被真实数据检验。",
        "",
        "### G3 / RF",
        "",
    ])
    rf = [
        ["指标", "值"],
        ["原始候选 pair", str(data["gate_totals"]["candidate_pairs"])],
        ["RF 允许 pair", str(data["gate_totals"]["rf_allowed_pairs"])],
        ["RF 拒绝 pair", str(data["gate_totals"]["rf_rejected_pairs"])],
        [
            "RF 不对称拒绝 pair",
            str(data["gate_totals"]["rf_asymmetric_rejected_pairs"]),
        ],
        [
            "跨模态拒绝 pair",
            str(data["gate_totals"]["crossmodal_rejected_pairs"]),
        ],
    ]
    lines.extend(table(rf))
    lines.extend([
        "",
        "硬失败 `RF_ASYMMETRIC_REJECT`。"
        "该结果不是实现异常：RF 定义本身使 agent↔非-agent 视觉节点成为单向包含。",
        "",
        "tick=1 的直接证据：",
        "",
        "```text",
        "G2 保留：p:P_LAST_A_STAY, a:DOWN,",
        "          v:V_AGENT_0_1, v:V_CELL_OFF_0_0",
        "G2 已移除：p:P_POS_0_1",
        "V_AGENT_0_1 与 V_CELL_OFF_0_0 的 RF 是单向包含，",
        "因此计入 RF_ASYMMETRIC_REJECT。",
        "```",
        "",
        "## 4. ContextRecord 与内存",
        "",
        "| 指标 | 值 |",
        "| --- | ---: |",
        f"| ContextRecord 总数 | {context['record_count']} |",
        f"| 新记录总数 | {context['created_total']} |",
        f"| 重复命中总数 | {context['repeated_total']} |",
        f"| context_key 重复率 | {fmt(context['context_key_repeat_rate'])} |",
        f"| 每 tick 平均新增 | {fmt(context['new_records_per_tick'])} |",
        f"| context 过小跳过 | {context['skipped_small_total']} |",
        "",
        "内存（tracemalloc，单独回放，不含查询）：",
        "",
        "```text",
        f"current={memory['current_mib']} MiB",
        f"peak={memory['peak_mib']} MiB",
        "limit=27.6 MiB",
        f"within_limit={memory['within_limit']}",
        "```",
        "",
        "## 5. 条件查询与 D2",
        "",
    ])
    query = [[
        "阶段",
        "每个动作最低覆盖率",
        "完整 expected 率",
        "平均 Jaccard",
        "空候选率",
        "全平票率",
    ]]
    for stage in STAGES:
        value = stages[stage]["query"]
        query.append([
            stage,
            fmt(value["minimum_action_coverage_rate"]),
            fmt(value["expected_set_completeness"]),
            fmt(value["average_jaccard"]),
            fmt(value["empty_candidate_ratio"]),
            fmt(value["full_distance_tie_rate"]),
        ])
    lines.extend(table(query))
    lines.extend([
        "",
        "Context 覆盖率为 0。原因是 G2 保留了 `P_LAST_A_*` 等本体节点，"
        "但移除了查询规定的 `P_POS_t`；因此任何 `(P_POS_t,A_c)` 都无法命中。",
        "",
        "D2：",
        "",
    ])
    d2 = [["阶段", "准确率", "chance", "原判定", "说明"]]
    for stage in STAGES:
        note = {
            "S1": "仅报告",
            "S2": "<0.21 FAIL；>0.26 chance 门槛",
            "S3": "0.167–0.29 PARTIAL；>0.25 chance 门槛",
        }[stage]
        d2.append([
            stage,
            fmt(stages[stage]["accuracy"]),
            fmt(stages[stage]["chance"]["chance"]),
            "FAIL" if stage == "S2" else (
                "PARTIAL" if stage == "S3" else "REPORT_ONLY"
            ),
            note,
        ])
    lines.extend(table(d2))
    lines.extend([
        "",
        "跷跷板防御：",
        "",
        "```text",
        f"条件A（S2>0.45 或 S3>0.167）: {data['D2']['breakthrough_condition_A']}",
        f"条件B（S2>0.260 且 S3>0.250）: {data['D2']['not_below_chance_condition_B']}",
        f"D2_SEESAW_REGRESSION: {data['D2']['D2_SEESAW_REGRESSION']}",
        "```",
        "",
        "条件 A 仅因 S3=0.25>0.167 而成立；S2=0.1525 低于 chance，"
        "S3=0.25 没有严格高于 chance，因此是跷跷板。",
        "",
    ])
    for stage in STAGES:
        lines.extend([f"### {stage} 混淆矩阵", ""])
        matrix = [["实际 \\ 识别", *ACTIONS]]
        for actual in ACTIONS:
            matrix.append([
                actual,
                *[
                    str(stages[stage]["confusion"][actual][predicted])
                    for predicted in ACTIONS
                ],
            ])
        lines.extend(table(matrix))
        lines.append("")
    rates = [["阶段", *ACTIONS, "标准差"]]
    for stage in STAGES:
        rates.append([
            stage,
            *[
                fmt(stages[stage]["per_action_rate"][action])
                for action in ACTIONS
            ],
            fmt(stages[stage]["rate_std"]),
        ])
    lines.extend(["### 每动作识别率", ""])
    lines.extend(table(rates))
    lines.extend([
        "",
        "所有阶段 5 个候选全部为空，distance=999 全平票，"
        "tie-break 固定选 UP。",
        "",
        "## 6. 物理死守",
        "",
    ])
    guards = [
        ["死守", "结果", "判定"],
        [
            "3×3 边界",
            f"角={physical['rf_boundary_sizes']['corner']}，"
            f"边={physical['rf_boundary_sizes']['edge']}，"
            f"内={physical['rf_boundary_sizes']['internal']}",
            "PASS",
        ],
        [
            "RF 不对称拒绝",
            str(physical["rf_asymmetric_rejected_pairs"]),
            "FAIL",
        ],
        [
            "单次查询平均",
            f"{fmt(physical['average_query_ms'])} ms",
            "PASS",
        ],
        [
            "S2 查询总耗时",
            f"{fmt(physical['s2_total_query_ms'])} ms",
            "PASS",
        ],
        [
            "tie-break",
            f"{physical['tiebreak_ticks']} tick 触发",
            "已检验",
        ],
    ]
    lines.extend(table(guards))
    lines.extend([
        "",
        "## 7. 门控防噪音对比",
        "",
        "```text",
        f"v3 全部二元边（至 t900）: {data['v3_baseline']['edge_count_after_t900']}",
        f"v4 L0-base 边: {data['v4_base']['edge_count']}",
        f"v4/v3: {fmt(data['gate_noise_reduction']['v4_to_v3_edge_ratio'])}",
        f"reduction: {fmt(data['gate_noise_reduction']['reduction_rate'])}",
        "```",
        "",
        "边数确实减少 100%，但这是由于 G3 允许边为 0，"
        "不能解释为噪声被选择性过滤后仍保留有效结构。",
        "",
        "## 8. 快照边界与完整性",
        "",
    ])
    boundaries = [["tick", "source tick", "source l0_tick", "match"]]
    for tick, value in data["boundary_checks"].items():
        boundaries.append([
            tick,
            str(value["source_tick"]),
            str(value["source_l0_tick"]),
            "是" if value["match"] else "否",
        ])
    lines.extend(table(boundaries))
    lines.extend([
        "",
        f"vendor v3 before：`{data['vendor_v3_sha256_before']}`  ",
        f"vendor v3 after：`{data['vendor_v3_sha256_after']}`",
        "",
        "新世界 tick：0。新 tick：0。",
        "",
        "## 9. 单测",
        "",
        "```text",
        "V4 behavior tests: 13/13 PASS",
        "```",
        "",
        "v3 sha256 作为运行前/后完整性硬校验，不混入 13 项行为单测。",
        "",
        "## 10. 对照与最终判定",
        "",
        "| 来源 | S2 | S3 |",
        "| --- | ---: | ---: |",
        "| v3 单体参考 | .200 | .250 |",
        "| Q3C SUM 加法 | .210 | .290 |",
        "| Q3C-v2 PMI | .450 | .167 |",
        "| M2 模块化 | .1525 | .250 |",
        f"| V4-PRE | {fmt(stages['S2']['accuracy'])} | {fmt(stages['S3']['accuracy'])} |",
        "",
        "V4 判 **FAIL**：",
        "",
        "1. `RF_ASYMMETRIC_REJECT=1679>0`，直接硬失败；",
        "2. G3 允许边 0，L0-base 无结构；",
        "3. G2 移除 `P_POS_t`，Context 覆盖和 expected 完整率均为 0；",
        "4. D2 触发 `D2_SEESAW_REGRESSION`；",
        "5. 内存、长度门控、查询耗时和 3×3 边界虽通过，"
        "不能抵消硬失败。",
        "",
        "不写 DESIGN，不跑新 tick。",
        "L0 保留 v3，MVP 仍为 L0–L2。",
        "",
        "本结果只进沙盒报告，不新增 CLAIMS-REGISTRY 条目。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    OUTPUT.write_text(build(), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
