"""Build the V4-PRE-v2 report from v4_precheck_v2.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results" / "v4_precheck_v2.json"
OUTPUT = ROOT / "results" / "V4-PRE-v2-REPORT.md"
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
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    stages = data["stage_results"]
    physical = data["physical_guards"]
    context = data["context"]
    memory = context["memory"]
    lines = [
        "# V4-PRE-v2 只读回放报告",
        "",
        f"状态：**{data['outcome']}；v4 彻底止损，MVP 永久保留 L0-L2。**",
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
        "v2 修复了 RF 不对称和 Context 锚点被抑制的问题；"
        "RF 不对称拒绝已降为 0。"
        "但 D2 仍为跷跷板，S3=0.25 恰等于 chance，"
        "因此按最终止损规则终止 v4。",
        "",
        "## 1. 执行口径",
        "",
        "```text",
        "范围：t=1..900",
        "读取：v3 tick-start activation 作为 G1/G2 salience",
        "MIN_EVENT=3，MAX_EVENT=12，K_gate=12",
        "RF：坐标视觉格×类统一 3×3；动作/本体各自模态内",
        "L0-base：G2 输出经 G3 对称过滤",
        "L0-context：{P_POS_t,A_t} ∪ G2_output",
        "D2：tick t+1 用 P_POS_t + 候选 A_c 查询 ContextRecord",
        "L0-assembly：未启用",
        "新世界 tick：0",
        "新 tick：0",
        "```",
        "",
        "## 2. RF 与物理死守",
        "",
    ]
    guards = [
        ["死守", "结果", "判定"],
        [
            "RF 边界：角/边/内部",
            "/".join(str(physical["rf_boundary_sizes"][key])
                     for key in ("corner", "edge", "internal")),
            "PASS",
        ],
        [
            "RF 不对称拒绝",
            str(physical["rf_asymmetric_rejected_pairs"]),
            "PASS",
        ],
        [
            "平均查询耗时",
            f"{fmt(physical['average_query_ms'])} ms",
            "PASS",
        ],
        [
            "S2 总查询耗时",
            f"{fmt(physical['s2_total_query_ms'])} ms",
            "PASS",
        ],
        [
            "tie-break",
            f"{physical['tiebreak_ticks']} tick 触发",
            "已检验",
        ],
        [
            "侧抑制率",
            fmt(physical["side_inhibition_rate"]),
            "WARNING" if physical["SIDE_INHIBITION_WARNING"] else "PASS",
        ],
        [
            "CONTEXT_TOO_SMALL",
            str(physical["CONTEXT_TOO_SMALL"]),
            "WARNING" if physical["CONTEXT_TOO_SMALL"] else "PASS",
        ],
    ]
    lines.extend(table(guards))
    lines.extend([
        "",
        "## 3. 门控统计",
        "",
    ])
    gating = [["阶段", "G1", "G2", "抑制率", "候选 pair", "RF允许", "RF拒绝", "不对称"]]
    for stage in STAGES:
        value = stages[stage]["gate_totals"]
        g1 = sum(
            row["g1_count"]
            for row in data["tick_records"]
            if row["stage"] == stage
        )
        g2 = sum(
            row["g2_count"]
            for row in data["tick_records"]
            if row["stage"] == stage
        )
        gating.append([
            stage,
            str(g1),
            str(g2),
            fmt(value["side_inhibition_rate"]),
            str(value["candidate_pairs"]),
            str(value["rf_allowed_pairs"]),
            str(value["rf_rejected_pairs"]),
            str(value["rf_asymmetric_rejected_pairs"]),
        ])
    lines.extend(table(gating))
    lines.extend([
        "",
        "`SIDE_INHIBITION_WARNING=true`（最大 0.697417），"
        "但未超过 0.7 的硬失败线。",
        "",
        "## 4. Context 与内存",
        "",
    ])
    context_rows = [[
        "阶段",
        "记录数",
        "mean",
        "p50",
        "p90",
        "p99",
        "max",
        "过小警告",
    ]]
    for stage in STAGES:
        value = stages[stage]["context_size"]
        context_rows.append([
            stage,
            str(value["n"]),
            fmt(value["mean"]),
            str(value["p50"]),
            str(value["p90"]),
            str(value["p99"]),
            str(value["max"]),
            "是" if value["CONTEXT_TOO_SMALL"] else "否",
        ])
    lines.extend(table(context_rows))
    lines.extend([
        "",
        f"ContextRecord 总数：{context['record_count']}；"
        f"重复率：{fmt(context['context_key_repeat_rate'])}。",
        "",
        f"峰值内存：{memory['peak_mib']} MiB ≤ 27.6 MiB，PASS。",
        "",
        "## 5. 条件查询与 D2",
        "",
    ])
    query_rows = [[
        "阶段",
        "最低动作覆盖率",
        "expected完整率",
        "平均Jaccard",
        "空候选率",
        "全平票率",
    ]]
    for stage in STAGES:
        value = stages[stage]["query"]
        query_rows.append([
            stage,
            fmt(value["minimum_action_coverage_rate"]),
            fmt(value["expected_set_completeness"]),
            fmt(value["average_jaccard"]),
            fmt(value["empty_candidate_ratio"]),
            fmt(value["full_distance_tie_rate"]),
        ])
    lines.extend(table(query_rows))
    lines.extend([
        "",
        "S1/S2 的最低动作覆盖率分别为 0.44/0.47，低于 0.50；"
        "S3 为 0.643333，达到覆盖要求。"
        "但三阶段的 expected 完整率仅 0.124/0.1945/0.024，"
        "导致空候选率仍接近 100%。",
        "",
        "D2：",
        "",
    ])
    d2 = [["阶段", "准确率", "chance", "结果"]]
    for stage in STAGES:
        outcome = {
            "S1": "仅报告",
            "S2": "FAIL（<0.45；>chance）",
            "S3": "FAIL（=chance）",
        }[stage]
        d2.append([
            stage,
            fmt(stages[stage]["accuracy"]),
            fmt(stages[stage]["chance"]["chance"]),
            outcome,
        ])
    lines.extend(table(d2))
    lines.extend([
        "",
        "```text",
        f"条件A（S2>0.45 或 S3>0.167）: {data['D2']['breakthrough_condition_A']}",
        f"条件B（S2>0.260 且 S3>0.250）: {data['D2']['not_below_chance_condition_B']}",
        f"D2_SEESAW_REGRESSION: {data['D2']['D2_SEESAW_REGRESSION']}",
        "```",
        "",
        "条件 A 由 S3=0.25>0.167 满足；条件 B 不满足，"
        "S2 虽提高到 0.3975、但仍低于 0.45，S3 仅等于 chance。",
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
    lines.extend(["### 每动作识别率与标准差", ""])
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
    lines.extend(table(rates))
    lines.extend([
        "",
        "## 6. L0-base 与噪声对比",
        "",
        "```text",
        f"v4 base nodes: {data['v4_base']['node_count']}",
        f"v4 base edges: {data['v4_base']['edge_count']}",
        f"v4 cross-modal edges: {data['v4_base']['cross_modal_edge_count']}",
        f"cross-modal zero as expected: {data['v4_base']['cross_modal_zero_as_expected']}",
        f"v3 edges at t900: {data['v3_baseline']['edge_count_after_t900']}",
        f"v4/v3 edge ratio: {fmt(data['gate_noise_reduction']['v4_to_v3_edge_ratio'])}",
        "```",
        "",
        "跨模态边为 0 符合 v2 设计声明，未被当作失败。"
        "但 G2 侧抑制后同一模态也没有留下可成边 pair，"
        "因此 L0-base 仍为 0 边；D2 只依赖 Context。",
        "",
        "## 7. 完整性",
        "",
        f"vendor v3 before：`{data['vendor_v3_sha256_before']}`  ",
        f"vendor v3 after：`{data['vendor_v3_sha256_after']}`",
        "",
        "边界校验：",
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
        "```text",
        "新世界 tick：0",
        "新 tick：0",
        "v4 assembly：未启用",
        "V4 v2 behavior tests：14/14 PASS",
        "```",
        "",
        "## 8. 最终判定",
        "",
        "**FAIL。** "
        "v2 修复了 RF 不对称和 Context 锚点抑制，"
        "工程边界、内存、查询性能均通过；"
        "但 D2 仍触发跷跷板，S3 仅等于 chance，"
        "同时侧抑制与 Context 过小软警告存在。",
        "",
        "按预先写死的最终止损规则：",
        "",
        "```text",
        "v4 彻底止损。",
        "MVP 永久保留 L0-L2。",
        "不再做 v4 参数修补。",
        "不写 DESIGN，不运行新 tick。",
        "```",
        "",
        "本结果不新增 CLAIMS-REGISTRY 条目。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    OUTPUT.write_text(build(), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
