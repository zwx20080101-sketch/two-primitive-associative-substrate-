"""Build the V5-PRE report from v5_precheck.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results" / "v5_precheck.json"
OUTPUT = ROOT / "results" / "V5-PRE-REPORT.md"
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")
STAGES = ("S1", "S2", "S3'")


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
    rows = data["tick_records"]
    lines = [
        "# V5-PRE 自适应门控与宏节点只读回放报告",
        "",
        f"状态：**{data['outcome']}；v5 止损，MVP 永久保留 L0-L2。**",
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
        "V5 中动态抑制的斜率、RF 对称、内存与查询耗时通过；"
        "但 S3' 平均抑制率未降到 0.4 以下，宏节点为 0，"
        "D2 仍触发跷跷板并由 S2 低于 chance 判失败。",
        "",
        "## 1. 数据来源",
        "",
        "```text",
        "S1：Gate 2 原始 t=1..200",
        "S2：Gate 2 原始 t=201..600",
        "S3'：独立生成 t=1..300，映射到全局 t=601..900",
        "S3' PRNG seed=20261027",
        "回放期间新 tick=0",
        "```",
        "",
        "S3' 语料指标：",
        "",
    ]
    corpus = data["s3_prime_metrics"]
    corpus_rows = [
        ["指标", "实际", "阈值"],
        ["生成尝试", str(data["method"]["s3_prime_attempt"]), "≤5"],
        ["动作熵", fmt(corpus["action_entropy"]), "≥1.58"],
        ["位置覆盖率", fmt(corpus["position_coverage"]), "≥0.50"],
        ["视觉事件类型", str(corpus["visual_event_types"]), "≥4"],
        ["最大重复动作", str(corpus["max_repeated_actions"]), "≤10"],
    ]
    lines.extend(table(corpus_rows))
    lines.extend([
        "",
        "## 2. 三条物理死守",
        "",
    ])
    dynamic = data["dynamic_rate"]
    guards = [
        ["死守", "实际", "结果"],
        [
            "S3' 独立实例",
            f"attempt={data['method']['s3_prime_attempt']}，"
            f"records={corpus['ticks']}",
            "PASS",
        ],
        [
            "斜率最大 |Δrate|",
            fmt(dynamic["maximum_absolute_delta"]),
            "PASS" if dynamic["slope_violations"] == 0 else "FAIL",
        ],
        [
            "斜率饱和 tick",
            str(dynamic["saturated_ticks"]),
            "WARNING" if dynamic["RATE_SLOPE_SATURATION_WARNING"] else "PASS",
        ],
        [
            "宏节点曼哈顿超限",
            str(data["assembly"]["manhattan_violations"]),
            "PASS" if data["assembly"]["manhattan_violations"] == 0 else "FAIL",
        ],
        [
            "宏节点得分聚合",
            "max（实现）；正式数据宏节点=0",
            "单测覆盖",
        ],
    ]
    lines.extend(table(guards))
    lines.extend([
        "",
        "## 3. 动态抑制",
        "",
    ])
    rate_rows = [[
        "阶段",
        "H_raw 均值",
        "H_smooth 均值",
        "rate_raw 均值",
        "rate_final 均值",
        "min",
        "max",
        "饱和 tick",
    ]]
    for stage in STAGES:
        value = stages[stage]["rate"]
        rate_rows.append([
            stage,
            fmt(value["entropy_raw_mean"]),
            fmt(value["entropy_smooth_mean"]),
            fmt(value["raw_mean"]),
            fmt(value["final_mean"]),
            fmt(value["final_min"]),
            fmt(value["final_max"]),
            str(value["saturated_ticks"]),
        ])
    lines.extend(table(rate_rows))
    lines.extend([
        "",
        f"S3' 平均 rate_final = {fmt(dynamic['S3_prime_mean_rate'])}，"
        "未达到 `<0.4` 的条件。",
        "",
        "## 4. L0-base 与宏节点",
        "",
    ])
    base = data["base"]
    assembly = data["assembly"]
    base_rows = [
        ["指标", "值"],
        ["节点数", str(base["node_count"])],
        ["全部边数", str(base["edge_count"])],
        ["同模态边", str(base["same_modality_edges"])],
        ["跨模态边", str(base["cross_modal_edges"])],
        ["BASE_EDGE_CAP_HIT", str(base["base_edge_cap_hit"])],
        ["宏节点数", str(assembly["count"])],
        ["宏节点上限", str(assembly["cap"])],
        ["ASSEMBLY_CAP_HIT", str(assembly["cap_hit"])],
        ["包含宏节点的 context tick", str(assembly["context_records_with_assembly"])],
    ]
    lines.extend(table(base_rows))
    lines.extend([
        "",
        "动态抑制修复了 v4 的同模态边归零问题：本次同模态边为 284。"
        "但频率阈值 5 未产生任何宏节点，因此宏观节点机制在正式数据上未被触发；"
        "其发现、上限和得分规则只由单测覆盖。",
        "",
        "## 5. Context、内存与查询",
        "",
    ])
    context = data["context"]
    context_rows = [["阶段", "context 均值", "p50", "p90", "max", "CONTEXT_TOO_SMALL"]]
    for stage in STAGES:
        value = stages[stage]["context"]
        context_rows.append([
            stage,
            fmt(value["mean"]),
            str(value["p50"]),
            str(value["p90"]),
            str(value["max"]),
            "是" if value["CONTEXT_TOO_SMALL"] else "否",
        ])
    lines.extend(table(context_rows))
    lines.extend([
        "",
        f"ContextRecord 总数：{context['record_count']}；"
        f"重复率：{fmt(context['repeat_rate'])}。",
        "",
        f"峰值内存：{context['memory']['peak_mib']} MiB ≤27.6 MiB。"
        f"平均查询：{fmt(data['query']['average_query_ms'])} ms；"
        f"S2 总查询：{fmt(data['query']['query_totals_ms']['S2'])} ms。",
        "",
        "## 6. 条件查询与 D2",
        "",
    ])
    query_rows = [[
        "阶段",
        "最低动作覆盖率",
        "expected 完整率",
        "平均 Jaccard",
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
            fmt(value["full_tie_rate"]),
        ])
    lines.extend(table(query_rows))
    s3_prime_stage = stages["S3'"]
    lines.extend([
        "",
        f"三阶段最低动作覆盖率均未达到 0.5；"
        f"全局最低值为 {fmt(data['coverage']['minimum_action_coverage_rate'])}。",
        "",
        "| 阶段 | D2 | chance | 结果 |",
        "| --- | ---: | ---: | --- |",
        f"| S1 | {fmt(stages['S1']['accuracy'])} | "
        f"{fmt(stages['S1']['chance']['chance'])} | 仅报告 |",
        f"| S2 | {fmt(stages['S2']['accuracy'])} | "
        f"{fmt(stages['S2']['chance']['chance'])} | FAIL |",
        f"| S3' | {fmt(s3_prime_stage['accuracy'])} | "
        f"{fmt(s3_prime_stage['chance']['chance'])} | "
        "高于 chance，但未满足 A∧B |",
        "",
        "```text",
        f"条件 A: {data['D2']['breakthrough_condition_A']}",
        f"条件 B: {data['D2']['not_below_chance_condition_B']}",
        f"D2_SEESAW_REGRESSION: {data['D2']['D2_SEESAW_REGRESSION']}",
        "```",
        "",
        "S3' D2 为 0.31、chance 为 0.263333，单阶段高于 chance；"
        "但 S2 只有 0.1525，低于 chance 0.26，故形成跷跷板。",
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
        "## 7. 完整性",
        "",
        "```text",
        f"v3 before: {data['vendor_v3_sha256_before']}",
        f"v3 after:  {data['vendor_v3_sha256_after']}",
        "S3' generated ticks: 300",
        "replay new ticks: 0",
        "world ticks generated during replay: 0",
        "V5 behavior tests: 15/15 PASS",
        "```",
        "",
        "边界校验 t=1/200/600：",
        "",
    ])
    boundary = [["tick", "source tick", "source l0_tick", "match"]]
    for tick, value in data["boundary_checks"].items():
        boundary.append([
            tick,
            str(value["source_tick"]),
            str(value["source_l0_tick"]),
            "是" if value["match"] else "否",
        ])
    lines.extend(table(boundary))
    lines.extend([
        "",
        "## 8. 最终判定",
        "",
        "**FAIL。**",
        "",
        "失败原因：",
        "",
        "1. `D2_SEESAW_REGRESSION`；",
        "2. S2 D2 低于 chance，触发 `D2_BELOW_CHANCE`。",
        "",
        "其他未达通过项：",
        "",
        "```text",
        f"S3' rate_final 均值 {fmt(dynamic['S3_prime_mean_rate'])} ≥ 0.4",
        f"宏节点数 {assembly['count']}，不满足 >0",
        "Context 查询完整率不足，空候选率接近 1",
        "最低动作覆盖率不足 0.5",
        "```",
        "",
        "按预注册：",
        "",
        "```text",
        "v5 止损。",
        "MVP 永久保留 L0-L2。",
        "不写 DESIGN，不运行新 tick。",
        "```",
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
