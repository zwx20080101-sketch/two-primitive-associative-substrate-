"""Build the V5-PRE-v2 inverse-retrieval report."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results" / "v5_v2_precheck.json"
OUTPUT = ROOT / "results" / "V5-PRE-v2-REPORT.md"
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
    lines = [
        "# V5-PRE-v2 单动作反向检索报告",
        "",
        f"状态：**{data['outcome']}；v5-v2 止损，MVP 永久保留 L0-L2。**",
        "",
        "日期：2026-10-27",
        "",
        "## 0. 语义声明",
        "",
        "```text",
        "本报告测的是单动作反向检索，不是五动作前向识别。",
        "禁止将本结果与 Q3C-v2 的 D2 0.45/0.167 直接比较。",
        "ContextRecord 只记录真实发生过的 (P_t,A_t,V_t)。",
        "没有把所有候选动作注入 context。",
        "```",
        "",
        "## 1. 时间线与数据",
        "",
        "```text",
        "tick t 开始位置：P_t",
        "动作后视觉：V_t",
        "查询：写入前，用 (P_t,V_t) 检索 t=1..t-1",
        "写入：查询后写入 {P_t,A_t} ∪ G2_output ∪ 完整成员宏节点",
        "S1/S2/S3' 共用一个 ContextRecord 存储",
        "S3' 复用已有语料，不重新生成",
        f"S3' sha256: {data['method']['s3_sha256']}",
        "```",
        "",
        "S3' 语料：",
        "",
    ]
    corpus = data["s3_prime_metrics"]
    corpus_rows = [
        ["指标", "值"],
        ["tick", str(corpus["ticks"])],
        ["动作熵", fmt(corpus["action_entropy"])],
        ["位置覆盖", fmt(corpus["position_coverage"])],
        ["视觉事件类型", str(corpus["visual_event_types"])],
        ["最大重复动作", str(corpus["max_repeated_actions"])],
    ]
    lines.extend(table(corpus_rows))
    lines.extend([
        "",
        "## 2. 反向检索结果",
        "",
    ])
    retrieval_rows = [[
        "阶段",
        "n",
        "检索准确率",
        "chance",
        "5σ 门槛",
        "coverage",
        "NO_RETRIEVAL",
        "判定",
    ]]
    for stage in STAGES:
        value = stages[stage]
        retrieval_rows.append([
            stage,
            str(value["n"]),
            fmt(value["accuracy"]),
            fmt(value["chance"]["chance"]),
            fmt(value["threshold_5sigma"]),
            fmt(value["coverage"]),
            str(value["no_retrieval"]),
            value["outcome"],
        ])
    lines.extend(table(retrieval_rows))
    lines.extend([
        "",
        "S2 准确率 .370 恰等于 5σ 门槛 .370，按“严格大于”规则为 PARTIAL。"
        "S3' 准确率 .156667 低于 chance .263333，为 FAIL。",
        "",
        "## 3. Jaccard 与退化诊断",
        "",
    ])
    jac = [[
        "阶段",
        "成功检索数",
        "Jaccard mean",
        "p50",
        "p90",
        "max",
        "最高预测占比",
        "JACCARD_DEGENERATE",
    ]]
    for stage in STAGES:
        value = stages[stage]
        stat = value["jaccard"]
        jac.append([
            stage,
            str(stat["n"]),
            fmt(stat["mean"]),
            fmt(stat["p50"]),
            fmt(stat["p90"]),
            fmt(stat["max"]),
            fmt(value["maximum_prediction_ratio"]),
            "是" if value["JACCARD_DEGENERATE"] else "否",
        ])
    lines.extend(table(jac))
    lines.extend([
        "",
        "本次未触发 `JACCARD_DEGENERATE`。"
        "若出现输出高度集中，按预注册登记为检索型比较器的结构性局限。",
        "",
        "Tie-break：",
        "",
    ])
    tie = [["阶段", "tie-break tick"]]
    for stage in STAGES:
        tie.append([stage, str(stages[stage]["tie_break_ticks"])])
    lines.extend(table(tie))
    lines.extend([
        "",
        "## 4. 成功检索的条件混淆矩阵",
        "",
        "NO_RETRIEVAL 不计入以下 5×5 矩阵，但已计入总准确率分母并算错误。",
        "",
    ])
    for stage in STAGES:
        lines.extend([f"### {stage}", ""])
        matrix = [["实际 \\ 检索", *ACTIONS]]
        for actual in ACTIONS:
            matrix.append([
                actual,
                *[
                    str(stages[stage]["confusion_successful"][actual][retrieved])
                    for retrieved in ACTIONS
                ],
            ])
        lines.extend(table(matrix))
        lines.append("")
    lines.extend([
        "## 5. 每动作检索率",
        "",
    ])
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
        "## 6. Context、门控与宏节点",
        "",
    ])
    context_rows = [["阶段", "Context 均值", "p50", "p90", "max", "过小警告"]]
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
    assembly = data["assembly"]
    base = data["base"]
    lines.extend([
        "",
        "```text",
        f"L0-base 同模态边：{base['same_modality_edges']}",
        f"L0-base 跨模态边：{base['cross_modal_edges']}（设计预期 0）",
        f"宏节点数：{assembly['count']}",
        f"REMAKE_NO_ASSEMBLY：{assembly['REMAKE_NO_ASSEMBLY']}",
        f"曼哈顿超限：{assembly['manhattan_violations']}",
        f"BASE_EDGE_CAP_HIT：{base['base_edge_cap_hit']}",
        "```",
        "",
        "宏节点为 0 只触发软警告，不是硬失败。"
        "阈值已从 5 降到 3，但该正式数据仍无满足条件的视觉聚类。",
        "",
        "动态抑制：",
        "",
    ])
    rate = data["dynamic_rate"]
    rate_rows = [
        ["指标", "值"],
        ["斜率超限", str(rate["slope_violations"])],
        ["饱和 tick", str(rate["saturated_ticks"])],
        ["饱和率", fmt(rate["saturation_rate"])],
        ["饱和报警", str(rate["RATE_SLOPE_SATURATION_WARNING"])],
    ]
    lines.extend(table(rate_rows))
    lines.extend([
        "",
        "## 7. 资源与完整性",
        "",
        "```text",
        f"峰值内存：{data['memory']['peak_mib']} MiB / 27.6 MiB",
        f"平均检索：{fmt(data['retrieval']['average_ms'])} ms",
        f"最大检索：{fmt(data['retrieval']['maximum_ms'])} ms",
        f"S2 总检索：{fmt(data['retrieval']['totals_ms']['S2'])} ms",
        f"RF 不对称拒绝：{data['physical_guards']['rf_asymmetric_rejected_pairs']}",
        f"v3 before: {data['vendor_v3_sha256_before']}",
        f"v3 after:  {data['vendor_v3_sha256_after']}",
        "新 tick：0",
        "V5-v2 新增单测：8/8",
        "V5 原有单测：15/15",
        "合计：23/23",
        "```",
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
        "## 8. 最终判定",
        "",
        "**FAIL。**",
        "",
        f"硬失败：`{data['hard_failures']}`",
        "",
        "S2 检索率为 0.370，高于 chance 但恰等于 5σ 门槛，"
        "按规则只能 PARTIAL。S3' 检索率为 0.156667，"
        "低于 chance 0.263333，触发检索低于 chance 的硬失败。",
        "",
        "按预注册：",
        "",
        "```text",
        "v5-v2 止损。",
        "MVP 永久保留 L0-L2。",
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
