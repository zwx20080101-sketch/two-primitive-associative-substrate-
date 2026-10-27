"""Build the Gate 3′ Q3C-v2 report from the canonical JSON result."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results" / "gate3c_v2_precheck.json"
OUTPUT = ROOT / "results" / "GATE3C-V2-REPORT.md"
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")
STAGES = ("S1", "S2", "S3")


def fmt(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.6f}".rstrip("0").rstrip(".")


def matrix(header: str, rows: list[list[str]]) -> list[str]:
    lines = [header, "| " + " | ".join(rows[0]) + " |"]
    lines.append("| " + " | ".join("---" for _ in rows[0]) + " |")
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def build() -> str:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    combos = data["combination_results"]
    lines: list[str] = []

    lines.extend([
        "# Gate 3′ Q3C-v2 报告：归一化读侧预检",
        "",
        "状态：**失败；L3′ 止损，转 3c 封存。**",
        "",
        "日期：2026-10-27",
        "",
        "## 1. 结论",
        "",
        "```text",
        f"Q3C-v2-M1 passing combinations: {data['Q3C-v2-M1_passing_combinations']}",
        f"Q3C-v2-M2 passing combinations: {data['Q3C-v2-M2_passing_combinations']}",
        f"Q3C-v2-D1 passing combinations: {data['Q3C-v2-D1_passing_combinations']}",
        f"Q3C-v2 overall passing combinations: {data['Q3C-v2_passing_combinations']}",
        f"verdict: {data['verdict']}",
        "```",
        "",
        "没有任何 `(公式, W)` 组合同时通过 M1、M2、D1。",
        "",
        "## 2. 正式证据与口径",
        "",
        "- 正式 JSON：`sandbox/results/gate3c_v2_precheck.json`",
        "- 预注册：`sandbox/contract/v1.1-GATE3C-V2-PREREG.md`",
        "- 归一化算子：`sandbox/normalized_reader.py`",
        "- 回放器：`sandbox/gate3c_v2_precheck.py`",
        "- 输入：`sandbox/results/gate2_run.json`",
        "",
        "```text",
        "范围：t=1..900；t=901..1000 未计算",
        "读取：每 tick 开始快照（合同 R2）",
        "窗口：W=100 / 200 / ∞",
        "公式：tfidf_add / tfidf_mul / pmi_approx",
        "count(V)：当前窗口有效边的 count 加权 degree",
        "N_edges：当前窗口有效边的边数",
        "expected_set：仅保留正分视觉节点，取至多 N=|actual_t| 个",
        "空 expected_set：distance=999，不用零分节点填充",
        "J(∅,∅)=1；J(∅,A)=0",
        "动作平票：ACTIONS 顺序",
        "L0 modified：false",
        "activate called：false",
        "```",
        "",
        "快照哈希：",
        "",
    ])
    hash_rows = [["tick", "Gate 2 record", "match"]]
    for tick, check in data["snapshot_hash_checks"].items():
        hash_rows.append([
            tick,
            str(check["gate2_record_tick"]),
            "是" if check["match"] else "否",
        ])
    lines.extend(matrix("边界快照校验：", hash_rows))
    lines.extend([
        "",
        f"起始节点数：{data['node_count_baseline']}；"
        f"视觉节点数：{data['visual_node_counts_observed']}。",
        "",
        "## 3. 九组合总览",
        "",
    ])
    overview = [[
        "公式",
        "W",
        "S1",
        "S2",
        "S3",
        "S2>chance",
        "S3全平票",
        "S3 Jaccard",
        "M1",
        "M2",
        "D1",
        "稀疏警告",
        "总体",
    ]]
    for key, combo in combos.items():
        formula, window = key.split("__", 1)
        stage_stats = combo["D2_accuracy"]
        s3_sparse = combo["sparse_diagnostics"]["S3"]["sparse_warning"]
        overview.append([
            formula,
            window,
            fmt(stage_stats["S1"]["accuracy"]),
            fmt(stage_stats["S2"]["accuracy"]),
            fmt(stage_stats["S3"]["accuracy"]),
            "是" if combo["Q3C-v2-D1_pass"] else "否",
            fmt(combo["tie_stats"]["S3"]["all_five_distance_tie_rate"]),
            fmt(combo["jaccard_diagnostics"]["S3"]["mean_pairwise_jaccard"]),
            "PASS" if combo["Q3C-v2-M1_pass"] else "FAIL",
            "PASS" if combo["Q3C-v2-M2_pass"] else "FAIL",
            "PASS" if combo["Q3C-v2-D1_pass"] else "FAIL",
            "有" if s3_sparse else "无",
            "PASS" if combo["overall_pass"] else "FAIL",
        ])
    lines.extend(matrix("九组合判据：", overview))
    lines.extend([
        "",
        "解释：",
        "",
        "```text",
        "tfidf_add：无空集，但 S2 仍低于 chance，S3 全平票 88.7%–94.7%。",
        "tfidf_mul：S2=43.0%–44.5%（W100/W200）且 S3 平票归零，",
        "            但 S1/S3 远低于 5σ，且三阶段均有严重稀疏警告。",
        "pmi_approx：与乘法同一 support；S2=38.25%–45.0%，",
        "            S3 平票归零，但 S1/S3 远低于 5σ，稀疏警告同样存在。",
        "```",
        "",
        "M2 的“0% 全平票”不能单独解释为识别成功：大量候选为空后",
        "distance 被设为 999，不同空候选不再形成平票，但 S1/S3 准确率",
        "反而低于 chance 或远低于 5σ。",
        "",
    ])

    for key, combo in combos.items():
        formula, window = key.split("__", 1)
        lines.extend([
            f"## {formula} / {window}",
            "",
        ])
        lines.extend([
            "### D1 匹配矩阵",
            "",
        ])
        d1 = [["阶段"] + [f"τ{i}" for i in range(9)]]
        for stage in STAGES:
            d1.append([
                stage,
                *[
                    fmt(combo["D1_match_matrix"][stage][str(tau)])
                    for tau in range(9)
                ],
            ])
        lines.extend(matrix("", d1))
        lines.extend([
            "",
            "### D2 准确率与动态基线",
            "",
        ])
        d2 = [["阶段", "n", "chance", "sd", "5σ", "正确", "准确率", "结果"]]
        for stage in STAGES:
            stat = combo["D2_accuracy"][stage]
            d2.append([
                stage,
                str(stat["n"]),
                fmt(stat["chance"]),
                fmt(stat["sd"]),
                fmt(stat["threshold_5sigma"]),
                str(stat["correct"]),
                fmt(stat["accuracy"]),
                "PASS" if stat["pass"] else "FAIL",
            ])
        lines.extend(matrix("", d2))
        lines.extend([
            "",
            "### 5×5 混淆矩阵",
            "",
        ])
        for stage in STAGES:
            confusion = [["实际 \\ 识别", *ACTIONS]]
            for actual in ACTIONS:
                confusion.append([
                    actual,
                    *[
                        str(combo["confusion"][stage][actual].get(pred, 0))
                        for pred in ACTIONS
                    ],
                ])
            lines.extend([f"#### {stage}", ""])
            lines.extend(matrix("", confusion))
            lines.append("")
        lines.extend([
            "### 每动作识别率与标准差",
            "",
        ])
        rates = [["阶段", *ACTIONS, "标准差"]]
        for stage in STAGES:
            rates.append([
                stage,
                *[
                    fmt(combo["per_action_rate"][stage][action])
                    for action in ACTIONS
                ],
                fmt(combo["rate_std"][stage]),
            ])
        lines.extend(matrix("", rates))
        lines.extend([
            "",
            "### 平票、Jaccard 与空集诊断",
            "",
        ])
        diagnostics = [[
            "阶段",
            "全平票率",
            "平票宽度 1/2/3/4/5",
            "平均 Jaccard",
            "平均 expected 大小",
            "空集实例",
            "任何空集 tick",
            ">2 空候选 tick",
            "最大空候选",
            "稀疏警告",
        ]]
        for stage in STAGES:
            tie = combo["tie_stats"][stage]
            sparse = combo["sparse_diagnostics"][stage]
            jac = combo["jaccard_diagnostics"][stage]
            widths = tie["min_distance_tie_width_counts"]
            diagnostics.append([
                stage,
                fmt(tie["all_five_distance_tie_rate"]),
                "/".join(str(widths[str(i)]) for i in range(1, 6)),
                fmt(jac["mean_pairwise_jaccard"]),
                fmt(jac["mean_expected_set_size"]),
                str(sparse["total_empty_expected_instances"]),
                str(sparse["ticks_any_empty"]),
                str(sparse["ticks_empty_candidates_gt_2"]),
                str(sparse["max_empty_candidates_in_tick"]),
                "有" if sparse["sparse_warning"] else "无",
            ])
        lines.extend(matrix("", diagnostics))
        lines.extend([
            "",
            "最小距离平票时的预测分布：",
            "",
        ])
        tied_pred = [["阶段", *ACTIONS]]
        for stage in STAGES:
            values = combo["tie_stats"][stage][
                "predicted_on_min_distance_tie"
            ]
            tied_pred.append([
                stage,
                *[str(values[action]) for action in ACTIONS],
            ])
        lines.extend(matrix("", tied_pred))
        lines.extend([
            "",
            "空 expected_set 次数（按候选动作）：",
            "",
        ])
        empty_counts = [["阶段", *ACTIONS]]
        for stage in STAGES:
            values = combo["sparse_diagnostics"][stage][
                "empty_expected_counts_by_action"
            ]
            empty_counts.append([
                stage,
                *[str(values[action]) for action in ACTIONS],
            ])
        lines.extend(matrix("", empty_counts))
        lines.extend([
            "",
            "### S3 50-tick 识别率",
            "",
        ])
        ticks = [["区间", *combo["S3_50tick_accuracy"].keys()]]
        ticks.append([
            "准确率",
            *[
                fmt(value)
                for value in combo["S3_50tick_accuracy"].values()
            ],
        ])
        lines.extend(matrix("", ticks))
        lines.extend([
            "",
            f"**判据：M1={'PASS' if combo['Q3C-v2-M1_pass'] else 'FAIL'}；"
            f"M2={'PASS' if combo['Q3C-v2-M2_pass'] else 'FAIL'}；"
            f"D1={'PASS' if combo['Q3C-v2-D1_pass'] else 'FAIL'}；"
            f"overall={'PASS' if combo['overall_pass'] else 'FAIL'}。**",
            "",
            "---",
            "",
        ])

    lines.extend([
        "## 4. 结构性解释",
        "",
        "```text",
        "1. TF-IDF 加法没有修复全局高频主导：",
        "   S2 准确率 20.0%–21.0%，低于 chance 26.0%；",
        "   S3 全平票仍为 88.7%–94.7%。",
        "",
        "2. TF-IDF 乘法和 PMI 近似修复了 S2 反向预测：",
        "   S2 最高分别为 44.5%（tfidf_mul W100）与",
        "   45.0%（pmi_approx W100），均高于 chance 26.0%。",
        "",
        "3. 但这六个组合的 S3 全平票归零，主要伴随候选空集：",
        "   S3 有 113–262 tick 至少一个空候选；",
        "   14–136 tick 超过 2 个空候选，全部触发稀疏警告。",
        "   空候选 distance=999 消除了平票，却没有产生正确识别。",
        "",
        "4. 九组合全部未通过 M1：",
        "   S1 准确率 15.5%–21.0%，远低于 36.1%；",
        "   S3 准确率 12.0%–31.333%，远低于 37.5%。",
        "",
        "5. 因此，本次预注册的归一化公式族不能同时保留候选支持度、",
        "   跨阶段准确率和 S3 可区分性。L3′ 正式止损。",
        "```",
        "",
        "与 Q1/Q2/Q3C 的关系：",
        "",
        "```text",
        "Q1：L0 有条件映射。",
        "Q2：加入 A_c 后五候选大面积距离平票。",
        "Q3C：未归一化 SUM 被全局高频淹没。",
        "Q3C-v2：乘法/PMI 改善 S2 与平票，但没有达到 S1/S3 的 5σ，",
        "         且依赖大量空候选；加法仍反向预测。",
        "```",
        "",
        "结论：在本次预注册的二元共现 + 三个归一化公式 + 三个窗口范围内，",
        "没有任何组合同时通过 M1、M2、D1。按预注册转 3c 封存；",
        "不再继续调公式、W、候选集或 tie-break。",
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
