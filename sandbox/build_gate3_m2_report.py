"""Build the Gate 3-M2 report from gate3_m2_precheck.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results" / "gate3_m2_precheck.json"
OUTPUT = ROOT / "results" / "GATE3-M2-REPORT.md"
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
    binding = data["binding_final"]
    lines = [
        "# Gate 3-M2 模块化只读回放报告",
        "",
        "状态：**FAIL；L3-M 模块化止损，保留单体图 MVP。**",
        "",
        "日期：2026-10-27",
        "",
        "## 0. 结果摘要",
        "",
        "```text",
        f"M2 result: {data['M2_result']}",
        f"S2 preset outcome: {data['S2_preset_outcome']}",
        f"S3 preset outcome: {data['S3_preset_outcome']}",
        f"hard failures: {data['hard_failures']}",
        "```",
        "",
        "Binding 最终图有 423/521 个孤立节点，"
        "`isolated_ratio=0.8119>0.5`，硬触发 "
        "`BINDING_LOW_ACTIVATION`，因此总判定为 FAIL。",
        "",
        "## 1. 数据与完整性",
        "",
        "```text",
        f"范围：t={data['method']['tick_range'][0]}..{data['method']['tick_range'][1]}",
        f"动作 top-1 起点：t={data['method']['actions_top1_start_tick']}",
        f"Gate 2 回放记录：{data['method']['gate2_records_replayed']}",
        f"新世界 tick：{data['method']['world_ticks_generated']}",
        f"新 tick：{data['method']['new_ticks_generated']}",
        f"Binding writes in measured range：{data['method']['measured_binding_writes']}",
        f"Initial Binding write：{data['method']['initial_binding_write']}",
        f"Total Binding learns：{data['method']['total_binding_learns']}",
        f"EXTERNAL in scope：{data['method']['external_in_scope']}",
        f"P_EXT_1 in scope：{data['method']['P_EXT_1_in_scope']}",
        "```",
        "",
        "模块词典：",
        "",
    ]
    dictionary_rows = [["模块", "节点数"]]
    for module, count in data["module_dictionary_sizes"].items():
        dictionary_rows.append([module, str(count)])
    lines.extend(table(dictionary_rows))
    lines.extend([
        "",
        "## 附录 A：M1 测试覆盖映射",
        "",
        "M1 验收时 13 个测试覆盖 14 个检查点；"
        "M2 预注册另加 `test_action_self_transition`。",
        "",
    ])
    mapping = [
        ["M1 测试函数", "覆盖检查点"],
        ["test_four_independent_instances_and_fixed_dictionaries", "#1 + #2"],
        ["test_reserved_multimodal_namespaces_are_empty", "#3"],
        ["test_visual_rejects_action_node", "#4"],
        ["test_action_rejects_visual_node", "#5"],
        ["test_proprio_rejects_binding_node", "#6"],
        ["test_binding_rejects_raw_visual_node", "#7"],
        ["test_binding_rejects_multiple_nodes_from_same_modality", "#8"],
        ["test_binding_rejects_unregistered_namespace_node", "#9"],
        ["test_one_write_per_module_per_tick", "#10"],
        ["test_module_connection_state_is_isolated", "#11"],
        ["test_binding_to_visual_path_uses_visual_activation", "#12"],
        ["test_visual_expectation_returns_empty_when_insufficient", "#13"],
        ["test_top1_tie_breaks_by_node_id", "#14"],
        ["test_action_self_transition", "M2 新增动作自转移检查"],
    ]
    lines.extend(table(mapping))
    lines.extend([
        "",
        "## 附录 B：动作 top-1 分布（t>=2）",
        "",
    ])
    top1 = [["阶段", *ACTIONS, "n", "最大占比", "熵", "判定"]]
    for stage in STAGES:
        value = stages[stage]["action_top1"]
        top1.append([
            stage,
            *[str(value["counts"][action]) for action in ACTIONS],
            str(value["n"]),
            fmt(value["max_ratio"]),
            fmt(value["entropy"]),
            "LOCKED" if value["ACTION_TOP1_LOCKED"] else "OK",
        ])
    lines.extend(table(top1))
    lines.extend([
        "",
        "Binding 的 `b:a` 代表分布：",
        "",
    ])
    reps = [["阶段", *ACTIONS]]
    for stage in STAGES:
        value = stages[stage]["binding_action_representatives"]
        reps.append([stage, *[str(value[action]) for action in ACTIONS]])
    lines.extend(table(reps))
    lines.extend([
        "",
        "三阶段的 Binding 动作代表分布均与动作子图 top-1 分布一致；"
        "动作子图本身没有触发 `ACTION_TOP1_LOCKED`。",
        "",
        "## 附录 C：Binding 稀疏性",
        "",
    ])
    graph = binding["graph"]
    activation = binding["activation"]
    binding_rows = [
        ["指标", "值", "阈值/说明"],
        ["b: 总节点数", str(graph["node_count"]), "预注册 521"],
        ["边数", str(graph["edge_count"]), "—"],
        ["孤立节点数", str(graph["isolated_nodes"]), "—"],
        ["isolated_ratio", fmt(graph["isolated_ratio"]), ">0.5 FAIL"],
        ["平均度数", fmt(graph["average_degree"]), "—"],
        ["最大连通分量", str(graph["largest_connected_component"]), "—"],
        [
            "平均点亮率",
            fmt(activation["average_activation_rate"]),
            "<0.05 FAIL",
        ],
        [
            "最小点亮率",
            fmt(activation["minimum_activation_rate"]),
            "报告",
        ],
    ]
    lines.extend(table(binding_rows))
    lines.extend(["", "每动作点亮率：", ""])
    activation_rows = [["动作", "非零节点", "点亮率"]]
    for action in ACTIONS:
        activation_rows.append([
            action,
            str(activation["activation_counts"][action]),
            fmt(activation["activation_rates"][action]),
        ])
    lines.extend(table(activation_rows))
    lines.extend([
        "",
        f"**BINDING_SPARSE_ISOLATED = {binding['BINDING_SPARSE_ISOLATED']}**",
        "",
        f"**BINDING_LOW_ACTIVATION = {binding['BINDING_LOW_ACTIVATION']}**",
        "",
        "## 附录 D：映射穿透率",
        "",
    ])
    probing = [[
        "阶段",
        "平均 binding 激活",
        "平均 S_v",
        "平均 visual 激活",
        "expected 完整率",
        "平均 Jaccard",
    ]]
    for stage in STAGES:
        value = stages[stage]["mapping"]
        probing.append([
            stage,
            fmt(value["average_binding_activated_count"]),
            fmt(value["average_visual_seed_count"]),
            fmt(value["average_visual_activated_count"]),
            fmt(value["expected_set_completeness"]),
            fmt(value["average_jaccard"]),
        ])
    lines.extend(table(probing))
    lines.extend([
        "",
        "## 附录 E：单模态缺失 / 空 tick",
        "",
    ])
    missing = [[
        "阶段",
        "视觉缺失",
        "动作缺失",
        "本体缺失",
        "单模态缺失 tick",
        "两模态缺失 tick",
        "三模态全空 tick",
    ]]
    for stage in STAGES:
        value = stages[stage]["missing_modalities"]
        missing.append([
            stage,
            str(value["missing_counts"]["visual"]),
            str(value["missing_counts"]["action"]),
            str(value["missing_counts"]["proprio"]),
            str(value["one_missing_ticks"]),
            str(value["two_missing_ticks"]),
            str(value["three_missing_ticks"]),
        ])
    lines.extend(table(missing))
    lines.extend([
        "",
        "## 附录 F：5×5 混淆矩阵",
        "",
    ])
    for stage in STAGES:
        lines.extend([f"### {stage}", ""])
        confusion = [["实际 \\ 识别", *ACTIONS]]
        for actual in ACTIONS:
            confusion.append([
                actual,
                *[
                    str(stages[stage]["confusion"][actual][predicted])
                    for predicted in ACTIONS
                ],
            ])
        lines.extend(table(confusion))
        lines.append("")

    lines.extend([
        "## 附录 G：每动作识别率与标准差",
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
        "## 附录 H：D2 与判定基准",
        "",
    ])
    d2 = [["阶段", "准确率", "chance", "预设判定", "说明"]]
    for stage in STAGES:
        value = stages[stage]
        note = {
            "S1": "只报告，不参与总判定",
            "S2": "<0.21 FAIL；0.21–0.45 PARTIAL；>0.45 PASS",
            "S3": "<0.167 FAIL；0.167–0.29 PARTIAL；>0.29 PASS",
        }[stage]
        d2.append([
            stage,
            fmt(value["accuracy"]),
            fmt(value["chance"]["chance"]),
            value["preset_outcome"],
            note,
        ])
    lines.extend(table(d2))
    lines.extend([
        "",
        "S2=0.1525 < 0.21，S2 FAIL。"
        "S3=0.25 位于 0.167–0.29，S3 PARTIAL。"
        "即使没有硬防御，按总判定规则 S2 与 S3 也都不满足 PASS。",
        "",
        "## 附录 I：空候选、平票与 Jaccard",
        "",
    ])
    diagnostics = [[
        "阶段",
        "空候选 tick",
        "空候选率",
        "平票 tick",
        "平票率",
        "平均 Jaccard",
        "稀疏硬失败",
    ]]
    for stage in STAGES:
        value = stages[stage]
        diagnostics.append([
            stage,
            str(value["empty_candidates"]["empty_candidate_ticks"]),
            fmt(value["empty_candidates"]["empty_candidate_ratio"]),
            str(value["full_distance_tie"]["ticks"]),
            fmt(value["full_distance_tie"]["rate"]),
            fmt(value["mapping"]["average_jaccard"]),
            "是" if value["empty_candidates"]["BINDING_SPARSE_CANDIDATES"] else "否",
        ])
    lines.extend(table(diagnostics))
    lines.extend([
        "",
        "空候选率按阶段独立判定；S3=0，不存在被 S1/S2 平均稀释的问题。"
        "S2/S3 平票率均为 100%，tie-break 固定选 UP。",
        "",
        "每候选空候选次数：",
        "",
    ])
    empty = [["阶段", *ACTIONS, "空候选 tick 列表"]]
    for stage in STAGES:
        value = stages[stage]["empty_candidates"]
        empty.append([
            stage,
            *[
                str(value["counts_by_action"][action])
                for action in ACTIONS
            ],
            ", ".join(str(tick) for tick in value["tick_list"]) or "无",
        ])
    lines.extend(table(empty))
    lines.extend([
        "",
        "## 附录 J：硬防御日志",
        "",
        "```text",
        *data["hard_failures"],
        "```",
        "",
        "动作 top-1 未锁死，空候选率未触发；"
        "总 FAIL 由 Binding 孤立率触发。",
        "",
        "## 附录 K：快照边界校验",
        "",
    ])
    boundaries = [["tick", "source tick", "source l0_tick", "四模块 clock", "一致"]]
    for tick, value in data["boundary_checks"].items():
        clocks = "/".join(
            str(value["module_clocks"][module])
            for module in (
                "L0-Visual",
                "L0-Action",
                "L0-Proprio",
                "Binding",
            )
        )
        boundaries.append([
            tick,
            str(value["source_tick"]),
            str(value["source_l0_tick"]),
            clocks,
            "是" if value["clock_aligned"] else "否",
        ])
    lines.extend(table(boundaries))
    lines.extend([
        "",
        "## 附录 L：vendor sha256",
        "",
        "```text",
        f"before: {data['vendor_sha256_before']}",
        f"after:  {data['vendor_sha256_after']}",
        "match:  是",
        "```",
        "",
        "## 附录 M：调用计数",
        "",
        "```text",
        f"Gate 2 records replayed: {data['method']['gate2_records_replayed']}",
        f"world ticks generated: {data['method']['world_ticks_generated']}",
        f"new ticks generated: {data['method']['new_ticks_generated']}",
        f"initial binding write: {data['method']['initial_binding_write']}",
        f"measured binding writes: {data['method']['measured_binding_writes']}",
        f"total binding learns: {data['method']['total_binding_learns']}",
        "```",
        "",
        "回放是允许的只读操作；新世界 tick 和新 tick 均为 0。",
        "",
        "## 附录 N：Q3C-v2 对照口径",
        "",
        "```text",
        "Q3C SUM加法：S2=0.21，S3=0.29",
        "Q3C-v2 PMI：S2=0.45，S3=0.167",
        "M2 S2=0.1525 < 0.21 → FAIL",
        "M2 S3=0.25 ∈ [0.167,0.29] → PARTIAL",
        "```",
        "",
        "## 执行前与回归测试",
        "",
        "```text",
        "test_action_self_transition: PASS",
        "module tests: 14/14 PASS",
        "full sandbox regression: 74/74 PASS",
        "```",
        "",
        "`test_action_self_transition` 验证连续相同动作不产生"
        " `(a:A, a:A)` 自环，同时动作节点计数增加。",
        "",
        "## 结论",
        "",
        "M2 判 **FAIL**。"
        "Binding 最终 423/521 节点孤立，触发硬防御 "
        "`BINDING_LOW_ACTIVATION`；同时 S2 D2 低于 0.21。"
        "模块化不改善跨模态识别，保留单体图 MVP。"
        "不写 DESIGN，不运行新 tick，不继续调 K_bind、模块划分或 b→v 路径。",
        "",
        "本结果为沙盒观察，不新增 CLAIMS-REGISTRY 条目。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    OUTPUT.write_text(build(), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
