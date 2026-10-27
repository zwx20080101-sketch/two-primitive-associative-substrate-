"""V5-PRE-v2 inverse-retrieval replay."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.l1_world import ACTIONS, p_pos
from sandbox.synapse_net_v5_v2 import RetrievalResult, SynapseNetV5V2
from sandbox.v5_precheck import (
    _bucket_distribution,
    _build_stream,
    _chance_stats,
    _collect_gate_salience,
    _collect_s3_salience,
    _distribution,
    _namespace_nodes,
)

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
S3_PRIME_RECORD = ROOT / "results" / "s3_prime_corpus.json"
OUTPUT = ROOT / "results" / "v5_v2_precheck.json"
VENDOR_V3 = ROOT / "vendor" / "synapse_net_v3.py"
VENDOR_V3_HASH = "085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f"
S3_PRIME_HASH = "b2e82992ce4105883157e270c3cbf760f0c224586e401603d7c6e196555a18d8"

STAGES = ("S1", "S2", "S3'")
MEMORY_LIMIT_BYTES = int(27.6 * 1024 * 1024)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _float_distribution(values: list[float]) -> dict:
    if not values:
        return {
            "n": 0, "min": 0.0, "p50": 0.0, "p90": 0.0,
            "p99": 0.0, "max": 0.0, "mean": 0.0,
        }
    ordered = sorted(values)
    def pick(p: int) -> float:
        return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]
    return {
        "n": len(values),
        "min": round(min(values), 6),
        "p50": round(pick(50), 6),
        "p90": round(pick(90), 6),
        "p99": round(pick(99), 6),
        "max": round(max(values), 6),
        "mean": round(sum(values) / len(values), 6),
    }


def _replay(
    stream: list[dict],
    measure_retrieval: bool,
) -> tuple[SynapseNetV5V2, list[dict], dict]:
    net = SynapseNetV5V2()
    rows = []
    totals = {stage: 0.0 for stage in STAGES}
    counts = {stage: 0 for stage in STAGES}
    maximum_ms = 0.0

    for entry in stream:
        tick = entry["global_tick"]
        stage = entry["stage"]
        record = entry["record"]
        p_node = f"p:{p_pos(*entry['previous_pos'])}"
        actual = {f"v:{node}" for node in record["visual"]}

        if measure_retrieval:
            start = time.perf_counter_ns()
            retrieval = net.retrieve_action(
                p_node,
                actual,
                current_tick=tick,
            )
            elapsed_ms = (
                time.perf_counter_ns() - start
            ) / 1_000_000
            totals[stage] += elapsed_ms
            counts[stage] += 1
            maximum_ms = max(maximum_ms, elapsed_ms)
        else:
            retrieval = RetrievalResult(
                retrieved_action=None,
                jaccard=0.0,
                candidate_records=0,
                tie_break_triggered=False,
                selected_anchor=None,
                selected_context_key=None,
            )
            elapsed_ms = 0.0

        retrieved_action = (
            retrieval.retrieved_action[2:]
            if retrieval.retrieved_action is not None
            else None
        )
        gate = net.learn_event(
            _namespace_nodes(record["window_nodes"]),
            entry["activations"],
            tick,
            context_anchors=(
                p_node,
                f"a:{record['action']}",
            ),
        )
        rows.append({
            "tick": tick,
            "stage": stage,
            "p_node": p_node,
            "actual_action": record["action"],
            "to_namespace_event": [
                (
                    f"v:{node}" if node.startswith("V_")
                    else f"p:{node}" if node.startswith("P_")
                    else f"a:{node[2:]}" if node.startswith("A_")
                    else node
                )
                for node in record["window_nodes"]
                if node != "P_EXT_1"
            ],
            "actual_visual": sorted(actual),
            "retrieved_action": retrieved_action,
            "retrieval_jaccard": retrieval.jaccard,
            "candidate_records": retrieval.candidate_records,
            "tie_break_triggered": retrieval.tie_break_triggered,
            "selected_anchor": retrieval.selected_anchor,
            "selected_context_key": retrieval.selected_context_key,
            "retrieval_ms": elapsed_ms,
            "rate_raw": gate.rate_raw,
            "rate_final": gate.rate_final,
            "entropy_raw": gate.entropy_raw,
            "entropy_smooth": gate.entropy_smooth,
            "slope_saturated": gate.slope_saturated,
            "raw_count": gate.raw_count,
            "g1_count": len(gate.g1_nodes),
            "g2_count": len(gate.g2_nodes),
            "g2_suppressed": gate.g2_suppressed,
            "skipped": gate.skipped,
            "context_sizes": list(gate.context_sizes),
            "assembly_nodes_in_context": list(gate.assembly_nodes_in_context),
            "rf_asymmetric_rejected_pairs": gate.rf_asymmetric_rejected_pairs,
        })

    timing = {
        "totals_ms": {
            stage: round(totals[stage], 6)
            for stage in STAGES
        },
        "counts": counts,
        "average_ms": round(
            sum(totals.values()) / sum(counts.values()),
            6,
        ) if sum(counts.values()) else 0.0,
        "maximum_ms": round(maximum_ms, 6),
    }
    return net, rows, timing


def _stage_summary(rows: list[dict], stage: str) -> dict:
    values = [row for row in rows if row["stage"] == stage]
    actual_actions = [row["actual_action"] for row in values]
    chance = _chance_stats(actual_actions)
    correct = sum(
        row["retrieved_action"] == row["actual_action"]
        for row in values
    )
    accuracy = correct / len(values)
    successful = [
        row for row in values
        if row["retrieved_action"] is not None
    ]

    confusion = {
        actual: Counter()
        for actual in ACTIONS
    }
    for row in successful:
        confusion[row["actual_action"]][row["retrieved_action"]] += 1
    prediction_counts = Counter(
        row["retrieved_action"] for row in successful
    )
    max_prediction_ratio = (
        max(prediction_counts.values()) / len(successful)
        if successful else 0.0
    )

    per_action_rate = {}
    rates = []
    for action in ACTIONS:
        denominator = chance["counts"][action]
        rate = (
            confusion[action][action] / denominator
            if denominator else 0.0
        )
        rates.append(rate)
        per_action_rate[action] = round(rate, 6)
    mean_rate = sum(rates) / len(rates)
    rate_std = math.sqrt(
        sum((rate - mean_rate) ** 2 for rate in rates) / len(rates)
    )

    threshold = math.ceil(
        (
            chance["chance"]
            + 5 * math.sqrt(
                chance["chance"] * (1 - chance["chance"]) / len(values)
            )
        ) * 1000
    ) / 1000
    if stage == "S1":
        outcome = "REPORT_ONLY"
    elif accuracy <= chance["chance"]:
        outcome = "FAIL"
    elif accuracy <= threshold:
        outcome = "PARTIAL"
    else:
        outcome = "PASS"

    context_sizes = [
        size for row in values for size in row["context_sizes"]
    ]
    rate_finals = [row["rate_final"] for row in values]
    return {
        "n": len(values),
        "chance": chance,
        "threshold_5sigma": threshold,
        "correct": correct,
        "accuracy": round(accuracy, 6),
        "outcome": outcome,
        "coverage": round(len(successful) / len(values), 6),
        "no_retrieval": len(values) - len(successful),
        "tie_break_ticks": sum(
            row["tie_break_triggered"] for row in values
        ),
        "jaccard": _float_distribution([
            row["retrieval_jaccard"] for row in successful
        ]),
        "prediction_counts": {
            action: prediction_counts[action]
            for action in ACTIONS
        },
        "maximum_prediction_ratio": round(max_prediction_ratio, 6),
        "JACCARD_DEGENERATE": max_prediction_ratio > 0.9,
        "confusion_successful": {
            actual: {
                predicted: confusion[actual][predicted]
                for predicted in ACTIONS
            }
            for actual in ACTIONS
        },
        "per_action_rate": per_action_rate,
        "rate_std": round(rate_std, 6),
        "context": {
            **_distribution(context_sizes),
            "CONTEXT_TOO_SMALL": (
                (sum(context_sizes) / len(context_sizes)) < 4
                if context_sizes else True
            ),
        },
        "rate": {
            "raw_mean": round(
                sum(row["rate_raw"] for row in values) / len(values),
                6,
            ),
            "final_mean": round(sum(rate_finals) / len(rate_finals), 6),
            "saturated_ticks": sum(
                row["slope_saturated"] for row in values
            ),
        },
        "gate": {
            "raw_distribution": _bucket_distribution([
                row["raw_count"] for row in values
            ]),
            "gated_distribution": _bucket_distribution([
                row["g2_count"] for row in values
            ]),
            "gated_le_12_rate": round(
                sum(row["g2_count"] <= 12 for row in values) / len(values),
                6,
            ),
            "skip_ticks": sum(row["skipped"] for row in values),
        },
    }


def _memory_replay(stream: list[dict]) -> dict:
    gc.collect()
    tracemalloc.start()
    net, _rows, _timing = _replay(stream, measure_retrieval=False)
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "current_bytes": current,
        "peak_bytes": peak,
        "current_mib": round(current / (1024 * 1024), 6),
        "peak_mib": round(peak / (1024 * 1024), 6),
        "within_limit": peak <= MEMORY_LIMIT_BYTES,
    }


def run() -> dict:
    vendor_before = _sha256(VENDOR_V3)
    s3_hash = _sha256(S3_PRIME_RECORD)
    if vendor_before != VENDOR_V3_HASH:
        raise RuntimeError("v3 hash mismatch before")
    if s3_hash != S3_PRIME_HASH:
        raise RuntimeError("S3' corpus hash mismatch")

    gate2 = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    s3 = json.loads(S3_PRIME_RECORD.read_text(encoding="utf-8"))
    gate_records = gate2["records"][:601]
    gate_activations, boundaries = _collect_gate_salience(gate_records)
    s3_activations = _collect_s3_salience(s3["records"])
    stream = _build_stream(
        gate_records,
        gate_activations,
        s3["records"],
        s3_activations,
    )

    net, rows, timing = _replay(stream, measure_retrieval=True)
    stages = {
        stage: _stage_summary(rows, stage)
        for stage in STAGES
    }
    memory = _memory_replay(stream)

    slope_violations = sum(
        abs(rows[index]["rate_final"] - rows[index - 1]["rate_final"])
        > 0.05 + 1e-12
        for index in range(1, len(rows))
    )
    saturated_ticks = sum(row["slope_saturated"] for row in rows)
    saturation_rate = saturated_ticks / len(rows)
    same_modality_edges = net.same_modality_base_edge_count()
    cross_modal_edges = net.cross_modal_base_edge_count()
    manhattan_violations = net.assembly_manhattan_violations()
    assembly_count = len(net.assemblies)
    macro_zero_warning = assembly_count == 0
    boundary_sizes = {
        "corner": net.rf_size("v:V_AGENT_0_0"),
        "edge": net.rf_size("v:V_AGENT_0_5"),
        "internal": net.rf_size("v:V_AGENT_5_5"),
    }
    minimum_gated_rate = min(
        stages[stage]["gate"]["gated_le_12_rate"]
        for stage in STAGES
    )
    maximum_skip = max(
        stages[stage]["gate"]["skip_ticks"] / stages[stage]["n"]
        for stage in STAGES
    )

    hard_failures = []
    if not memory["within_limit"]:
        hard_failures.append("MEMORY_LIMIT")
    if slope_violations:
        hard_failures.append("RATE_SLOPE_VIOLATION")
    if manhattan_violations:
        hard_failures.append("ASSEMBLY_MANHATTAN_VIOLATION")
    if same_modality_edges == 0:
        hard_failures.append("L0BASE_SAME_MODALITY_EDGES_ZERO")
    if net.base_edge_cap_hit:
        hard_failures.append("BASE_EDGE_CAP_HIT")
    if net.rf_asymmetric_rejected_total:
        hard_failures.append("RF_ASYMMETRIC_REJECT")
    if boundary_sizes != {"corner": 16, "edge": 24, "internal": 36}:
        hard_failures.append("RF_BOUNDARY")
    if timing["average_ms"] > 10.0:
        hard_failures.append("RETRIEVAL_TIMEOUT")
    if timing["totals_ms"]["S2"] > 20_000.0:
        hard_failures.append("RETRIEVAL_S2_TIMEOUT")
    for stage in ("S2", "S3'"):
        if stages[stage]["outcome"] == "FAIL":
            hard_failures.append(f"RETRIEVAL_BELOW_CHANCE:{stage}")

    all_pass = (
        not hard_failures
        and stages["S2"]["outcome"] == "PASS"
        and stages["S3'"]["outcome"] == "PASS"
        and stages["S2"]["coverage"] >= 0.5
        and stages["S3'"]["coverage"] >= 0.5
        and stages["S3'"]["rate"]["final_mean"] < 0.4
        and not stages["S2"]["context"]["CONTEXT_TOO_SMALL"]
        and not stages["S3'"]["context"]["CONTEXT_TOO_SMALL"]
        and minimum_gated_rate >= 0.9
        and maximum_skip <= 0.3
    )
    any_partial = any(
        stages[stage]["outcome"] == "PARTIAL"
        for stage in ("S2", "S3'")
    )
    outcome = "PASS" if all_pass else ("FAIL" if hard_failures else "PARTIAL")

    vendor_after = _sha256(VENDOR_V3)
    if vendor_after != VENDOR_V3_HASH:
        raise RuntimeError("v3 hash mismatch after")

    return {
        "method": {
            "version": "v5-v2",
            "query_time": "tick t uses P_t and V_t",
            "history": "ticks 1..t-1",
            "query_before_write": True,
            "shared_context_store": True,
            "s3_reused": True,
            "s3_sha256": s3_hash,
            "new_ticks_generated": 0,
            "assembly_threshold": net.threshold_assembly,
        },
        "s3_prime_metrics": s3["metrics"],
        "vendor_v3_sha256_before": vendor_before,
        "vendor_v3_sha256_after": vendor_after,
        "boundary_checks": boundaries,
        "stage_results": stages,
        "retrieval": timing,
        "memory": memory,
        "dynamic_rate": {
            "slope_violations": slope_violations,
            "saturated_ticks": saturated_ticks,
            "saturation_rate": round(saturation_rate, 6),
            "RATE_SLOPE_SATURATION_WARNING": saturation_rate > 0.5,
        },
        "base": {
            "node_count": net.base_node_count(),
            "edge_count": net.base_edge_count(),
            "same_modality_edges": same_modality_edges,
            "cross_modal_edges": cross_modal_edges,
            "base_edge_cap_hit": net.base_edge_cap_hit,
        },
        "assembly": {
            "count": assembly_count,
            "cap": net.max_assembly_count,
            "cap_hit": net.assembly_cap_hit,
            "manhattan_violations": manhattan_violations,
            "REMAKE_NO_ASSEMBLY": macro_zero_warning,
        },
        "physical_guards": {
            "rf_boundary_sizes": {
                **boundary_sizes,
            },
            "rf_asymmetric_rejected_pairs": net.rf_asymmetric_rejected_total,
            "average_retrieval_ms": timing["average_ms"],
            "maximum_retrieval_ms": timing["maximum_ms"],
            "s2_total_retrieval_ms": timing["totals_ms"]["S2"],
        },
        "JACCARD_DEGENERATE": {
            stage: stages[stage]["JACCARD_DEGENERATE"]
            for stage in STAGES
        },
        "hard_failures": hard_failures,
        "outcome": outcome,
        "tick_records": rows,
    }


def main() -> None:
    result = run()
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        key: result[key]
        for key in (
            "method",
            "s3_prime_metrics",
            "vendor_v3_sha256_before",
            "vendor_v3_sha256_after",
            "retrieval",
            "memory",
            "dynamic_rate",
            "base",
            "assembly",
            "physical_guards",
            "JACCARD_DEGENERATE",
            "hard_failures",
            "outcome",
        )
    }
    summary["stages"] = {
        stage: {
            "accuracy": result["stage_results"][stage]["accuracy"],
            "chance": result["stage_results"][stage]["chance"]["chance"],
            "threshold_5sigma": result["stage_results"][stage][
                "threshold_5sigma"
            ],
            "outcome": result["stage_results"][stage]["outcome"],
            "coverage": result["stage_results"][stage]["coverage"],
            "no_retrieval": result["stage_results"][stage]["no_retrieval"],
            "jaccard": result["stage_results"][stage]["jaccard"],
            "context_mean": result["stage_results"][stage]["context"]["mean"],
        }
        for stage in STAGES
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
