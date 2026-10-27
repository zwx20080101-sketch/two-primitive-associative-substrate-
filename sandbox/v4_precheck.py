"""V4-PRE read-only replay over Gate 2."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.gate3b_q2 import FastActivation
from sandbox.l0_handle import L0Handle
from sandbox.l1_world import ACTIONS, all_nodes, p_pos, seed_action
from sandbox.synapse_net_v4 import SynapseNetV4, V4Error

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
OUTPUT = ROOT / "results" / "v4_precheck_v2.json"
VENDOR_V3 = ROOT / "vendor" / "synapse_net_v3.py"
VENDOR_V3_HASH = "085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f"

STAGES = ("S1", "S2", "S3")
STAGE_RANGES = {
    "S1": (1, 200),
    "S2": (201, 600),
    "S3": (601, 900),
}
HASH_TICKS = (1, 200, 600, 900)
MEMORY_LIMIT_BYTES = int(27.6 * 1024 * 1024)
EMPTY_DISTANCE = 999


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stage_for_tick(tick: int) -> str:
    for stage, (low, high) in STAGE_RANGES.items():
        if low <= tick <= high:
            return stage
    raise ValueError(tick)


def _namespace_nodes(nodes: list[str]) -> list[str]:
    result = []
    for node in nodes:
        if node == "P_EXT_1":
            continue
        if node.startswith("V_"):
            result.append(f"v:{node}")
        elif node.startswith("A_"):
            result.append(f"a:{node[2:]}")
        elif node.startswith("P_"):
            result.append(f"p:{node}")
        else:
            raise ValueError(f"unknown raw node: {node}")
    return result


def _percentile(values: list[int], percentile: int) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return ordered[index]


def _distribution(values: list[int]) -> dict:
    return {
        "n": len(values),
        "min": min(values) if values else 0,
        "p50": _percentile(values, 50),
        "p90": _percentile(values, 90),
        "p99": _percentile(values, 99),
        "max": max(values) if values else 0,
        "mean": round(sum(values) / len(values), 6) if values else 0.0,
    }


def _bucket_distribution(values: list[int]) -> dict:
    counts = {"1": 0, "2": 0, "3-12": 0, ">12": 0}
    for value in values:
        if value == 1:
            counts["1"] += 1
        elif value == 2:
            counts["2"] += 1
        elif value <= 12:
            counts["3-12"] += 1
        else:
            counts[">12"] += 1
    total = len(values)
    return {
        "counts": counts,
        "ratios": {
            key: round(value / total, 6) if total else 0.0
            for key, value in counts.items()
        },
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def _chance_stats(actions: list[str]) -> dict:
    counts = Counter(actions)
    n = len(actions)
    chance = max(counts.values()) / n
    sigma = math.sqrt(chance * (1.0 - chance) / n)
    return {
        "n": n,
        "counts": {action: counts[action] for action in ACTIONS},
        "chance": round(chance, 6),
        "sd": round(sigma, 6),
    }


def _collect_v3_salience(records: list[dict]) -> tuple[list[dict], dict, int]:
    handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
    fast = FastActivation()
    for node in all_nodes():
        handle.learn([node], t=0)
        fast.learn([node])
    initial = records[0]
    handle.learn(initial["window_nodes"], t=initial["l0_tick"])
    fast.learn(initial["window_nodes"])

    activation_rows = []
    boundary_checks = {}
    for tick in range(1, 901):
        record = records[tick]
        previous = records[tick - 1]
        if handle.get_clock() != float(tick):
            raise RuntimeError(f"v3 clock mismatch at t={tick}")
        seed = seed_action(tuple(previous["pos"]), previous["action"])
        activation = fast.activate(seed)
        namespaced = {
            converted: float(activation.get(raw, 0.0))
            for raw in record["window_nodes"]
            if raw != "P_EXT_1"
            for converted in _namespace_nodes([raw])
        }
        activation_rows.append({
            "tick": tick,
            "activations": namespaced,
        })
        if tick in HASH_TICKS:
            snapshot = handle.state_snapshot()
            observed = l0_state_hash(snapshot)
            expected = previous["l0_state_hash"]
            boundary_checks[str(tick)] = {
                "source_tick": tick - 1,
                "source_l0_tick": previous["l0_tick"],
                "observed_v3_hash": observed,
                "gate2_hash": expected,
                "match": observed == expected,
            }
        handle.learn(record["window_nodes"], t=record["l0_tick"])
        fast.learn(record["window_nodes"])

    return (
        activation_rows,
        boundary_checks,
        handle.state_snapshot()["connections"].__len__(),
    )


def _run_v4_replay(
    records: list[dict],
    activation_rows: list[dict],
) -> tuple[SynapseNetV4, list[dict], dict]:
    net = SynapseNetV4()
    rows = []
    query_totals = {"S1": 0.0, "S2": 0.0, "S3": 0.0}
    query_counts = {"S1": 0, "S2": 0, "S3": 0}
    query_max_ns = 0

    for activation_row in activation_rows:
        tick = activation_row["tick"]
        record = records[tick]
        previous = records[tick - 1]
        stage = _stage_for_tick(tick)
        p_node = f"p:{p_pos(*previous['pos'])}"
        actual = {
            f"v:{node}"
            for node in record["visual"]
        }

        candidates = []
        distances = {}
        empty_actions = []
        for action in ACTIONS:
            start_ns = time.perf_counter_ns()
            query = net.query_context(
                p_node,
                f"a:{action}",
                len(actual),
            )
            elapsed_ns = time.perf_counter_ns() - start_ns
            query_totals[stage] += elapsed_ns / 1_000_000
            query_counts[stage] += 1
            query_max_ns = max(query_max_ns, elapsed_ns)
            expected = set(query.expected)
            distance = (
                EMPTY_DISTANCE
                if query.empty_candidate
                else len(expected - actual) + len(actual - expected)
            )
            distances[action] = distance
            if query.empty_candidate:
                empty_actions.append(action)
            candidates.append({
                "action": action,
                "context_nodes": list(query.context_nodes),
                "covered": query.matched_record_count > 0,
                "matched_context_records": query.matched_record_count,
                "expected": sorted(expected),
                "expected_size": len(expected),
                "expected_complete": len(expected) == len(actual),
                "jaccard": round(_jaccard(expected, actual), 6),
                "distance": distance,
                "empty_candidate": query.empty_candidate,
                "query_ms": elapsed_ns / 1_000_000,
            })

        predicted = min(ACTIONS, key=lambda action: distances[action])
        raw_nodes = _namespace_nodes(record["window_nodes"])
        gate = net.learn_event(
            raw_nodes,
            activation_row["activations"],
            tick,
            context_anchors=(
                f"p:{p_pos(*record['pos'])}",
                f"a:{record['action']}",
            ),
        )
        rows.append({
            "tick": tick,
            "stage": stage,
            "raw_count": gate.raw_count,
            "g1_count": len(gate.g1_nodes),
            "g2_count": len(gate.g2_nodes),
            "g1_nodes": list(gate.g1_nodes),
            "g2_nodes": list(gate.g2_nodes),
            "skipped": gate.skipped,
            "g1_removed": gate.g1_removed,
            "g2_suppressed": gate.g2_suppressed,
            "tiebreak_triggered": gate.tiebreak_triggered,
            "tiebreak_suppressed": gate.tiebreak_suppressed,
            "candidate_pairs": gate.candidate_pairs,
            "rf_allowed_pairs": gate.rf_allowed_pairs,
            "rf_rejected_pairs": gate.rf_rejected_pairs,
            "rf_asymmetric_rejected_pairs": gate.rf_asymmetric_rejected_pairs,
            "crossmodal_rejected_pairs": gate.crossmodal_rejected_pairs,
            "context_created": gate.context_created,
            "context_repeated": gate.context_repeated,
            "context_skipped_small": gate.context_skipped_small,
            "context_sizes": list(gate.context_sizes),
            "actual_action": record["action"],
            "actual_visual": sorted(actual),
            "candidates": candidates,
            "candidate_distance": distances,
            "empty_candidates": empty_actions,
            "predicted_action": predicted,
        })

    timing = {
        "query_totals_ms": {
            stage: round(value, 6)
            for stage, value in query_totals.items()
        },
        "query_counts": query_counts,
        "average_query_ms": round(
            sum(query_totals.values()) / sum(query_counts.values()),
            6,
        ),
        "maximum_query_ms": round(query_max_ns / 1_000_000, 6),
    }
    return net, rows, timing


def _stage_summary(rows: list[dict], stage: str) -> dict:
    stage_rows = [row for row in rows if row["stage"] == stage]
    actual_actions = [row["actual_action"] for row in stage_rows]
    chance = _chance_stats(actual_actions)
    confusion = {
        action: Counter()
        for action in ACTIONS
    }
    for row in stage_rows:
        confusion[row["actual_action"]][row["predicted_action"]] += 1
    correct = sum(confusion[action][action] for action in ACTIONS)
    accuracy = correct / len(stage_rows)

    rates = []
    per_action_rate = {}
    for action in ACTIONS:
        denominator = chance["counts"][action]
        rate = confusion[action][action] / denominator
        rates.append(rate)
        per_action_rate[action] = round(rate, 6)
    mean_rate = sum(rates) / len(rates)
    rate_std = math.sqrt(
        sum((rate - mean_rate) ** 2 for rate in rates) / len(rates)
    )

    candidates = [
        candidate
        for row in stage_rows
        for candidate in row["candidates"]
    ]
    coverage_by_action = {
        action: sum(
            next(
                candidate["covered"]
                for candidate in row["candidates"]
                if candidate["action"] == action
            )
            for row in stage_rows
        ) / len(stage_rows)
        for action in ACTIONS
    }
    empty_tick_list = [
        row["tick"] for row in stage_rows
        if row["empty_candidates"]
    ]
    complete_rate = sum(
        candidate["expected_complete"]
        for candidate in candidates
    ) / len(candidates)
    mean_jaccard = sum(
        candidate["jaccard"]
        for candidate in candidates
    ) / len(candidates)

    full_tie = sum(
        len(set(row["candidate_distance"].values())) == 1
        for row in stage_rows
    )
    tie_width = Counter()
    for row in stage_rows:
        values = row["candidate_distance"]
        minimum = min(values.values())
        tie_width[sum(value == minimum for value in values.values())] += 1

    raw_counts = [row["raw_count"] for row in stage_rows]
    gated_counts = [row["g2_count"] for row in stage_rows]
    skip_rows = [row for row in stage_rows if row["skipped"]]
    raw_skip_sizes = Counter(row["raw_count"] for row in skip_rows)
    context_sizes = [
        size for row in stage_rows for size in row["context_sizes"]
    ]
    context_size_mean = (
        sum(context_sizes) / len(context_sizes)
        if context_sizes else 0.0
    )
    g1_total = sum(row["g1_count"] for row in stage_rows)
    g2_suppressed_total = sum(
        row["g2_suppressed"] for row in stage_rows
    )
    side_inhibition_rate = (
        g2_suppressed_total / g1_total if g1_total else 0.0
    )
    return {
        "n": len(stage_rows),
        "chance": chance,
        "correct": correct,
        "accuracy": round(accuracy, 6),
        "confusion": {
            actual: {
                predicted: confusion[actual][predicted]
                for predicted in ACTIONS
            }
            for actual in ACTIONS
        },
        "per_action_rate": per_action_rate,
        "rate_std": round(rate_std, 6),
        "raw_length_distribution": _bucket_distribution(raw_counts),
        "raw_length_percentiles": _distribution(raw_counts),
        "gated_length_distribution": _bucket_distribution(gated_counts),
        "gated_length_percentiles": _distribution(gated_counts),
        "gated_le_12_rate": round(
            sum(value <= 12 for value in gated_counts) / len(gated_counts),
            6,
        ),
        "skip": {
            "ticks": len(skip_rows),
            "ratio": round(len(skip_rows) / len(stage_rows), 6),
            "raw_size_counts": {
                str(size): raw_skip_sizes[size]
                for size in sorted(raw_skip_sizes)
            },
            "GATE1_OVER_SKIP": len(skip_rows) / len(stage_rows) > 0.3,
        },
        "gate_totals": {
            "g1_removed": sum(row["g1_removed"] for row in stage_rows),
            "g2_suppressed": sum(row["g2_suppressed"] for row in stage_rows),
            "tiebreak_ticks": sum(
                row["tiebreak_triggered"] for row in stage_rows
            ),
            "tiebreak_suppressed": sum(
                row["tiebreak_suppressed"] for row in stage_rows
            ),
            "candidate_pairs": sum(
                row["candidate_pairs"] for row in stage_rows
            ),
            "rf_allowed_pairs": sum(
                row["rf_allowed_pairs"] for row in stage_rows
            ),
            "rf_rejected_pairs": sum(
                row["rf_rejected_pairs"] for row in stage_rows
            ),
            "rf_asymmetric_rejected_pairs": sum(
                row["rf_asymmetric_rejected_pairs"]
                for row in stage_rows
            ),
            "crossmodal_rejected_pairs": sum(
                row["crossmodal_rejected_pairs"]
                for row in stage_rows
            ),
            "side_inhibition_rate": round(side_inhibition_rate, 6),
            "SIDE_INHIBITION_WARNING": side_inhibition_rate > 0.5,
            "SIDE_INHIBITION_OVER_STRICT": side_inhibition_rate > 0.7,
        },
        "context_size": {
            **_distribution(context_sizes),
            "CONTEXT_TOO_SMALL": context_size_mean < 4,
        },
        "query": {
            "coverage_rate_by_action": {
                action: round(value, 6)
                for action, value in coverage_by_action.items()
            },
            "minimum_action_coverage_rate": round(
                min(coverage_by_action.values()),
                6,
            ),
            "all_candidate_queries": len(candidates),
            "covered_queries": sum(
                candidate["covered"] for candidate in candidates
            ),
            "expected_set_completeness": round(complete_rate, 6),
            "average_jaccard": round(mean_jaccard, 6),
            "empty_candidate_ticks": len(empty_tick_list),
            "empty_candidate_ratio": round(
                len(empty_tick_list) / len(stage_rows),
                6,
            ),
            "empty_tick_list": empty_tick_list,
            "full_distance_tie_ticks": full_tie,
            "full_distance_tie_rate": round(
                full_tie / len(stage_rows),
                6,
            ),
            "tie_width_counts": {
                str(width): tie_width[width]
                for width in range(1, 6)
            },
        },
    }


def _memory_replay(
    records: list[dict],
    activation_rows: list[dict],
) -> dict:
    gc.collect()
    tracemalloc.start()
    net = SynapseNetV4()
    for activation_row in activation_rows:
        tick = activation_row["tick"]
        net.learn_event(
            _namespace_nodes(records[tick]["window_nodes"]),
            activation_row["activations"],
            tick,
            context_anchors=(
                f"p:{p_pos(*records[tick]['pos'])}",
                f"a:{records[tick]['action']}",
            ),
        )
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "current_bytes": current,
        "peak_bytes": peak,
        "current_mib": round(current / (1024 * 1024), 6),
        "peak_mib": round(peak / (1024 * 1024), 6),
        "limit_mib": 27.6,
        "within_limit": peak <= MEMORY_LIMIT_BYTES,
    }


def run() -> dict:
    vendor_before = _sha256(VENDOR_V3)
    if vendor_before != VENDOR_V3_HASH:
        raise RuntimeError(f"v3 hash mismatch before: {vendor_before}")

    data = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    records = data["records"]
    if len(records) != 1001:
        raise ValueError("unexpected Gate 2 record count")

    activation_rows, boundary_checks, v3_edges = _collect_v3_salience(records)
    net, rows, timing = _run_v4_replay(records, activation_rows)
    stage_results = {
        stage: _stage_summary(rows, stage)
        for stage in STAGES
    }
    memory = _memory_replay(records, activation_rows)
    cross_modal_edges = net.cross_modal_base_edge_count()

    s2_accuracy = stage_results["S2"]["accuracy"]
    s3_accuracy = stage_results["S3"]["accuracy"]
    d2_breakthrough = s2_accuracy > 0.45 or s3_accuracy > 0.167
    d2_not_below_chance = s2_accuracy > 0.260 and s3_accuracy > 0.250
    d2_seesaw = d2_breakthrough and not d2_not_below_chance

    rf_asymmetric = sum(
        stage_results[stage]["gate_totals"][
            "rf_asymmetric_rejected_pairs"
        ]
        for stage in STAGES
    )
    gated_le_12_rate = min(
        stage_results[stage]["gated_le_12_rate"]
        for stage in STAGES
    )
    minimum_coverage = min(
        stage_results[stage]["query"]["minimum_action_coverage_rate"]
        for stage in STAGES
    )
    max_skip = max(
        stage_results[stage]["skip"]["ratio"]
        for stage in STAGES
    )
    max_side_inhibition = max(
        stage_results[stage]["gate_totals"]["side_inhibition_rate"]
        for stage in STAGES
    )
    side_warning = max_side_inhibition > 0.5
    side_hard = max_side_inhibition > 0.7
    context_warning = any(
        stage_results[stage]["context_size"]["CONTEXT_TOO_SMALL"]
        for stage in STAGES
    )
    boundary_sizes = {
        "corner": net.rf_size("v:V_AGENT_0_0"),
        "edge": net.rf_size("v:V_AGENT_0_5"),
        "internal": net.rf_size("v:V_AGENT_5_5"),
    }

    hard_failures = []
    if not memory["within_limit"]:
        hard_failures.append("MEMORY_LIMIT")
    if gated_le_12_rate < 0.9:
        hard_failures.append("GATE1_GATED_OVER_12")
    if rf_asymmetric > 0:
        hard_failures.append("RF_ASYMMETRIC_REJECT")
    if timing["average_query_ms"] > 10.0:
        hard_failures.append("PERF_QUERY_TIMEOUT")
    if timing["query_totals_ms"]["S2"] > 20_000.0:
        hard_failures.append("PERF_QUERY_TOTAL_TIMEOUT")
    if boundary_sizes != {"corner": 16, "edge": 24, "internal": 36}:
        hard_failures.append("RF_BOUNDARY")
    if side_hard:
        hard_failures.append("SIDE_INHIBITION_OVER_STRICT")
    if not d2_not_below_chance:
        hard_failures.append("D2_BELOW_CHANCE")
    if d2_seesaw:
        hard_failures.append("D2_SEESAW_REGRESSION")

    all_requirements = (
        not hard_failures
        and gated_le_12_rate >= 0.9
        and minimum_coverage >= 0.5
        and d2_breakthrough
        and d2_not_below_chance
        and max_skip <= 0.3
        and not side_warning
        and not context_warning
    )
    if all_requirements:
        outcome = "PASS"
    elif hard_failures:
        outcome = "FAIL"
    else:
        outcome = "PARTIAL"

    vendor_after = _sha256(VENDOR_V3)
    if vendor_after != VENDOR_V3_HASH:
        raise RuntimeError(f"v3 hash mismatch after: {vendor_after}")

    return {
        "method": {
            "replay": "Gate 2 read-only",
            "version": "v2",
            "tick_range": [1, 900],
            "new_ticks_generated": 0,
            "v3_activation_used_as_salience": True,
            "v3_modified": False,
            "MIN_EVENT": net.min_event,
            "MAX_EVENT": net.max_event,
            "K_gate": net.k_gate,
            "MIN_CONTEXT": net.min_context,
            "MAX_CONTEXT_RECORDS": net.max_context_records,
            "context_anchor_exemption": True,
            "d2_uses_l0_context_only": True,
            "l0base_crossmodal_expected_zero": True,
        },
        "source": "sandbox/results/gate2_run.json",
        "gate2_baseline": data["gate2_baseline"],
        "vendor_v3_sha256_before": vendor_before,
        "vendor_v3_sha256_after": vendor_after,
        "boundary_checks": boundary_checks,
        "stage_results": stage_results,
        "gate_totals": {
            "raw_ticks": len(rows),
            "g1_removed": sum(r["g1_removed"] for r in rows),
            "g2_suppressed": sum(r["g2_suppressed"] for r in rows),
            "tiebreak_ticks": sum(r["tiebreak_triggered"] for r in rows),
            "tiebreak_suppressed": sum(r["tiebreak_suppressed"] for r in rows),
            "candidate_pairs": sum(r["candidate_pairs"] for r in rows),
            "rf_allowed_pairs": sum(r["rf_allowed_pairs"] for r in rows),
            "rf_rejected_pairs": sum(r["rf_rejected_pairs"] for r in rows),
            "rf_asymmetric_rejected_pairs": rf_asymmetric,
            "crossmodal_rejected_pairs": sum(
                r["crossmodal_rejected_pairs"] for r in rows
            ),
        },
        "v4_base": {
            "node_count": net.base_node_count(),
            "edge_count": net.base_edge_count(),
            "cross_modal_edge_count": cross_modal_edges,
            "cross_modal_zero_as_expected": cross_modal_edges == 0,
        },
        "v3_baseline": {
            "edge_count_after_t900": v3_edges,
        },
        "gate_noise_reduction": {
            "v4_to_v3_edge_ratio": round(
                net.base_edge_count() / v3_edges,
                6,
            ),
            "reduction_rate": round(
                1.0 - net.base_edge_count() / v3_edges,
                6,
            ),
            "gate_effective": (
                net.base_edge_count() / v3_edges < 0.5
            ),
            "gate_almost_ineffective": (
                net.base_edge_count() / v3_edges > 0.9
            ),
        },
        "context": {
            "record_count": net.context_record_count,
            "created_total": net.context_created_total,
            "repeated_total": net.context_repeated_total,
            "context_key_repeat_rate": round(
                net.context_key_repeat_rate(),
                6,
            ),
            "new_records_per_tick": round(
                net.context_created_total / len(rows),
                6,
            ),
            "skipped_small_total": net.context_skipped_small_total,
            "memory": memory,
        },
        "query": timing,
        "physical_guards": {
            "rf_boundary_sizes": boundary_sizes,
            "rf_asymmetric_rejected_pairs": rf_asymmetric,
            "average_query_ms": timing["average_query_ms"],
            "maximum_query_ms": timing["maximum_query_ms"],
            "s2_total_query_ms": timing["query_totals_ms"]["S2"],
            "tiebreak_ticks": sum(
                stage_results[stage]["gate_totals"]["tiebreak_ticks"]
                for stage in STAGES
            ),
            "tiebreak_verified": any(
                stage_results[stage]["gate_totals"]["tiebreak_ticks"] > 0
                for stage in STAGES
            ),
            "side_inhibition_rate": max_side_inhibition,
            "SIDE_INHIBITION_WARNING": side_warning,
            "SIDE_INHIBITION_OVER_STRICT": side_hard,
            "CONTEXT_TOO_SMALL": context_warning,
        },
        "D2": {
            "breakthrough_condition_A": d2_breakthrough,
            "not_below_chance_condition_B": d2_not_below_chance,
            "D2_SEESAW_REGRESSION": d2_seesaw,
        },
        "coverage": {
            "minimum_action_coverage_rate": minimum_coverage,
            "coverage_pass": minimum_coverage >= 0.5,
        },
        "skip": {
            "maximum_stage_ratio": max_skip,
            "GATE1_OVER_SKIP": max_skip > 0.3,
            "S1_STARVATION": stage_results["S1"]["skip"]["ratio"] > 0.3,
        },
        "warnings": {
            "SIDE_INHIBITION_WARNING": side_warning,
            "CONTEXT_TOO_SMALL": context_warning,
            "GATE1_OVER_SKIP": max_skip > 0.3,
            "S1_STARVATION": stage_results["S1"]["skip"]["ratio"] > 0.3,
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
            "vendor_v3_sha256_before",
            "vendor_v3_sha256_after",
            "gate_totals",
            "v4_base",
            "v3_baseline",
            "gate_noise_reduction",
            "context",
            "query",
            "physical_guards",
            "D2",
            "coverage",
            "skip",
            "hard_failures",
            "outcome",
        )
    }
    summary["stages"] = {
        stage: {
            "accuracy": result["stage_results"][stage]["accuracy"],
            "chance": result["stage_results"][stage]["chance"]["chance"],
            "gated_le_12_rate": result["stage_results"][stage][
                "gated_le_12_rate"
            ],
            "skip_ratio": result["stage_results"][stage]["skip"]["ratio"],
            "minimum_coverage": result["stage_results"][stage]["query"][
                "minimum_action_coverage_rate"
            ],
            "empty_candidate_ratio": result["stage_results"][stage]["query"][
                "empty_candidate_ratio"
            ],
            "tie_rate": result["stage_results"][stage]["query"][
                "full_distance_tie_rate"
            ],
        }
        for stage in STAGES
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
