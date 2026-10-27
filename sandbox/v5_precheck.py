"""V5-PRE replay over Gate 2 S1/S2 and independently generated S3'."""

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
from sandbox.l1_world import (
    ACTIONS,
    all_nodes,
    p_pos,
    proprio_nodes,
    seed_action,
    v_agent,
    v_cell_on,
)
from sandbox.synapse_net_v5 import SynapseNetV5, V4Error

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
S3_PRIME_RECORD = ROOT / "results" / "s3_prime_corpus.json"
OUTPUT = ROOT / "results" / "v5_precheck.json"
VENDOR_V3 = ROOT / "vendor" / "synapse_net_v3.py"
VENDOR_V3_HASH = "085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f"

STAGES = ("S1", "S2", "S3'")
HASH_TICKS = (1, 200, 600)
MEMORY_LIMIT_BYTES = int(27.6 * 1024 * 1024)
EMPTY_DISTANCE = 999


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
            raise ValueError(node)
    return result


def _percentile(values: list[int], percentile: int) -> int:
    if not values:
        return 0
    values = sorted(values)
    return values[max(0, math.ceil(percentile / 100 * len(values)) - 1)]


def _distribution(values: list[int]) -> dict:
    if not values:
        return {
            "n": 0, "min": 0, "p50": 0, "p90": 0,
            "p99": 0, "max": 0, "mean": 0.0,
        }
    return {
        "n": len(values),
        "min": min(values),
        "p50": _percentile(values, 50),
        "p90": _percentile(values, 90),
        "p99": _percentile(values, 99),
        "max": max(values),
        "mean": round(sum(values) / len(values), 6),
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


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _collect_gate_salience(records: list[dict]) -> tuple[list[dict], dict]:
    handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
    fast = FastActivation()
    for node in all_nodes():
        handle.learn([node], t=0)
        fast.learn([node])
    initial = records[0]
    handle.learn(initial["window_nodes"], t=initial["l0_tick"])
    fast.learn(initial["window_nodes"])

    rows = []
    boundary_checks = {}
    for tick in range(1, 601):
        record = records[tick]
        previous = records[tick - 1]
        if handle.get_clock() != float(tick):
            raise RuntimeError(f"v3 clock mismatch at t={tick}")
        seed = seed_action(tuple(previous["pos"]), previous["action"])
        activation = fast.activate(seed)
        rows.append({
            "tick": tick,
            "activations": {
                namespaced: float(activation.get(raw, 0.0))
                for raw in record["window_nodes"]
                if raw != "P_EXT_1"
                for namespaced in _namespace_nodes([raw])
            },
        })
        if tick in HASH_TICKS:
            snapshot = handle.state_snapshot()
            boundary_checks[str(tick)] = {
                "source_tick": tick - 1,
                "source_l0_tick": previous["l0_tick"],
                "observed_v3_hash": l0_state_hash(snapshot),
                "gate2_hash": previous["l0_state_hash"],
                "match": l0_state_hash(snapshot) == previous["l0_state_hash"],
            }
        handle.learn(record["window_nodes"], t=record["l0_tick"])
        fast.learn(record["window_nodes"])
    return rows, boundary_checks


def _collect_s3_salience(records: list[dict]) -> list[dict]:
    handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
    fast = FastActivation()
    for node in all_nodes():
        handle.learn([node], t=0)
        fast.learn([node])

    initial_visual = [v_agent(0, 0), v_cell_on(0, 0)]
    initial_proprio = proprio_nodes(
        (0, 0), None, "STAYED", False, False, True
    )
    initial_window = sorted({
        "A_STAY",
        *initial_visual,
        *initial_proprio,
    })
    handle.learn(initial_window, t=1)
    fast.learn(initial_window)

    rows = []
    previous_pos = (0, 0)
    previous_action = "STAY"
    for local_tick, record in enumerate(records, start=1):
        seed = seed_action(previous_pos, previous_action)
        activation = fast.activate(seed)
        rows.append({
            "tick": local_tick,
            "activations": {
                namespaced: float(activation.get(raw, 0.0))
                for raw in record["window_nodes"]
                if raw != "P_EXT_1"
                for namespaced in _namespace_nodes([raw])
            },
        })
        handle.learn(record["window_nodes"], t=local_tick + 1)
        fast.learn(record["window_nodes"])
        previous_pos = tuple(record["pos"])
        previous_action = record["action"]
    return rows


def _build_stream(
    gate_records: list[dict],
    gate_activations: list[dict],
    s3_records: list[dict],
    s3_activations: list[dict],
) -> list[dict]:
    stream = []
    for tick in range(1, 601):
        record = gate_records[tick]
        previous = gate_records[tick - 1]
        stream.append({
            "global_tick": tick,
            "stage": "S1" if tick <= 200 else "S2",
            "record": record,
            "previous_pos": tuple(previous["pos"]),
            "previous_action": previous["action"],
            "activations": gate_activations[tick - 1]["activations"],
        })
    initial = {
        "pos": [0, 0],
        "action": "STAY",
    }
    for index, record in enumerate(s3_records):
        previous = initial if index == 0 else s3_records[index - 1]
        stream.append({
            "global_tick": 601 + index,
            "stage": "S3'",
            "record": record,
            "previous_pos": tuple(previous["pos"]),
            "previous_action": previous["action"],
            "activations": s3_activations[index]["activations"],
        })
    return stream


def _replay(
    stream: list[dict],
    measure_queries: bool,
) -> tuple[SynapseNetV5, list[dict], dict]:
    net = SynapseNetV5()
    rows = []
    query_totals = {stage: 0.0 for stage in STAGES}
    query_counts = {stage: 0 for stage in STAGES}
    maximum_query_ms = 0.0

    for entry in stream:
        tick = entry["global_tick"]
        stage = entry["stage"]
        record = entry["record"]
        actual = {f"v:{node}" for node in record["visual"]}
        p_node = f"p:{p_pos(*entry['previous_pos'])}"
        candidates = []
        distances = {}
        empty_candidates = []
        for action in ACTIONS:
            if measure_queries:
                start = time.perf_counter_ns()
                query = net.query_context(
                    p_node,
                    f"a:{action}",
                    len(actual),
                )
                elapsed_ms = (
                    time.perf_counter_ns() - start
                ) / 1_000_000
                query_totals[stage] += elapsed_ms
                query_counts[stage] += 1
                maximum_query_ms = max(maximum_query_ms, elapsed_ms)
            else:
                query = net.query_context(
                    p_node,
                    f"a:{action}",
                    len(actual),
                )
                elapsed_ms = 0.0
            expected = set(query.expected)
            distance = (
                EMPTY_DISTANCE
                if query.empty_candidate
                else len(expected - actual) + len(actual - expected)
            )
            distances[action] = distance
            if query.empty_candidate:
                empty_candidates.append(action)
            candidates.append({
                "action": action,
                "context_nodes": list(query.context_nodes),
                "matched_context_records": query.matched_record_count,
                "covered": query.matched_record_count > 0,
                "expected": sorted(expected),
                "expected_size": len(expected),
                "expected_complete": len(expected) == len(actual),
                "jaccard": round(_jaccard(expected, actual), 6),
                "distance": distance,
                "empty_candidate": query.empty_candidate,
                "query_ms": elapsed_ms,
            })

        predicted = min(ACTIONS, key=lambda action: distances[action])
        gate = net.learn_event(
            _namespace_nodes(record["window_nodes"]),
            entry["activations"],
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
            "entropy_raw": gate.entropy_raw,
            "entropy_smooth": gate.entropy_smooth,
            "rate_raw": gate.rate_raw,
            "rate_final": gate.rate_final,
            "slope_saturated": gate.slope_saturated,
            "skipped": gate.skipped,
            "g1_removed": gate.g1_removed,
            "g2_suppressed": gate.g2_suppressed,
            "candidate_pairs": gate.candidate_pairs,
            "rf_allowed_pairs": gate.rf_allowed_pairs,
            "rf_rejected_pairs": gate.rf_rejected_pairs,
            "rf_asymmetric_rejected_pairs": gate.rf_asymmetric_rejected_pairs,
            "crossmodal_rejected_pairs": gate.crossmodal_rejected_pairs,
            "context_created": gate.context_created,
            "context_repeated": gate.context_repeated,
            "context_skipped_small": gate.context_skipped_small,
            "context_sizes": list(gate.context_sizes),
            "assembly_nodes_in_context": list(gate.assembly_nodes_in_context),
            "actual_action": record["action"],
            "actual_visual": sorted(actual),
            "candidates": candidates,
            "candidate_distance": distances,
            "empty_candidates": empty_candidates,
            "predicted_action": predicted,
        })

    timing = {
        "query_totals_ms": {
            stage: round(query_totals[stage], 6)
            for stage in STAGES
        },
        "query_counts": query_counts,
        "average_query_ms": round(
            sum(query_totals.values()) / sum(query_counts.values()),
            6,
        ) if sum(query_counts.values()) else 0.0,
        "maximum_query_ms": round(maximum_query_ms, 6),
    }
    return net, rows, timing


def _stage_summary(rows: list[dict], stage: str) -> dict:
    values = [row for row in rows if row["stage"] == stage]
    actions = [row["actual_action"] for row in values]
    chance = _chance_stats(actions)
    confusion = {action: Counter() for action in ACTIONS}
    for row in values:
        confusion[row["actual_action"]][row["predicted_action"]] += 1
    correct = sum(confusion[action][action] for action in ACTIONS)
    accuracy = correct / len(values)
    rates = []
    for action in ACTIONS:
        count = chance["counts"][action]
        rates.append(
            confusion[action][action] / count if count else 0.0
        )
    mean_rate = sum(rates) / len(rates)
    rate_std = math.sqrt(
        sum((rate - mean_rate) ** 2 for rate in rates) / len(rates)
    )

    candidates = [candidate for row in values for candidate in row["candidates"]]
    coverage = {
        action: sum(
            next(
                candidate["covered"]
                for candidate in row["candidates"]
                if candidate["action"] == action
            )
            for row in values
        ) / len(values)
        for action in ACTIONS
    }
    context_sizes = [
        size for row in values for size in row["context_sizes"]
    ]
    rate_finals = [row["rate_final"] for row in values]
    entropy_raw = [row["entropy_raw"] for row in values]
    entropy_smooth = [row["entropy_smooth"] for row in values]
    raw_counts = [row["raw_count"] for row in values]
    g2_counts = [row["g2_count"] for row in values]
    skip_rows = [row for row in values if row["skipped"]]
    return {
        "n": len(values),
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
        "per_action_rate": {
            action: round(rate, 6)
            for action, rate in zip(ACTIONS, rates)
        },
        "rate_std": round(rate_std, 6),
        "rate": {
            "raw_mean": round(
                sum(row["rate_raw"] for row in values) / len(values),
                6,
            ),
            "final_mean": round(
                sum(rate_finals) / len(rate_finals),
                6,
            ),
            "final_min": round(min(rate_finals), 6),
            "final_max": round(max(rate_finals), 6),
            "entropy_raw_mean": round(
                sum(entropy_raw) / len(entropy_raw),
                6,
            ),
            "entropy_smooth_mean": round(
                sum(entropy_smooth) / len(entropy_smooth),
                6,
            ),
            "saturated_ticks": sum(
                row["slope_saturated"] for row in values
            ),
            "saturation_rate": round(
                sum(row["slope_saturated"] for row in values) / len(values),
                6,
            ),
        },
        "gate": {
            "raw_distribution": _bucket_distribution(raw_counts),
            "gated_distribution": _bucket_distribution(g2_counts),
            "gated_percentiles": _distribution(g2_counts),
            "gated_le_12_rate": round(
                sum(value <= 12 for value in g2_counts) / len(values),
                6,
            ),
            "skip_ticks": len(skip_rows),
            "skip_ratio": round(len(skip_rows) / len(values), 6),
            "g2_suppressed": sum(
                row["g2_suppressed"] for row in values
            ),
            "tiebreak_ticks": 0,
            "assembly_context_ticks": sum(
                bool(row["assembly_nodes_in_context"]) for row in values
            ),
        },
        "context": {
            **_distribution(context_sizes),
            "CONTEXT_TOO_SMALL": (
                (sum(context_sizes) / len(context_sizes)) < 4
                if context_sizes else True
            ),
        },
        "query": {
            "coverage_rate_by_action": {
                action: round(rate, 6)
                for action, rate in coverage.items()
            },
            "minimum_action_coverage_rate": round(min(coverage.values()), 6),
            "expected_set_completeness": round(
                sum(c["expected_complete"] for c in candidates)
                / len(candidates),
                6,
            ),
            "average_jaccard": round(
                sum(c["jaccard"] for c in candidates) / len(candidates),
                6,
            ),
            "empty_candidate_ticks": sum(
                bool(row["empty_candidates"]) for row in values
            ),
            "empty_candidate_ratio": round(
                sum(bool(row["empty_candidates"]) for row in values)
                / len(values),
                6,
            ),
            "full_tie_ticks": sum(
                len(set(row["candidate_distance"].values())) == 1
                for row in values
            ),
            "full_tie_rate": round(
                sum(
                    len(set(row["candidate_distance"].values())) == 1
                    for row in values
                ) / len(values),
                6,
            ),
        },
    }


def _memory_replay(stream: list[dict]) -> dict:
    gc.collect()
    tracemalloc.start()
    net, _rows, _timing = _replay(stream, measure_queries=False)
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

    gate2 = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    s3 = json.loads(S3_PRIME_RECORD.read_text(encoding="utf-8"))
    gate_records = gate2["records"][:601]
    s3_records = s3["records"]
    if len(s3_records) != 300:
        raise RuntimeError("S3' corpus must have exactly 300 ticks")
    if not s3["attempts"][s3["attempt"] - 1]["valid"]:
        raise RuntimeError("S3' corpus generation failed")

    gate_activations, boundaries = _collect_gate_salience(gate_records)
    s3_activations = _collect_s3_salience(s3_records)
    stream = _build_stream(
        gate_records,
        gate_activations,
        s3_records,
        s3_activations,
    )
    net, rows, timing = _replay(stream, measure_queries=True)
    stage_results = {
        stage: _stage_summary(rows, stage)
        for stage in STAGES
    }
    memory = _memory_replay(stream)

    slope_violations = sum(
        abs(rows[index]["rate_final"] - rows[index - 1]["rate_final"])
        > 0.05 + 1e-12
        for index in range(1, len(rows))
    )
    total_saturated = sum(row["slope_saturated"] for row in rows)
    saturation_rate = total_saturated / len(rows)
    rate_deltas = [
        abs(rows[index]["rate_final"] - rows[index - 1]["rate_final"])
        for index in range(1, len(rows))
    ]
    s3_rate_mean = stage_results["S3'"]["rate"]["final_mean"]
    s3_chance = stage_results["S3'"]["chance"]["chance"]

    s2_accuracy = stage_results["S2"]["accuracy"]
    s3_accuracy = stage_results["S3'"]["accuracy"]
    d2_breakthrough = s2_accuracy > 0.45 or s3_accuracy > 0.167
    d2_not_below_chance = (
        s2_accuracy > 0.260 and s3_accuracy > s3_chance
    )
    d2_seesaw = d2_breakthrough and not d2_not_below_chance

    same_modality_edges = net.same_modality_base_edge_count()
    crossmodal_edges = net.cross_modal_base_edge_count()
    manhattan_violations = net.assembly_manhattan_violations()
    assembly_count = len(net.assemblies)
    gated_le_12 = min(
        stage_results[stage]["gate"]["gated_le_12_rate"]
        for stage in STAGES
    )
    min_coverage = min(
        stage_results[stage]["query"]["minimum_action_coverage_rate"]
        for stage in STAGES
    )
    context_mean = {
        stage: stage_results[stage]["context"]["mean"]
        for stage in STAGES
    }
    context_too_small = any(
        stage_results[stage]["context"]["CONTEXT_TOO_SMALL"]
        for stage in STAGES
    )
    max_skip = max(
        stage_results[stage]["gate"]["skip_ratio"]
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
    if d2_seesaw:
        hard_failures.append("D2_SEESAW_REGRESSION")
    if not d2_not_below_chance:
        hard_failures.append("D2_BELOW_CHANCE")

    all_requirements = (
        not hard_failures
        and s3_rate_mean < 0.4
        and context_too_small is False
        and assembly_count > 0
        and manhattan_violations == 0
        and gated_le_12 >= 0.9
        and min_coverage >= 0.5
        and max_skip <= 0.3
        and timing["average_query_ms"] <= 10.0
        and timing["query_totals_ms"]["S2"] <= 20_000.0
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
            "version": "v5",
            "s1_source": "Gate 2 original",
            "s2_source": "Gate 2 original",
            "s3_prime_source": "independent generated corpus",
            "s3_prime_seed": s3["seed"],
            "s3_prime_attempt": s3["attempt"],
            "s3_prime_generated_ticks": 300,
            "replay_new_ticks": 0,
            "tick_range": [1, 900],
            "v3_modified": False,
            "assembly_enabled": True,
        },
        "source": {
            "gate2": "sandbox/results/gate2_run.json",
            "s3_prime": "sandbox/results/s3_prime_corpus.json",
        },
        "s3_prime_metrics": s3["metrics"],
        "vendor_v3_sha256_before": vendor_before,
        "vendor_v3_sha256_after": vendor_after,
        "boundary_checks": boundaries,
        "stage_results": stage_results,
        "dynamic_rate": {
            "slope_violations": slope_violations,
            "maximum_absolute_delta": round(max(rate_deltas), 12),
            "saturated_ticks": total_saturated,
            "saturation_rate": round(saturation_rate, 6),
            "RATE_SLOPE_SATURATION_WARNING": saturation_rate > 0.5,
            "S3_prime_mean_rate": s3_rate_mean,
            "S3_prime_mean_rate_pass": s3_rate_mean < 0.4,
        },
        "base": {
            "node_count": net.base_node_count(),
            "edge_count": net.base_edge_count(),
            "same_modality_edges": same_modality_edges,
            "cross_modal_edges": crossmodal_edges,
            "base_edge_cap_hit": net.base_edge_cap_hit,
        },
        "assembly": {
            "count": assembly_count,
            "cap": net.max_assembly_count,
            "cap_hit": net.assembly_cap_hit,
            "manhattan_violations": manhattan_violations,
            "context_records_with_assembly": sum(
                bool(row["assembly_nodes_in_context"]) for row in rows
            ),
            "assembly_count_pass": assembly_count > 0,
        },
        "context": {
            "record_count": net.context_record_count,
            "created_total": net.context_created_total,
            "repeated_total": net.context_repeated_total,
            "repeat_rate": round(net.context_key_repeat_rate(), 6),
            "mean_by_stage": context_mean,
            "CONTEXT_TOO_SMALL": context_too_small,
            "context_size_pass": not context_too_small,
            "memory": memory,
        },
        "query": timing,
        "coverage": {
            "minimum_action_coverage_rate": min_coverage,
            "coverage_pass": min_coverage >= 0.5,
        },
        "physical_guards": {
            "rf_boundary_sizes": {
                "corner": net.rf_size("v:V_AGENT_0_0"),
                "edge": net.rf_size("v:V_AGENT_0_5"),
                "internal": net.rf_size("v:V_AGENT_5_5"),
            },
            "rf_asymmetric_rejected_pairs": net.rf_asymmetric_rejected_total,
            "average_query_ms": timing["average_query_ms"],
            "maximum_query_ms": timing["maximum_query_ms"],
            "s2_total_query_ms": timing["query_totals_ms"]["S2"],
        },
        "D2": {
            "breakthrough_condition_A": d2_breakthrough,
            "not_below_chance_condition_B": d2_not_below_chance,
            "S3_prime_chance": s3_chance,
            "D2_SEESAW_REGRESSION": d2_seesaw,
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
            "dynamic_rate",
            "base",
            "assembly",
            "context",
            "query",
            "coverage",
            "physical_guards",
            "D2",
            "hard_failures",
            "outcome",
        )
    }
    summary["stages"] = {
        stage: {
            "accuracy": result["stage_results"][stage]["accuracy"],
            "chance": result["stage_results"][stage]["chance"]["chance"],
            "rate_mean": result["stage_results"][stage]["rate"]["final_mean"],
            "context_mean": result["stage_results"][stage]["context"]["mean"],
            "coverage": result["stage_results"][stage]["query"][
                "minimum_action_coverage_rate"
            ],
            "empty_candidate_ratio": result["stage_results"][stage]["query"][
                "empty_candidate_ratio"
            ],
        }
        for stage in STAGES
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
