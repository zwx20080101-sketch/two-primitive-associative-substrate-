"""Gate 3-M2: modular read-only replay over Gate 2 records."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, deque
from itertools import combinations
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.l1_world import ACTIONS
from sandbox.module_registry import (
    MODULE_ACTION,
    MODULE_BINDING,
    MODULE_PROPRIO,
    MODULE_VISUAL,
    MODULES,
    ModuleRegistry,
)

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
OUTPUT = ROOT / "results" / "gate3_m2_precheck.json"
VENDOR = ROOT / "vendor" / "synapse_net_v3.py"
VENDOR_HASH = "085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f"

STAGES = ("S1", "S2", "S3")
STAGE_RANGES = {
    "S1": (1, 200),
    "S2": (201, 600),
    "S3": (601, 900),
}
HASH_TICKS = (1, 200, 600, 900)
EMPTY_DISTANCE = 999


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stage_for_tick(tick: int) -> str:
    for stage, (low, high) in STAGE_RANGES.items():
        if low <= tick <= high:
            return stage
    raise ValueError(f"tick outside M2 range: {tick}")


def _v_nodes(nodes: list[str]) -> list[str]:
    return [f"v:{node}" for node in nodes]


def _p_nodes(nodes: list[str]) -> list[str]:
    return [
        f"p:{node}"
        for node in nodes
        if node != "P_EXT_1"
    ]


def _action_event(previous: str, current: str) -> list[str]:
    if previous == current:
        return [f"a:{current}"]
    return [f"a:{previous}", f"a:{current}"]


def _seeds_from_record(record: dict) -> dict[str, dict[str, float]]:
    return {
        "visual": {
            node: 1.0
            for node in _v_nodes(record["visual"])
        },
        "action": {f"a:{record['action']}": 1.0},
        "proprio": {
            node: 1.0
            for node in _p_nodes(record["proprio"])
        },
    }


def _top1_representatives(
    registry: ModuleRegistry,
    seeds: dict[str, dict[str, float]],
) -> dict[str, str | None]:
    return {
        "visual": registry.top1(MODULE_VISUAL, seeds["visual"]),
        "action": registry.top1(MODULE_ACTION, seeds["action"]),
        "proprio": registry.top1(MODULE_PROPRIO, seeds["proprio"]),
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _chance_stats(actions: list[str]) -> dict:
    n = len(actions)
    counts = Counter(actions)
    chance = max(counts.values()) / n
    sigma = math.sqrt(chance * (1.0 - chance) / n)
    return {
        "n": n,
        "action_counts": {
            action: counts[action]
            for action in ACTIONS
        },
        "chance": round(chance, 6),
        "sd": round(sigma, 6),
        "five_sigma": math.ceil((chance + 5.0 * sigma) * 1000) / 1000,
    }


def _entropy(counts: dict[str, int], total: int) -> float:
    entropy = 0.0
    for count in counts.values():
        if count:
            probability = count / total
            entropy -= probability * math.log2(probability)
    return round(entropy, 6)


def _d2_outcome(stage: str, accuracy: float) -> str:
    if stage == "S2":
        if accuracy < 0.21:
            return "FAIL"
        if accuracy <= 0.45:
            return "PARTIAL"
        return "PASS"
    if stage == "S3":
        if accuracy < 0.167:
            return "FAIL"
        if accuracy <= 0.29:
            return "PARTIAL"
        return "PASS"
    return "REPORT_ONLY"


def _graph_stats(snapshot: dict) -> dict:
    nodes = sorted(snapshot["nodes"])
    adjacency = {node: set() for node in nodes}
    for (left, right) in snapshot["connections"]:
        adjacency[left].add(right)
        adjacency[right].add(left)

    isolated = sum(not neighbors for neighbors in adjacency.values())
    seen = set()
    largest_component = 0
    for start in nodes:
        if start in seen:
            continue
        queue = deque([start])
        seen.add(start)
        size = 0
        while queue:
            node = queue.popleft()
            size += 1
            for neighbor in adjacency[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        largest_component = max(largest_component, size)
    return {
        "node_count": len(nodes),
        "edge_count": len(snapshot["connections"]),
        "isolated_nodes": isolated,
        "isolated_ratio": round(isolated / len(nodes), 6),
        "average_degree": round(
            2 * len(snapshot["connections"]) / len(nodes),
            6,
        ),
        "largest_connected_component": largest_component,
    }


def _binding_activation_stats(registry: ModuleRegistry) -> dict:
    total = registry.node_count(MODULE_BINDING)
    rates = {}
    counts = {}
    for action in ACTIONS:
        action_node = f"a:{action}"
        binding_node = registry.binding_node(action_node)
        activated = registry.activate(
            MODULE_BINDING,
            {binding_node: 1.0},
        )
        nonzero = sum(value > 0 for value in activated.values())
        counts[action] = nonzero
        rates[action] = round(nonzero / total, 6)
    return {
        "binding_total_nodes": total,
        "activation_counts": counts,
        "activation_rates": rates,
        "average_activation_rate": round(
            sum(rates.values()) / len(rates),
            6,
        ),
        "minimum_activation_rate": min(rates.values()),
    }


def _summarize_stage(rows: list[dict], stage: str,
                     binding_diag: dict) -> dict:
    stage_rows = [row for row in rows if row["stage"] == stage]
    actual_actions = [row["actual_action"] for row in stage_rows]
    chance = _chance_stats(actual_actions)

    confusion = {
        actual: Counter()
        for actual in ACTIONS
    }
    for row in stage_rows:
        confusion[row["actual_action"]][row["predicted_action"]] += 1
    correct = sum(confusion[action][action] for action in ACTIONS)
    accuracy = correct / len(stage_rows)

    rates = []
    per_action_rate = {}
    for action in ACTIONS:
        denominator = chance["action_counts"][action]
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

    candidate_rows = [
        candidate
        for row in stage_rows
        for candidate in row["candidates"]
    ]
    empty_tick_list = [
        row["tick"]
        for row in stage_rows
        if row["empty_candidates"]
    ]
    candidate_empty_counts = {
        action: sum(
            action in row["empty_candidates"]
            for row in stage_rows
        )
        for action in ACTIONS
    }
    completeness = sum(
        candidate["expected_complete"]
        for candidate in candidate_rows
    ) / len(candidate_rows)
    mean_jaccard = sum(
        candidate["jaccard"]
        for candidate in candidate_rows
    ) / len(candidate_rows)

    full_tie_ticks = sum(
        len(set(row["candidate_distance"].values())) == 1
        for row in stage_rows
    )
    tie_width = Counter()
    predicted_on_tie = Counter()
    for row in stage_rows:
        distances = row["candidate_distance"]
        minimum = min(distances.values())
        tied = [
            action
            for action in ACTIONS
            if distances[action] == minimum
        ]
        tie_width[len(tied)] += 1
        if len(tied) > 1:
            predicted_on_tie[row["predicted_action"]] += 1

    action_rows = [
        row for row in stage_rows
        if row["tick"] >= 2
    ]
    action_top1_counts = {
        action: sum(
            row["action_top1"] == f"a:{action}"
            for row in action_rows
        )
        for action in ACTIONS
    }
    action_top1_total = sum(action_top1_counts.values())
    max_ratio = (
        max(action_top1_counts.values()) / action_top1_total
        if action_top1_total else 0.0
    )
    entropy = _entropy(action_top1_counts, action_top1_total)
    action_locked = max_ratio > 0.9 or entropy < 0.5

    binding_action_counts = {
        action: sum(
            row["binding_action_representative"] == f"a:{action}"
            for row in action_rows
        )
        for action in ACTIONS
    }

    missing_visual = sum(row["visual_top1"] is None for row in stage_rows)
    missing_action = sum(row["action_top1"] is None for row in stage_rows)
    missing_proprio = sum(row["proprio_top1"] is None for row in stage_rows)
    missing_sets = []
    for row in stage_rows:
        missing = sum(
            (row["visual_top1"] is None,
             row["action_top1"] is None,
             row["proprio_top1"] is None)
        )
        missing_sets.append(missing)

    empty_ratio = len(empty_tick_list) / len(stage_rows)
    sparse_candidates = empty_ratio > 0.5
    d2_status = _d2_outcome(stage, accuracy)
    stage_pass = d2_status == "PASS" and not action_locked and not sparse_candidates

    return {
        "n": len(stage_rows),
        "chance": chance,
        "correct": correct,
        "accuracy": round(accuracy, 6),
        "preset_outcome": d2_status,
        "confusion": {
            actual: {
                predicted: confusion[actual][predicted]
                for predicted in ACTIONS
            }
            for actual in ACTIONS
        },
        "per_action_rate": per_action_rate,
        "rate_std": round(rate_std, 6),
        "mapping": {
            "average_binding_activated_count": round(
                sum(c["binding_activated_count"]
                    for c in candidate_rows) / len(candidate_rows),
                6,
            ),
            "average_visual_seed_count": round(
                sum(c["visual_seed_count"]
                    for c in candidate_rows) / len(candidate_rows),
                6,
            ),
            "average_visual_activated_count": round(
                sum(c["visual_activated_count"]
                    for c in candidate_rows) / len(candidate_rows),
                6,
            ),
            "expected_set_completeness": round(completeness, 6),
            "average_jaccard": round(mean_jaccard, 6),
        },
        "empty_candidates": {
            "empty_candidate_ticks": len(empty_tick_list),
            "empty_candidate_ratio": round(empty_ratio, 6),
            "tick_list": empty_tick_list,
            "counts_by_action": candidate_empty_counts,
            "BINDING_SPARSE_CANDIDATES": sparse_candidates,
        },
        "full_distance_tie": {
            "ticks": full_tie_ticks,
            "rate": round(full_tie_ticks / len(stage_rows), 6),
            "width_counts": {
                str(width): tie_width[width]
                for width in range(1, 6)
            },
            "predicted_distribution": {
                action: predicted_on_tie[action]
                for action in ACTIONS
            },
        },
        "action_top1": {
            "start_tick": 2,
            "n": action_top1_total,
            "counts": action_top1_counts,
            "max_ratio": round(max_ratio, 6),
            "entropy": entropy,
            "ACTION_TOP1_LOCKED": action_locked,
        },
        "binding_action_representatives": binding_action_counts,
        "missing_modalities": {
            "one_missing_ticks": sum(value == 1 for value in missing_sets),
            "two_missing_ticks": sum(value == 2 for value in missing_sets),
            "three_missing_ticks": sum(value == 3 for value in missing_sets),
            "missing_counts": {
                "visual": missing_visual,
                "action": missing_action,
                "proprio": missing_proprio,
            },
        },
        "no_hard_defense": not action_locked and not sparse_candidates,
        "stage_pass": stage_pass,
        "binding_graph_snapshot": binding_diag,
    }


def run() -> dict:
    vendor_before = _file_hash(VENDOR)
    if vendor_before != VENDOR_HASH:
        raise RuntimeError(f"vendor hash mismatch before: {vendor_before}")

    gate2 = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    records = gate2["records"]
    if len(records) != 1001:
        raise ValueError(f"unexpected Gate 2 record count: {len(records)}")

    registry = ModuleRegistry()
    initial = records[0]
    initial_tick = initial["l0_tick"]
    registry.learn_visual(_v_nodes(initial["visual"]), initial_tick)
    registry.learn_action(["a:STAY"], initial_tick)
    registry.learn_proprio(_p_nodes(initial["proprio"]), initial_tick)
    initial_reps = _top1_representatives(
        registry,
        _seeds_from_record(initial),
    )
    initial_binding_nodes = registry.learn_binding_representatives(
        {
            modality: node
            for modality, node in initial_reps.items()
            if node is not None
        },
        initial_tick,
    )

    rows = []
    boundary_checks = {}
    measured_binding_writes = 0

    for tick in range(1, 901):
        record = records[tick]
        previous = records[tick - 1]
        stage = _stage_for_tick(tick)
        if record["stage"] != stage:
            raise ValueError(f"stage mismatch at t={tick}")
        clocks = {module: registry.clock(module) for module in MODULES}
        if any(clock != float(tick) for clock in clocks.values()):
            raise ValueError(f"module clock mismatch at t={tick}: {clocks}")

        if tick in HASH_TICKS:
            if previous["l0_tick"] != tick:
                raise ValueError(
                    f"Gate 2 boundary tick mismatch at t={tick}"
                )
            boundary_checks[str(tick)] = {
                "source_tick": tick - 1,
                "source_l0_tick": previous["l0_tick"],
                "module_clocks": clocks,
                "module_hashes": {
                    module: l0_state_hash(registry.snapshot(module))
                    for module in MODULES
                },
                "gate2_record_hash": previous["l0_state_hash"],
                "clock_aligned": True,
            }

        reps = _top1_representatives(
            registry,
            _seeds_from_record(previous),
        )
        binding_action_representative = reps["action"]
        actual = set(_v_nodes(record["visual"]))

        candidates = []
        candidate_distance = {}
        empty_candidates = []
        for action in ACTIONS:
            result = registry.visual_expectation(
                f"a:{action}",
                len(actual),
            )
            expected = set(result.visual_expected)
            distance = (
                EMPTY_DISTANCE
                if result.empty_candidate
                else len(expected - actual) + len(actual - expected)
            )
            candidate_distance[action] = distance
            if result.empty_candidate:
                empty_candidates.append(action)
            candidates.append({
                "action": action,
                "binding_activated_count": result.binding_nonzero_count,
                "visual_seed_count": len(result.visual_seeds),
                "visual_activated_count": result.visual_activated_count,
                "expected_set": list(result.visual_expected),
                "expected_set_size": len(result.visual_expected),
                "expected_complete": len(result.visual_expected) == len(actual),
                "distance": distance,
                "jaccard": round(_jaccard(expected, actual), 6),
                "empty_candidate": result.empty_candidate,
            })

        predicted = min(
            ACTIONS,
            key=lambda action: candidate_distance[action],
        )
        row = {
            "tick": tick,
            "stage": stage,
            "actual_action": record["action"],
            "actual_visual": sorted(actual),
            "visual_top1": reps["visual"],
            "action_top1": reps["action"],
            "proprio_top1": reps["proprio"],
            "binding_action_representative": binding_action_representative,
            "binding_event": None,
            "candidates": candidates,
            "candidate_distance": candidate_distance,
            "empty_candidates": empty_candidates,
            "predicted_action": predicted,
        }
        rows.append(row)

        next_l0_tick = tick + 1
        registry.learn_visual(
            _v_nodes(record["visual"]),
            next_l0_tick,
        )
        registry.learn_action(
            _action_event(previous["action"], record["action"]),
            next_l0_tick,
        )
        registry.learn_proprio(
            _p_nodes(record["proprio"]),
            next_l0_tick,
        )
        binding_representatives = {
            modality: node
            for modality, node in reps.items()
            if node is not None
        }
        if binding_representatives:
            row["binding_event"] = registry.learn_binding_representatives(
                binding_representatives,
                next_l0_tick,
            )
        measured_binding_writes += 1

    binding_snapshot = registry.snapshot(MODULE_BINDING)
    graph_stats = _graph_stats(binding_snapshot)
    activation_stats = _binding_activation_stats(registry)
    binding_low_activation = (
        graph_stats["isolated_ratio"] > 0.5
        or activation_stats["average_activation_rate"] < 0.05
    )
    binding_diag = {
        "graph": graph_stats,
        "activation": activation_stats,
        "BINDING_SPARSE_ISOLATED": (
            graph_stats["isolated_ratio"] > 0.5
        ),
        "BINDING_LOW_ACTIVATION": binding_low_activation,
    }

    stage_results = {
        stage: _summarize_stage(rows, stage, binding_diag)
        for stage in STAGES
    }
    hard_failures = []
    for stage in STAGES:
        if stage_results[stage]["action_top1"]["ACTION_TOP1_LOCKED"]:
            hard_failures.append(f"ACTION_TOP1_LOCKED:{stage}")
        if stage_results[stage]["empty_candidates"][
            "BINDING_SPARSE_CANDIDATES"
        ]:
            hard_failures.append(f"BINDING_SPARSE_CANDIDATES:{stage}")
    if binding_low_activation:
        hard_failures.append("BINDING_LOW_ACTIVATION")

    s2_status = stage_results["S2"]["preset_outcome"]
    s3_status = stage_results["S3"]["preset_outcome"]
    if hard_failures:
        overall = "FAIL"
    elif s2_status == "PASS" and s3_status == "PASS":
        overall = "PASS"
    elif s2_status == "FAIL" and s3_status == "FAIL":
        overall = "FAIL"
    else:
        overall = "PARTIAL"

    vendor_after = _file_hash(VENDOR)
    if vendor_after != VENDOR_HASH:
        raise RuntimeError(f"vendor hash mismatch after: {vendor_after}")

    return {
        "method": {
            "replay": "Gate 2 read-only",
            "tick_range": [1, 900],
            "stage_ranges": {
                stage: list(bounds)
                for stage, bounds in STAGE_RANGES.items()
            },
            "actions_top1_start_tick": 2,
            "empty_candidate_ratio_is_per_stage": True,
            "read_timing": "tick_start_snapshot",
            "action_self_transition_dedup": True,
            "K_bind": 1,
            "world_ticks_generated": 0,
            "new_ticks_generated": 0,
            "gate2_records_replayed": 900,
            "initial_binding_write": 1,
            "measured_binding_writes": measured_binding_writes,
            "total_binding_learns": 1 + measured_binding_writes,
            "external_in_scope": False,
            "P_EXT_1_in_scope": False,
            "L0_modified": False,
        },
        "source": "sandbox/results/gate2_run.json",
        "gate2_baseline": gate2["gate2_baseline"],
        "initial_binding_event": initial_binding_nodes,
        "module_dictionary_sizes": {
            module: registry.dictionary(module).size
            for module in MODULES
        },
        "boundary_checks": boundary_checks,
        "vendor_sha256_before": vendor_before,
        "vendor_sha256_after": vendor_after,
        "action_top1_statistics_start_tick": 2,
        "stage_results": stage_results,
        "binding_final": binding_diag,
        "hard_failures": hard_failures,
        "S2_preset_outcome": s2_status,
        "S3_preset_outcome": s3_status,
        "M2_result": overall,
        "tick_records": rows,
    }


def main() -> None:
    result = run()
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    compact = {
        key: result[key]
        for key in (
            "method",
            "module_dictionary_sizes",
            "vendor_sha256_before",
            "vendor_sha256_after",
            "hard_failures",
            "S2_preset_outcome",
            "S3_preset_outcome",
            "M2_result",
        )
    }
    compact["stages"] = {
        stage: {
            "accuracy": result["stage_results"][stage]["accuracy"],
            "chance": result["stage_results"][stage]["chance"]["chance"],
            "preset_outcome": result["stage_results"][stage]["preset_outcome"],
            "action_top1": result["stage_results"][stage]["action_top1"],
            "empty_candidate_ratio": result["stage_results"][stage][
                "empty_candidates"
            ]["empty_candidate_ratio"],
            "tie_rate": result["stage_results"][stage][
                "full_distance_tie"
            ]["rate"],
        }
        for stage in STAGES
    }
    compact["binding_final"] = result["binding_final"]
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
