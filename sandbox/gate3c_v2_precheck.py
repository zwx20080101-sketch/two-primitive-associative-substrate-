"""Gate 3′ Q3C-v2: normalized read-only precheck over Gate 2."""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.l0_handle import L0Handle
from sandbox.l1_world import ACTIONS, a_node, all_nodes, p_pos
from sandbox.normalized_reader import (
    FORMULAS,
    active_statistics,
    expected_for_formula,
    jaccard,
    source_visual_counts,
)

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
OUTPUT = ROOT / "results" / "gate3c_v2_precheck.json"

STAGES = ("S1", "S2", "S3")
STAGE_RANGES = {
    "S1": (1, 200),
    "S2": (201, 600),
    "S3": (601, 900),
}
WINDOWS = {
    "W100": 100,
    "W200": 200,
    "Winf": None,
}
HASH_CHECK_TICKS = (1, 200, 600, 900)
EMPTY_DISTANCE = 999


def _stage_for_tick(tick: int) -> str:
    for stage, (low, high) in STAGE_RANGES.items():
        if low <= tick <= high:
            return stage
    raise ValueError(f"tick outside Q3C-v2 range: {tick}")


def _distance(expected: set[str], actual: set[str],
              expected_empty: bool) -> int:
    if expected_empty:
        return EMPTY_DISTANCE
    return len(expected - actual) + len(actual - expected)


def _chance_and_threshold(actions: list[str]) -> dict:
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
        "threshold_5sigma": math.ceil(
            (chance + 5.0 * sigma) * 1000
        ) / 1000,
    }


def _empty_combination_state() -> dict:
    return {
        "confusion": {
            stage: {
                action: Counter()
                for action in ACTIONS
            }
            for stage in STAGES
        },
        "d1_distances": {
            stage: Counter()
            for stage in STAGES
        },
        "ticks": [],
    }


def _summarize_combination(state: dict,
                           formula: str,
                           window_label: str) -> dict:
    rows = state["ticks"]
    stage_summary = {}
    d1_matrix = {}
    confusion_out = {}
    per_action_rate = {}
    rate_std = {}
    tie_stats = {}
    sparse_diagnostics = {}
    jaccard_diagnostics = {}
    s3_50tick = {}

    for stage in STAGES:
        stage_rows = [row for row in rows if row["stage"] == stage]
        actions = [row["actual_action"] for row in stage_rows]
        stats = _chance_and_threshold(actions)
        confusion = state["confusion"][stage]
        correct = sum(
            confusion[action][action]
            for action in ACTIONS
        )
        accuracy = correct / len(stage_rows)
        stage_summary[stage] = {
            **stats,
            "correct": correct,
            "accuracy": round(accuracy, 6),
            "pass": accuracy > stats["threshold_5sigma"],
        }
        d1_matrix[stage] = {
            str(tau): round(
                sum(
                    count
                    for distance, count
                    in state["d1_distances"][stage].items()
                    if distance <= tau
                ) / len(stage_rows),
                6,
            )
            for tau in range(9)
        }
        confusion_out[stage] = {
            action: dict(confusion[action])
            for action in ACTIONS
        }

        rates = []
        for action in ACTIONS:
            denominator = stats["action_counts"][action]
            rate = (
                confusion[action][action] / denominator
                if denominator else 0.0
            )
            rates.append(rate)
            per_action_rate.setdefault(stage, {})[action] = round(rate, 6)
        mean_rate = sum(rates) / len(rates)
        variance = sum(
            (rate - mean_rate) ** 2
            for rate in rates
        ) / len(rates)
        rate_std[stage] = round(math.sqrt(variance), 6)

        width_counts = Counter()
        predicted_on_tie = Counter()
        all_tie_ticks = 0
        for row in stage_rows:
            distances = row["candidate_distance"]
            minimum = min(distances.values())
            tied = [
                action
                for action in ACTIONS
                if distances[action] == minimum
            ]
            width_counts[len(tied)] += 1
            if len(tied) == len(ACTIONS):
                all_tie_ticks += 1
            if len(tied) > 1:
                predicted_on_tie[row["predicted_action"]] += 1
        tie_stats[stage] = {
            "all_five_distance_tie_ticks": all_tie_ticks,
            "all_five_distance_tie_rate": round(
                all_tie_ticks / len(stage_rows),
                6,
            ),
            "min_distance_tie_width_counts": {
                str(width): width_counts[width]
                for width in range(1, 6)
            },
            "predicted_on_min_distance_tie": {
                action: predicted_on_tie[action]
                for action in ACTIONS
            },
        }

        empty_counts = Counter()
        ticks_any_empty = 0
        ticks_gt2_empty = 0
        max_empty = 0
        for row in stage_rows:
            empty_candidates = row["empty_candidates"]
            empty_counts.update(empty_candidates)
            if empty_candidates:
                ticks_any_empty += 1
            if len(empty_candidates) > 2:
                ticks_gt2_empty += 1
            max_empty = max(max_empty, len(empty_candidates))
        sparse_diagnostics[stage] = {
            "empty_expected_counts_by_action": {
                action: empty_counts[action]
                for action in ACTIONS
            },
            "total_empty_expected_instances": sum(
                empty_counts.values()
            ),
            "ticks_any_empty": ticks_any_empty,
            "ticks_empty_candidates_gt_2": ticks_gt2_empty,
            "max_empty_candidates_in_tick": max_empty,
            "sparse_warning": ticks_gt2_empty > 0,
        }

        jaccard_sum = sum(
            row["mean_pairwise_jaccard"]
            for row in stage_rows
        )
        expected_size_sum = sum(
            row["mean_expected_size"]
            for row in stage_rows
        )
        jaccard_diagnostics[stage] = {
            "mean_pairwise_jaccard": round(
                jaccard_sum / len(stage_rows),
                6,
            ),
            "mean_expected_set_size": round(
                expected_size_sum / len(stage_rows),
                6,
            ),
        }

    for low in range(601, 901, 50):
        high = low + 49
        band_rows = [
            row for row in rows
            if low <= row["tick"] <= high
        ]
        s3_50tick[f"{low}-{high}"] = round(
            sum(
                row["predicted_action"] == row["actual_action"]
                for row in band_rows
            ) / len(band_rows),
            6,
        )

    m1 = all(stage_summary[stage]["pass"] for stage in STAGES)
    m2 = tie_stats["S3"]["all_five_distance_tie_rate"] < 0.5
    s2_accuracy = stage_summary["S2"]["accuracy"]
    s2_chance = stage_summary["S2"]["chance"]
    d1 = s2_accuracy > s2_chance
    return {
        "formula": formula,
        "window": window_label,
        "D1_match_matrix": d1_matrix,
        "D2_accuracy": stage_summary,
        "confusion": confusion_out,
        "per_action_rate": per_action_rate,
        "rate_std": rate_std,
        "tie_stats": tie_stats,
        "sparse_diagnostics": sparse_diagnostics,
        "jaccard_diagnostics": jaccard_diagnostics,
        "S3_50tick_accuracy": s3_50tick,
        "Q3C-v2-M1_pass": m1,
        "Q3C-v2-M2_pass": m2,
        "Q3C-v2-D1_pass": d1,
        "S2_reverse_prediction": not d1,
        "overall_pass": m1 and m2 and d1,
        "tick_records": rows,
    }


def run() -> dict:
    gate2 = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    records = gate2["records"]
    if len(records) != 1001:
        raise ValueError(f"unexpected Gate 2 record count: {len(records)}")

    handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
    for node in all_nodes():
        handle.learn([node], t=0)
    first = records[0]
    handle.learn(first["window_nodes"], t=first["l0_tick"])

    combination_states = {
        f"{formula}__{window}": _empty_combination_state()
        for formula in FORMULAS
        for window in WINDOWS
    }
    hash_checks = {}
    visual_node_counts = set()
    action_pairs = list(combinations(ACTIONS, 2))

    for tick in range(1, 901):
        record = records[tick]
        stage = _stage_for_tick(tick)
        if record["stage"] != stage:
            raise ValueError(
                f"stage mismatch at t={tick}: {record['stage']} != {stage}"
            )
        if handle.get_clock() != float(tick):
            raise ValueError(
                f"clock mismatch at t={tick}: {handle.get_clock()}"
            )

        snapshot = handle.state_snapshot()
        connections = snapshot["connections"]
        visual_nodes = sorted(
            node for node in snapshot["nodes"]
            if node.startswith("V_")
        )
        visual_node_set = set(visual_nodes)
        visual_node_counts.add(len(visual_nodes))
        previous = records[tick - 1]
        p_node = p_pos(*previous["pos"])
        actual = set(record["visual"])

        if tick in HASH_CHECK_TICKS:
            observed_hash = l0_state_hash(snapshot)
            expected_hash = records[tick - 1]["l0_state_hash"]
            hash_checks[str(tick)] = {
                "observed": observed_hash,
                "gate2_record_tick": tick - 1,
                "gate2_hash": expected_hash,
                "match": observed_hash == expected_hash,
            }

        for window_label, window in WINDOWS.items():
            active_edges, weighted_degree, n_edges = active_statistics(
                connections,
                tick,
                window,
            )
            p_counts = source_visual_counts(
                active_edges,
                p_node,
                visual_node_set,
            )
            a_counts = {
                action: source_visual_counts(
                    active_edges,
                    a_node(action),
                    visual_node_set,
                )
                for action in ACTIONS
            }

            for formula in FORMULAS:
                key = f"{formula}__{window_label}"
                state = combination_states[key]
                expected_by_action = {}
                distance_by_action = {}
                empty_candidates = []
                for action in ACTIONS:
                    expected, _scores, empty = expected_for_formula(
                        formula=formula,
                        visual_nodes=visual_nodes,
                        p_counts=p_counts,
                        a_counts=a_counts[action],
                        weighted_degree=weighted_degree,
                        n_edges=n_edges,
                        count=len(actual),
                    )
                    expected_by_action[action] = sorted(expected)
                    distance_by_action[action] = _distance(
                        expected,
                        actual,
                        empty,
                    )
                    if empty:
                        empty_candidates.append(action)

                predicted = min(
                    ACTIONS,
                    key=lambda action: distance_by_action[action],
                )
                actual_expected = set(
                    expected_by_action[record["action"]]
                )
                actual_expected_empty = record["action"] in empty_candidates
                d1_distance = _distance(
                    actual_expected,
                    actual,
                    actual_expected_empty,
                )
                state["confusion"][stage][record["action"]][predicted] += 1
                state["d1_distances"][stage][d1_distance] += 1

                pair_scores = [
                    jaccard(
                        set(expected_by_action[left]),
                        set(expected_by_action[right]),
                    )
                    for left, right in action_pairs
                ]
                state["ticks"].append({
                    "tick": tick,
                    "stage": stage,
                    "p_node": p_node,
                    "actual_action": record["action"],
                    "actual_visual": sorted(actual),
                    "candidate_expected": expected_by_action,
                    "candidate_distance": distance_by_action,
                    "empty_candidates": empty_candidates,
                    "predicted_action": predicted,
                    "d1_distance": d1_distance,
                    "mean_pairwise_jaccard": round(
                        sum(pair_scores) / len(pair_scores),
                        6,
                    ),
                    "mean_expected_size": round(
                        sum(
                            len(expected_by_action[action])
                            for action in ACTIONS
                        ) / len(ACTIONS),
                        6,
                    ),
                })

        # Reads above use the tick-start snapshot.
        handle.learn(record["window_nodes"], t=record["l0_tick"])

    results = {
        key: _summarize_combination(
            state,
            *key.split("__", 1),
        )
        for key, state in combination_states.items()
    }
    m1_combinations = [
        key for key, result in results.items()
        if result["Q3C-v2-M1_pass"]
    ]
    m2_combinations = [
        key for key, result in results.items()
        if result["Q3C-v2-M2_pass"]
    ]
    d1_combinations = [
        key for key, result in results.items()
        if result["Q3C-v2-D1_pass"]
    ]
    passing_combinations = [
        key for key, result in results.items()
        if result["overall_pass"]
    ]
    passed = bool(passing_combinations)

    return {
        "method": {
            "replay": "Gate 2 read-only",
            "read_timing": "tick_start_snapshot",
            "rule": "v1.1-CONTRACT R2",
            "tick_range": [1, 900],
            "stage_ranges": {
                stage: list(bounds)
                for stage, bounds in STAGE_RANGES.items()
            },
            "formulas": list(FORMULAS),
            "windows": {
                label: ("inf" if window is None else window)
                for label, window in WINDOWS.items()
            },
            "idf": "log((active_edge_count+1)/(weighted_degree(V)+1))",
            "weighted_degree": "sum of active edge counts incident to V",
            "expected_positive_only": True,
            "empty_distance": EMPTY_DISTANCE,
            "sparse_warning": ">2 empty candidates in one tick",
            "jaccard_empty_empty": 1.0,
            "tie_break": "visual node ID asc; action ACTIONS order",
            "tau_range": [0, 8],
            "L0_modified": False,
            "activate_called": False,
        },
        "source": "sandbox/results/gate2_run.json",
        "gate2_baseline": gate2["gate2_baseline"],
        "node_count_baseline": len(handle.state_snapshot()["nodes"]),
        "visual_node_counts_observed": sorted(visual_node_counts),
        "snapshot_hash_checks": hash_checks,
        "Q3C-v2-M1_passing_combinations": m1_combinations,
        "Q3C-v2-M2_passing_combinations": m2_combinations,
        "Q3C-v2-D1_passing_combinations": d1_combinations,
        "Q3C-v2_passing_combinations": passing_combinations,
        "Q3C-v2_pass": passed,
        "verdict": (
            "Q3C-v2 预检通过，允许讨论正式 DESIGN"
            if passed
            else "L3′ 止损，转 3c 封存"
        ),
        "combination_results": results,
    }


def _console_summary(result: dict) -> list[dict]:
    rows = []
    for key, combo in result["combination_results"].items():
        rows.append({
            "combination": key,
            "S2_accuracy": combo["D2_accuracy"]["S2"]["accuracy"],
            "S2_chance": combo["D2_accuracy"]["S2"]["chance"],
            "D1": combo["Q3C-v2-D1_pass"],
            "M1": combo["Q3C-v2-M1_pass"],
            "M2": combo["Q3C-v2-M2_pass"],
            "S3_all_tie_rate": combo["tie_stats"]["S3"][
                "all_five_distance_tie_rate"
            ],
            "S3_mean_jaccard": combo["jaccard_diagnostics"]["S3"][
                "mean_pairwise_jaccard"
            ],
            "S3_mean_expected_size": combo["jaccard_diagnostics"]["S3"][
                "mean_expected_set_size"
            ],
            "S3_sparse_warning": combo["sparse_diagnostics"]["S3"][
                "sparse_warning"
            ],
            "overall": combo["overall_pass"],
        })
    return rows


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
            "source",
            "gate2_baseline",
            "node_count_baseline",
            "visual_node_counts_observed",
            "snapshot_hash_checks",
            "Q3C-v2-M1_passing_combinations",
            "Q3C-v2-M2_passing_combinations",
            "Q3C-v2-D1_passing_combinations",
            "Q3C-v2_passing_combinations",
            "Q3C-v2_pass",
            "verdict",
        )
    }
    summary["combinations"] = _console_summary(result)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
