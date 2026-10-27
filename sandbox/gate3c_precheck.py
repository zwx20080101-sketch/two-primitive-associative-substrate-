"""Gate 3′ Q3C: read-only SUM/temporal precheck over Gate 2."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.l0_handle import L0Handle
from sandbox.l1_world import ACTIONS, a_node, all_nodes, p_pos
from sandbox.sum_reader import sum_expected

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
OUTPUT = ROOT / "results" / "gate3c_precheck.json"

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


def _stage_for_tick(tick: int) -> str:
    for stage, (low, high) in STAGE_RANGES.items():
        if low <= tick <= high:
            return stage
    raise ValueError(f"tick outside Q3C range: {tick}")


def _distance(left: set[str], right: set[str]) -> int:
    return len(left - right) + len(right - left)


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


def _empty_window_state() -> dict:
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


def _summarize_window(window_state: dict) -> dict:
    stage_summary = {}
    d1_matrix = {}
    confusion_out = {}
    per_action_rate = {}
    rate_std = {}
    tie_stats = {}
    s3_50tick = {}

    rows = window_state["ticks"]
    for stage in STAGES:
        stage_rows = [row for row in rows if row["stage"] == stage]
        actions = [row["actual_action"] for row in stage_rows]
        stats = _chance_and_threshold(actions)
        confusion = window_state["confusion"][stage]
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
                    in window_state["d1_distances"][stage].items()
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
        all_ties = 0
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
                all_ties += 1
            if len(tied) > 1:
                predicted_on_tie[row["predicted_action"]] += 1
        tie_stats[stage] = {
            "all_five_distance_tie_ticks": all_ties,
            "all_five_distance_tie_rate": round(
                all_ties / len(stage_rows),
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

    m1 = all(
        stage_summary[stage]["pass"]
        for stage in STAGES
    )
    m2 = tie_stats["S3"]["all_five_distance_tie_rate"] < 0.5
    return {
        "D1_match_matrix": d1_matrix,
        "D2_accuracy": stage_summary,
        "confusion": confusion_out,
        "per_action_rate": per_action_rate,
        "rate_std": rate_std,
        "tie_stats": tie_stats,
        "S3_50tick_accuracy": s3_50tick,
        "Q3C-M1_pass": m1,
        "Q3C-M2_pass": m2,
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

    # The t=0 INIT learn is visible at the start of t=1.
    first = records[0]
    handle.learn(first["window_nodes"], t=first["l0_tick"])

    window_states = {
        label: _empty_window_state()
        for label in WINDOWS
    }
    hash_checks = {}
    visual_node_counts = set()

    for tick in range(1, 901):
        record = records[tick]
        stage = _stage_for_tick(tick)
        if stage != record["stage"]:
            raise ValueError(
                f"stage mismatch at t={tick}: {stage} != {record['stage']}"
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

        for label, window in WINDOWS.items():
            state = window_states[label]
            expected_by_action = {}
            distance_by_action = {}
            for action in ACTIONS:
                expected, _scores = sum_expected(
                    connections=connections,
                    visual_nodes=visual_nodes,
                    p_node=p_node,
                    action_node=a_node(action),
                    tick=tick,
                    window=window,
                    count=len(actual),
                )
                expected_by_action[action] = sorted(expected)
                distance_by_action[action] = _distance(expected, actual)

            predicted = min(
                ACTIONS,
                key=lambda action: distance_by_action[action],
            )
            actual_expected = set(
                expected_by_action[record["action"]]
            )
            d1_distance = _distance(actual_expected, actual)
            state["confusion"][stage][record["action"]][predicted] += 1
            state["d1_distances"][stage][d1_distance] += 1
            state["ticks"].append({
                "tick": tick,
                "stage": stage,
                "p_node": p_node,
                "actual_action": record["action"],
                "actual_visual": sorted(actual),
                "candidate_expected": expected_by_action,
                "candidate_distance": distance_by_action,
                "predicted_action": predicted,
                "d1_distance": d1_distance,
            })

        # Tick-start reads above; this write is visible only at t+1.
        handle.learn(record["window_nodes"], t=record["l0_tick"])

    summaries = {
        label: _summarize_window(window_states[label])
        for label in WINDOWS
    }
    m1_windows = [
        label for label, summary in summaries.items()
        if summary["Q3C-M1_pass"]
    ]
    m2_windows = [
        label for label, summary in summaries.items()
        if summary["Q3C-M2_pass"]
    ]
    passed = bool(m1_windows) and bool(m2_windows)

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
            "windows": {
                label: ("inf" if window is None else window)
                for label, window in WINDOWS.items()
            },
            "sum_rule": "count(P,V if recent)+count(A_c,V if recent)",
            "expected_size": "N=|actual_t|",
            "tie_break": "visual node ID asc; action ACTIONS order",
            "tau_range": [0, 8],
            "L0_modified": False,
            "activate_called": False,
        },
        "source": "sandbox/results/gate2_run.json",
        "gate2_baseline": gate2["gate2_baseline"],
        "node_count_baseline": len(handle.state_snapshot()["nodes"]) - 0,
        "visual_node_counts_observed": sorted(visual_node_counts),
        "snapshot_hash_checks": hash_checks,
        "window_results": summaries,
        "Q3C-M1_passing_windows": m1_windows,
        "Q3C-M2_passing_windows": m2_windows,
        "Q3C_pass": passed,
        "verdict": (
            "预检通过，允许起草正式 DESIGN"
            if passed
            else "L3′ 止损，转 3b/3c"
        ),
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
            "source",
            "gate2_baseline",
            "node_count_baseline",
            "visual_node_counts_observed",
            "snapshot_hash_checks",
            "Q3C-M1_passing_windows",
            "Q3C-M2_passing_windows",
            "Q3C_pass",
            "verdict",
        )
    }
    summary["window_results"] = {
        label: {
            key: window[key]
            for key in (
                "D1_match_matrix",
                "D2_accuracy",
                "confusion",
                "per_action_rate",
                "rate_std",
                "tie_stats",
                "S3_50tick_accuracy",
                "Q3C-M1_pass",
                "Q3C-M2_pass",
            )
        }
        for label, window in result["window_results"].items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

