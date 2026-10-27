"""Gate 3' Q2 read-only replay with contract-compliant tick-start snapshots.

The input is the committed Gate 2 record.  For each tick, Q2 evaluates the
L0 state *before* that tick's learn window, as required by contract rule R2.
No new world ticks are run and no L0 state is written to disk.
"""

from __future__ import annotations

import json
import math
from collections import Counter, deque
from pathlib import Path

from sandbox.l0_handle import L0Handle
from sandbox.l1_world import (
    ACTIONS,
    a_node,
    all_nodes,
    p_last_a,
    p_pos,
)

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
OUTPUT = ROOT / "results" / "gate3b_precheck_Q2_tick_start.json"
STAGES = ("S1", "S2", "S3")


class FastActivation:
    """Exact lambda=0 activation over a maintained adjacency graph.

    The vendored activate() recomputes each source node's maximum edge
    weight on every edge visit.  With lambda=0 that maximum is static for
    the whole read phase, so precomputing it once per tick preserves the
    activation formula while avoiding quadratic neighbor rescans.
    """

    def __init__(self) -> None:
        self.adjacency: dict[str, set[str]] = {}
        self.counts: dict[tuple[str, str], int] = {}

    def learn(self, event: list[str]) -> None:
        nodes = list(dict.fromkeys(event))
        for node in nodes:
            self.adjacency.setdefault(node, set())
        for i, left in enumerate(nodes):
            for right in nodes[i + 1:]:
                key = (left, right) if left < right else (right, left)
                count = self.counts.get(key, 0) + 1
                self.counts[key] = count
                self.adjacency[left].add(right)
                self.adjacency[right].add(left)

    def activate(self, start: dict[str, float]) -> dict[str, float]:
        seeds = {str(node): float(value) for node, value in start.items()}
        maximum = {
            node: max(
                self.counts[
                    (node, neighbor) if node < neighbor else (neighbor, node)
                ]
                for neighbor in neighbors
            )
            for node, neighbors in self.adjacency.items()
            if neighbors
        }
        acts = dict(seeds)
        frozen = set(seeds)
        queue = deque(seeds)
        queued = set(seeds)
        while queue:
            left = queue.popleft()
            queued.discard(left)
            left_value = acts[left]
            for right in self.adjacency.get(left, ()):
                if right in frozen:
                    continue
                key = (
                    (left, right) if left < right else (right, left)
                )
                strength = self.counts[key] / maximum[left]
                arrival = left_value * strength * 0.9
                if arrival > acts.get(right, -math.inf) + 1e-12:
                    acts[right] = arrival
                    if right not in queued:
                        queued.add(right)
                        queue.append(right)
        return acts


def _visual_top(activated: dict[str, float],
                count: int) -> set[str]:
    """Return top-count visual nodes by value desc, node ID asc."""
    ranked = sorted(
        (node for node in activated if node.startswith("V_")),
        key=lambda node: (-activated[node], node),
    )
    return set(ranked[:count])


def _distance(left: set[str], right: set[str]) -> int:
    return len(left - right) + len(right - left)


def _chance_and_threshold(actions: list[str]) -> dict:
    n = len(actions)
    counts = Counter(actions)
    p = max(counts.values()) / n
    sigma = math.sqrt(p * (1.0 - p) / n)
    return {
        "n": n,
        "action_counts": {action: counts[action] for action in ACTIONS},
        "chance": round(p, 6),
        "sd": round(sigma, 6),
        # The preregistered thresholds are upper-rounded to 3 decimals:
        # .36025 -> .361, .36965 -> .370, .3611 -> .362.
        "threshold_5sigma": math.ceil((p + 5.0 * sigma) * 1000) / 1000,
    }


def _band(accuracy: float, chance: float, n: int) -> str:
    sigma = math.sqrt(chance * (1.0 - chance) / n)
    low = chance - 1.25 * sigma
    high = chance + 1.25 * sigma
    if accuracy < 0.15:
        return "严重崩溃"
    if accuracy < low:
        return "低于 chance"
    if accuracy < high:
        return "与 chance 不可区分"
    return "高于 chance"


def run() -> dict:
    gate2 = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    records = gate2["records"]

    graph = FastActivation()
    for node in all_nodes():
        graph.learn([node])

    counts = {stage: Counter() for stage in STAGES}
    confusion = {
        stage: {actual: Counter() for actual in ACTIONS}
        for stage in STAGES
    }
    d1_distances = {stage: Counter() for stage in STAGES}
    tick_rows: list[dict] = []
    stage_actions = {stage: [] for stage in STAGES}

    # t=0 is the initial learn.  It has no P_LAST_A and is not a Q2 sample.
    first = records[0]
    graph.learn(first["window_nodes"])

    for record in records[1:]:
        tick = record["tick"]
        stage = record["stage"]
        previous = records[tick - 1]
        actual = set(record["visual"])
        base = {
            p_pos(*previous["pos"]): 1.0,
            p_last_a(previous["action"]): 1.0,
        }

        candidate_expected = {}
        candidate_distance = {}
        for action in ACTIONS:
            start = dict(base)
            start[a_node(action)] = 1.0
            expected = _visual_top(graph.activate(start), len(actual))
            candidate_expected[action] = sorted(expected)
            candidate_distance[action] = _distance(expected, actual)

        predicted = min(ACTIONS, key=lambda action: candidate_distance[action])
        actual_expected = set(candidate_expected[record["action"]])
        actual_distance = _distance(actual_expected, actual)

        confusion[stage][record["action"]][predicted] += 1
        d1_distances[stage][actual_distance] += 1
        counts[stage][record["action"]] += 1
        stage_actions[stage].append(record["action"])
        tick_rows.append({
            "tick": tick,
            "stage": stage,
            "actual_action": record["action"],
            "actual_visual": sorted(actual),
            "seed": sorted(base),
            "candidate_expected": candidate_expected,
            "candidate_distance": candidate_distance,
            "predicted_action": predicted,
            "d1_distance": actual_distance,
        })

        # Rule R2: this write is visible only to the next tick.
        graph.learn(record["window_nodes"])

    stage_stats = {}
    d1_matrix = {}
    rate_std = {}
    per_action_rate = {}
    tie_stats = {}
    for stage in STAGES:
        actions = stage_actions[stage]
        chance_stats = _chance_and_threshold(actions)
        correct = sum(
            confusion[stage][action][action] for action in ACTIONS
        )
        accuracy = correct / len(actions)
        rates = [
            confusion[stage][action][action] / counts[stage][action]
            if counts[stage][action] else 0.0
            for action in ACTIONS
        ]
        mean_rate = sum(rates) / len(rates)
        variance = sum((rate - mean_rate) ** 2 for rate in rates) / len(rates)
        rate_std[stage] = round(math.sqrt(variance), 6)
        per_action_rate[stage] = {
            action: round(
                confusion[stage][action][action] / counts[stage][action],
                6,
            )
            for action in ACTIONS
        }
        stage_stats[stage] = {
            **chance_stats,
            "correct": correct,
            "accuracy": round(accuracy, 6),
            "pass": accuracy >= chance_stats["threshold_5sigma"],
        }
        d1_matrix[stage] = {
            str(tau): round(
                sum(
                    count for distance, count in d1_distances[stage].items()
                    if distance <= tau
                ) / len(actions),
                6,
            )
            for tau in range(9)
        }
        tie_width = Counter()
        predicted_on_tie = Counter()
        tie_correct = 0
        tie_ticks = 0
        expected_sets_all_same = 0
        for row in tick_rows:
            if row["stage"] != stage:
                continue
            expected_variants = {
                tuple(row["candidate_expected"][action])
                for action in ACTIONS
            }
            if len(expected_variants) == 1:
                expected_sets_all_same += 1
            minimum = min(row["candidate_distance"].values())
            tied = [
                action
                for action, distance in row["candidate_distance"].items()
                if distance == minimum
            ]
            tie_width[len(tied)] += 1
            if len(tied) > 1:
                tie_ticks += 1
                predicted_on_tie[row["predicted_action"]] += 1
                tie_correct += (
                    row["predicted_action"] == row["actual_action"]
                )
        tie_stats[stage] = {
            "min_distance_tie_ticks": tie_ticks,
            "unique_min_ticks": len(actions) - tie_ticks,
            "expected_sets_all_same_ticks": expected_sets_all_same,
            "tie_width_counts": {
                str(width): count
                for width, count in sorted(tie_width.items())
            },
            "predicted_on_tie": dict(predicted_on_tie),
            "correct_on_tie": tie_correct,
        }

    s3_late_records = [
        row for row in tick_rows if 901 <= row["tick"] <= 1000
    ]
    s3_late_correct = sum(
        row["predicted_action"] == row["actual_action"]
        for row in s3_late_records
    )
    s3_late_chance = _chance_and_threshold(
        [row["actual_action"] for row in s3_late_records]
    )
    s3_late_accuracy = s3_late_correct / len(s3_late_records)

    s3_50tick = {}
    for low in range(601, 1001, 50):
        rows = [
            row for row in tick_rows if low <= row["tick"] <= low + 49
        ]
        s3_50tick[f"{low}-{low + 49}"] = round(
            sum(row["predicted_action"] == row["actual_action"]
                for row in rows) / len(rows),
            6,
        )

    passed = all(stage_stats[stage]["pass"] for stage in STAGES)
    verdict = (
        "DESIGN"
        if passed
        else "选项 3（多候选识别不通过）"
    )

    return {
        "method": {
            "replay": "Gate 2 read-only",
            "read_timing": "tick_start_snapshot",
            "rule": "v1.1-CONTRACT R2",
            "seed": "{P_POS_t, P_LAST_A_t, A_candidate}",
            "expected_size": "N=|actual_t|",
            "tie_break": "ACTIONS order on equal distance",
            "tau_range": [0, 8],
        },
        "source": str(GATE2_RECORD.relative_to(ROOT.parent)).replace("\\", "/"),
        "gate2_baseline": gate2["gate2_baseline"],
        "node_count_baseline": len(graph.adjacency),
        "q2_ticks": len(tick_rows),
        "D1_match_matrix": d1_matrix,
        "D2_accuracy": stage_stats,
        "confusion": {
            stage: {
                actual: dict(confusion[stage][actual])
                for actual in ACTIONS
            }
            for stage in STAGES
        },
        "per_action_rate": per_action_rate,
        "rate_std": rate_std,
        "tie_stats": tie_stats,
        "s3_late": {
            "ticks": [901, 1000],
            "n": len(s3_late_records),
            "correct": s3_late_correct,
            "accuracy": round(s3_late_accuracy, 6),
            "chance": s3_late_chance["chance"],
            "sd": s3_late_chance["sd"],
            "band": _band(
                s3_late_accuracy,
                s3_late_chance["chance"],
                len(s3_late_records),
            ),
        },
        "s3_50tick": s3_50tick,
        "verdict": verdict,
        "tick_records": tick_rows,
    }


def main() -> None:
    result = run()
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {key: result[key] for key in (
        "method",
        "source",
        "gate2_baseline",
        "node_count_baseline",
        "q2_ticks",
        "D1_match_matrix",
        "D2_accuracy",
        "per_action_rate",
        "rate_std",
        "tie_stats",
        "s3_late",
        "s3_50tick",
        "verdict",
    )}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
