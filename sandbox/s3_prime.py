"""Deterministic S3' corpus generator for V5-PRE."""

from __future__ import annotations

import math
import random
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sandbox.l1_world import (
    ACTIONS,
    MOVES,
    SIZE,
    World,
    a_node,
    proprio_nodes,
)

SEED = 20261027
TICKS = 300
MAX_ATTEMPTS = 5
OUTPUT = Path(__file__).resolve().parent / "results" / "s3_prime_corpus.json"


class CorpusGenerationError(RuntimeError):
    code = "CORPUS_GENERATION_FAILED"


@dataclass(frozen=True)
class CorpusResult:
    records: list[dict]
    metrics: dict
    attempt: int
    attempts: list[dict]
    seed: int


def _entropy(values: list[str]) -> float:
    counts = Counter(values)
    total = len(values)
    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy


def _repeat_max(values: list[str]) -> int:
    maximum = 0
    current = 0
    previous = None
    for value in values:
        if value == previous:
            current += 1
        else:
            current = 1
            previous = value
        maximum = max(maximum, current)
    return maximum


def _visual_type(node: str) -> str:
    for prefix in (
        "V_AGENT_",
        "V_TRAIL_",
        "V_CELL_ON_",
        "V_CELL_OFF_",
    ):
        if node.startswith(prefix):
            return prefix[:-1]
    return node


def corpus_metrics(records: list[dict]) -> dict:
    actions = [record["action"] for record in records]
    visited = {tuple(record["pos"]) for record in records}
    visited.add((0, 0))
    visual_types = {
        _visual_type(node)
        for record in records
        for node in record["visual"]
    }
    return {
        "ticks": len(records),
        "action_entropy": round(_entropy(actions), 6),
        "position_coverage": round(len(visited) / (SIZE * SIZE), 6),
        "visual_event_types": len(visual_types),
        "visual_type_names": sorted(visual_types),
        "max_repeated_actions": _repeat_max(actions),
        "action_counts": {
            action: actions.count(action)
            for action in ACTIONS
        },
    }


def corpus_valid(metrics: dict) -> bool:
    return (
        metrics["action_entropy"] >= 1.58
        and metrics["position_coverage"] >= 0.5
        and metrics["visual_event_types"] >= 4
        and metrics["max_repeated_actions"] <= 10
    )


def _make_attempt(
    rng: random.Random,
    ticks: int,
) -> list[dict]:
    world = World(start=(0, 0))
    previous_action = None
    records = []
    for tick in range(1, ticks + 1):
        branch = rng.random()
        if branch < 0.5:
            draw = rng.random()
            action = ACTIONS[int(draw * len(ACTIONS))]
        elif branch < 0.8:
            action = previous_action or "STAY"
        else:
            candidates = []
            for candidate in ACTIONS:
                if candidate == "STAY":
                    target = world.pos
                else:
                    dx, dy = MOVES[candidate]
                    target = (world.pos[0] + dx, world.pos[1] + dy)
                    if not (
                        0 <= target[0] < SIZE
                        and 0 <= target[1] < SIZE
                    ):
                        continue
                if target not in world.trail:
                    candidates.append(candidate)
            if candidates:
                draw = rng.random()
                action = candidates[int(draw * len(candidates))]
            else:
                draw = rng.random()
                action = ACTIONS[int(draw * len(ACTIONS))]

        result = world.step(action)
        proprio = proprio_nodes(
            world.pos,
            previous_action,
            result["result"],
            result["collision"],
            result["trail_new"],
            result["stable"],
        )
        window = sorted({
            a_node(action),
            *proprio,
            *result["visual"],
        })
        records.append({
            "tick": tick,
            "action": action,
            "pos": list(world.pos),
            "visual": result["visual"],
            "proprio": sorted(proprio),
            "window_nodes": window,
            "write_owner": "V5-S3Prime",
            "writes": 1,
        })
        previous_action = action
    return records


def generate_s3_prime(
    seed: int = SEED,
    ticks: int = TICKS,
    max_attempts: int = MAX_ATTEMPTS,
    record_factory=None,
    validator=corpus_valid,
) -> CorpusResult:
    if ticks != TICKS:
        raise ValueError("S3' must contain exactly 300 ticks")
    if max_attempts > MAX_ATTEMPTS:
        raise ValueError("S3' allows at most 5 attempts")
    if record_factory is None:
        record_factory = _make_attempt
    rng = random.Random(seed)
    attempts = []
    for attempt in range(1, max_attempts + 1):
        records = record_factory(rng, ticks)
        metrics = corpus_metrics(records)
        valid = validator(metrics)
        attempts.append({
            "attempt": attempt,
            "metrics": metrics,
            "valid": valid,
        })
        if valid:
            return CorpusResult(
                records=records,
                metrics=metrics,
                attempt=attempt,
                attempts=attempts,
                seed=seed,
            )
    raise CorpusGenerationError(
        f"CORPUS_GENERATION_FAILED: attempts={max_attempts}"
    )


def main() -> None:
    result = generate_s3_prime()
    payload = {
        "seed": result.seed,
        "attempt": result.attempt,
        "attempts": result.attempts,
        "metrics": result.metrics,
        "records": result.records,
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "seed": result.seed,
        "attempt": result.attempt,
        "metrics": result.metrics,
        "records": len(result.records),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

