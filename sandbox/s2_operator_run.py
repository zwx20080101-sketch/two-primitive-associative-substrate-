"""S2 operator-filled multi-brain run over 400 Gate 2 ticks."""

from __future__ import annotations

import gc
import json
import math
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.module_registry_v2 import ModuleRegistryV2

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
OUTPUT = ROOT / "results" / "s2_operators.json"


def _quantile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[max(0, math.ceil(fraction * len(values)) - 1)]


def _summary(values: list[float | int]) -> dict:
    if not values:
        return {
            "n": 0, "mean": 0.0, "p50": 0.0,
            "p90": 0.0, "p99": 0.0, "max": 0.0,
        }
    numeric = [float(value) for value in values]
    return {
        "n": len(numeric),
        "mean": round(sum(numeric) / len(numeric), 6),
        "p50": round(_quantile(numeric, 0.50), 6),
        "p90": round(_quantile(numeric, 0.90), 6),
        "p99": round(_quantile(numeric, 0.99), 6),
        "max": round(max(numeric), 6),
    }


def _entropy(values: list[str]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = len(values)
    result = 0.0
    for count in counts.values():
        p = count / total
        result -= p * math.log2(p)
    return round(result, 6)


def _s2_payloads() -> list[dict]:
    data = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    records = data["records"]
    trail: set[tuple[int, int]] = set()
    payloads = []
    for tick, record in enumerate(records[:601]):
        pos = tuple(record["pos"])
        trail.add(pos)
        if tick < 201:
            continue
        grid = [[0.0 for _ in range(10)] for _ in range(10)]
        for x, y in trail:
            grid[x][y] = 0.5
        grid[pos[0]][pos[1]] = 1.0
        payloads.append({
            "tick": record["tick"],
            "grid": grid,
            "position": list(pos),
            "action": record["action"],
            "flash": "V_COLLISION" in record["visual"],
            "proprio": {
                "nodes": [f"p:{node}" for node in record["proprio"]],
                "summary": {
                    "pos": list(pos),
                    "result": record["result"],
                    "collision": "V_COLLISION" in record["visual"],
                },
            },
        })
    return payloads


def run_group(
    operator: str,
    payloads: list[dict],
    edge_threshold: float = 0.3,
) -> dict:
    gc.collect()
    tracemalloc.start()
    registry = ModuleRegistryV2(
        surprise_operator=operator,
        edge_threshold=edge_threshold,
    )
    metrics = registry.run_s1(payloads)
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    logs = registry.workspace.logs
    situations = registry.workspace.situation_counts.as_dict()
    surprise_count = situations.get("SURPRISED", 0)
    broadcasts = [log for log in logs if log["broadcast"]]
    dt_samples = registry.workspace.dt_samples
    valid_logs = [
        log for log in logs
        if log.get("dt") is not None
        and log["dt"] <= 0.2 + 1e-12
    ]
    stale_logs = [
        log for log in logs
        if log.get("stale_prediction")
    ]
    valid_surprises = sum(
        log["situation"] == "SURPRISED"
        for log in valid_logs
    )
    edge_counts = registry.retina.active_counts
    return {
        "operator": operator,
        "bus": metrics,
        "retina": {
            "active_count_distribution": _summary(edge_counts),
            "candidate_count_distribution": _summary(
                registry.retina.candidate_counts
            ),
            "zero_ticks": sum(value == 0 for value in edge_counts),
            "top5_ticks": sum(value == 5 for value in edge_counts),
        },
        "workspace": {
            "log_count": len(logs),
            "edge_threshold": edge_threshold,
            "surprise_trigger_rate": round(
                surprise_count / len(logs), 6
            ) if logs else 0.0,
            "valid_prediction_count": len(valid_logs),
            "valid_surprise_count": valid_surprises,
            "valid_surprise_rate": round(
                valid_surprises / len(valid_logs), 6
            ) if valid_logs else 0.0,
            "valid_dt_distribution": _summary([
                log["dt"] for log in valid_logs
            ]),
            "valid_surprise_value_distribution": _summary([
                log["surprise_value"] for log in valid_logs
            ]),
            "stale_surprise_amplification": round(
                (surprise_count / len(logs))
                / (valid_surprises / len(valid_logs)),
                6,
            ) if logs and valid_logs and valid_surprises else None,
            "no_retrieval_count": sum(
                log.get("reason") == "NO_RETRIEVAL"
                for log in logs
            ),
            "stale_high_surprise_count": sum(
                log["surprise_value"] > 0.5
                for log in stale_logs
            ),
            "situation_counts": situations,
            "situation_histogram": {
                situation: round(count / len(logs), 6)
                for situation, count in situations.items()
            } if logs else {},
            "broadcast_count": len(broadcasts),
            "broadcast_focus_entropy": _entropy([
                str(log["focus_node"]) for log in broadcasts
            ]),
            "dt_distribution": _summary(dt_samples),
            "dt_within_0_2_rate": round(
                sum(value <= 0.2 + 1e-12 for value in dt_samples)
                / len(dt_samples),
                6,
            ) if dt_samples else 0.0,
            "stale_prediction_count": registry.workspace.warnings.as_dict().get(
                "STALE_PREDICTION", 0
            ),
            "warnings": registry.workspace.warnings.as_dict(),
        },
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def run() -> dict:
    payloads = _s2_payloads()
    return {
        "stage": "S2",
        "world_ticks": len(payloads),
        "groups": {
            "A_predictive": run_group("predictive", payloads),
            "B1_retrieval": run_group("retrieval", payloads),
        },
    }


def main() -> None:
    result = run()
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

