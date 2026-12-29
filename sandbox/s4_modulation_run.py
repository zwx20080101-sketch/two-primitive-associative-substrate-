"""S4: same S3 inputs with bounded Workspace -> Glia modulation."""

from __future__ import annotations

import gc
import json
import math
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.s3_operator_run import EDGE_THRESHOLD, _s3_payloads

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s4_modulation.json"


def _quantile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _summary(values: list[float | int]) -> dict:
    if not values:
        return {
            "n": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p99": 0.0,
            "max": 0.0,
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
    output = 0.0
    for count in counts.values():
        probability = count / total
        output -= probability * math.log2(probability)
    return round(output, 6)


def _sample_glial_curve(history: list[dict], world_ticks: list[int]) -> list[dict]:
    ordered = [
        row for row in history
        if isinstance(row.get("tick"), int)
    ]
    curve = []
    cursor = 0
    latest = None
    for target_tick in world_ticks[::10]:
        while cursor < len(ordered) and ordered[cursor]["tick"] <= target_tick:
            latest = ordered[cursor]
            cursor += 1
        if latest is None:
            curve.append({
                "tick": target_tick,
                "source_tick": None,
                "timestamp": None,
                "rate_t": 0.5,
                "weight_scale": 1.0,
                "workspace_bias": {
                    "rate_t": 0.0,
                    "weight_scale": 0.0,
                },
            })
            continue
        curve.append({
            "tick": target_tick,
            "source_tick": latest["tick"],
            "timestamp": latest["timestamp"],
            "rate_t": latest["parameters"]["rate_t"],
            "weight_scale": latest["parameters"]["weight_scale"],
            "workspace_bias": {
                "rate_t": latest["workspace_bias"]["rate_t"],
                "weight_scale": latest["workspace_bias"]["weight_scale"],
            },
        })
    return curve


def _run_group(operator: str, payloads: list[dict]) -> dict:
    gc.collect()
    tracemalloc.start()
    registry = ModuleRegistryV2(
        surprise_operator=operator,
        edge_threshold=EDGE_THRESHOLD,
    )
    metrics = registry.run_s1(payloads)
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    workspace = registry.workspace
    situations = workspace.situation_counts.as_dict()
    logs = workspace.logs
    broadcasts = [log for log in logs if log["broadcast"]]
    dt_samples = workspace.dt_samples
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
    modulation_times = [
        log["timestamp"]
        for log in logs
        if log.get("modulation_requested")
    ]
    modulation_intervals = [
        later - earlier
        for earlier, later in zip(modulation_times, modulation_times[1:])
    ]
    edge_counts = registry.retina.active_counts
    history = registry.glia.parameter_history
    sampled_world_ticks = [payload["tick"] for payload in payloads]
    curve = _sample_glial_curve(history, sampled_world_ticks)
    rate_values = [
        row["parameters"]["rate_t"]
        for row in history
    ]
    scale_values = [
        row["parameters"]["weight_scale"]
        for row in history
    ]
    bound_violations = [
        row for row in history
        if not 0.1 - 1e-12 <= row["parameters"]["rate_t"] <= 0.8 + 1e-12
        or not 0.5 - 1e-12 <= row["parameters"]["weight_scale"] <= 2.0 + 1e-12
    ]

    return {
        "operator": operator,
        "bus": metrics,
        "retina": {
            "active_count_distribution": _summary(edge_counts),
            "zero_ticks": sum(value == 0 for value in edge_counts),
            "top5_ticks": sum(value == 5 for value in edge_counts),
        },
        "workspace": {
            "log_count": len(logs),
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
            "valid_prediction_count": len(valid_logs),
            "valid_surprise_count": valid_surprises,
            "valid_surprise_rate": round(
                valid_surprises / len(valid_logs), 6
            ) if valid_logs else 0.0,
            "valid_surprise_value_distribution": _summary([
                log["surprise_value"] for log in valid_logs
            ]),
            "stale_prediction_count": sum(
                log.get("stale_prediction")
                for log in logs
            ),
            "stale_high_surprise_count": sum(
                log["surprise_value"] > 0.5
                for log in stale_logs
            ),
            "no_retrieval_count": sum(
                log.get("reason") == "NO_RETRIEVAL"
                for log in logs
            ),
            "modulation_request_count": workspace.modulation_request_count,
            "modulation_suppressed_count": (
                workspace.modulation_suppressed_count
            ),
            "min_modulation_interval": (
                round(min(modulation_intervals), 6)
                if modulation_intervals else None
            ),
            "last_modulation_time": workspace.last_modulation_time,
            "refractory_seconds": workspace.MODULATION_REFRACTORY,
            "warnings": workspace.warnings.as_dict(),
        },
        "glia": {
            "history_event_count": len(history),
            "min_rate_t": round(min(rate_values), 6) if rate_values else None,
            "max_weight_scale": (
                round(max(scale_values), 6) if scale_values else None
            ),
            "bound_violations": len(bound_violations),
            "curve_every_10_ticks": curve,
        },
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def run() -> dict:
    payloads = _s3_payloads()
    return {
        "stage": "S4",
        "world_ticks": len(payloads),
        "edge_threshold": EDGE_THRESHOLD,
        "workspace_delta": {
            "rate_t": -0.1,
            "weight_scale": 1.2,
        },
        "refractory_seconds": 1.0,
        "duration_seconds": 5.0,
        "decay_tau_seconds": 2.0,
        "groups": {
            "A_predictive": _run_group("predictive", payloads),
            "B1_retrieval": _run_group("retrieval", payloads),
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
