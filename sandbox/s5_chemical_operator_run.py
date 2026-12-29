"""S5: inject bounded Glia chemistry into Spine and Hippocampus."""

from __future__ import annotations

import gc
import json
import tracemalloc
from pathlib import Path

from sandbox.event_bus import BrainHalt
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.s3_operator_run import EDGE_THRESHOLD, _s3_payloads
from sandbox.s4_modulation_run import _summary

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s5_chemical_operators.json"
S4_INPUT = ROOT / "results" / "s4_modulation.json"


def _distribution_rows(rows: list[dict], key: str) -> list[float]:
    return [
        float(row[key])
        for row in rows
        if row.get(key) is not None
    ]


def _run_group(operator: str, payloads: list[dict]) -> dict:
    gc.collect()
    tracemalloc.start()
    registry = ModuleRegistryV2(
        surprise_operator=operator,
        edge_threshold=EDGE_THRESHOLD,
        chemical_operators=True,
    )
    error = None
    try:
        registry.run_s1(payloads)
    except BrainHalt as caught:
        error = {
            "code": caught.code,
            "message": str(caught),
        }
    metrics = registry.bus.metrics()
    metrics["warnings"] = registry.workspace.warnings.as_dict()
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    workspace = registry.workspace
    situations = workspace.situation_counts.as_dict()
    logs = workspace.logs
    valid_logs = [
        log for log in logs
        if log.get("dt") is not None
        and log["dt"] <= 0.2 + 1e-12
    ]
    valid_surprises = sum(
        log["situation"] == "SURPRISED"
        for log in valid_logs
    )
    spine_history = registry.spine.activation_history
    high_weight = [
        row for row in spine_history
        if row["weight_scale"] > 1.5
    ]
    retrieval_history = registry.hippocampus.retrieval_history
    retrieval_thresholds = _distribution_rows(
        retrieval_history,
        "threshold",
    )
    similarities = _distribution_rows(
        retrieval_history,
        "best_similarity",
    )

    return {
        "operator": operator,
        "completed": (
            error is None
            and metrics["world_ticks_processed"] == len(payloads)
        ),
        "error": error,
        "bus": metrics,
        "retina": {
            "active_count_distribution": _summary(
                registry.retina.active_counts
            ),
            "zero_ticks": sum(
                value == 0 for value in registry.retina.active_counts
            ),
            "top5_ticks": sum(
                value == 5 for value in registry.retina.active_counts
            ),
        },
        "workspace": {
            "log_count": len(logs),
            "situation_counts": situations,
            "situation_histogram": {
                situation: round(count / len(logs), 6)
                for situation, count in situations.items()
            } if logs else {},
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
            "no_retrieval_count": sum(
                log.get("reason") == "NO_RETRIEVAL"
                for log in logs
            ),
            "modulation_request_count": workspace.modulation_request_count,
            "modulation_suppressed_count": (
                workspace.modulation_suppressed_count
            ),
            "modulation_request_ticks": [
                log["tick"]
                for log in logs
                if log.get("modulation_requested")
            ],
            "warnings": workspace.warnings.as_dict(),
        },
        "spine_chemistry": {
            "tick_count": len(spine_history),
            "high_weight_tick_count": len(high_weight),
            "top_k_count_distribution": _summary([
                row["top_k_count"] for row in high_weight
            ]),
            "max_activation_distribution": _summary([
                row["max_activation"] for row in high_weight
            ]),
            "mean_activation_distribution": _summary([
                row["mean_activation"] for row in high_weight
            ]),
            "activation_value_gt_1_count": sum(
                value > 1.0
                for row in high_weight
                for value in row["top_k_values"]
            ),
            "activation_value_count": sum(
                len(row["top_k_values"])
                for row in high_weight
            ),
            "all_top_k_values_equal_ticks": sum(
                row["top_k_count"] > 1
                and row["unique_top_k_values"] == 1
                for row in high_weight
            ),
            "last_10_ticks": spine_history[-10:] if error else [],
        },
        "hippocampus_chemistry": {
            "retrieval_event_count": len(retrieval_history),
            "accepted_count": sum(
                row["accepted"] for row in retrieval_history
            ),
            "rejected_by_threshold_count": sum(
                row["threshold"] is not None
                and row["best_similarity"] is not None
                and not row["accepted"]
                for row in retrieval_history
            ),
            "retrieval_threshold_distribution": _summary(
                retrieval_thresholds
            ),
            "best_similarity_distribution": _summary(similarities),
        },
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def run() -> dict:
    payloads = _s3_payloads()
    groups = {
        "A_predictive": _run_group("predictive", payloads),
        "B1_retrieval": _run_group("retrieval", payloads),
    }
    s4 = json.loads(S4_INPUT.read_text(encoding="utf-8"))
    comparison = {}
    for name, group in groups.items():
        comparison[name] = {
            "s4_situation_histogram": (
                s4["groups"][name]["workspace"]["situation_histogram"]
            ),
            "s5_situation_histogram": (
                group["workspace"]["situation_histogram"]
            ),
            "s4_fused_warnings": (
                s4["groups"][name]["workspace"]["warnings"].get(
                    "WORKSPACE_FUSED_WARNING", 0
                )
            ),
            "s5_fused_warnings": (
                group["workspace"]["warnings"].get(
                    "WORKSPACE_FUSED_WARNING", 0
                )
            ),
        }
    return {
        "stage": "S5",
        "world_ticks": len(payloads),
        "edge_threshold": EDGE_THRESHOLD,
        "mapping": {
            "spine": "base_activation * weight_scale (no upper clamp)",
            "hippocampus": (
                "similarity_threshold = 0.5 - (0.5-rate_t) * 0.5"
            ),
            "base_retrieval_threshold": 0.5,
        },
        "groups": groups,
        "comparison_vs_s4": comparison,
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
