"""S6: isolate source changes and gate Spine output by chemical rate_t."""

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
OUTPUT = ROOT / "results" / "s6_ablation.json"
S4_INPUT = ROOT / "results" / "s4_modulation.json"
S5_INPUT = ROOT / "results" / "s5_chemical_operators.json"


def _gate_stats(rows: list[dict]) -> dict:
    return {
        "tick_count": len(rows),
        "pre_gate_count_distribution": _summary([
            row["pre_gate_count"] for row in rows
        ]),
        "post_gate_count_distribution": _summary([
            row["post_gate_count"] for row in rows
        ]),
        "top_k_count_distribution": _summary([
            row["top_k_count"] for row in rows
        ]),
        "filtered_by_rate_count_distribution": _summary([
            row["filtered_by_rate_count"] for row in rows
        ]),
        "weak_survivor_count_distribution": _summary([
            row["weak_survivor_count"] for row in rows
        ]),
        "pre_gate_total": sum(row["pre_gate_count"] for row in rows),
        "post_gate_total": sum(row["post_gate_count"] for row in rows),
        "top_k_total": sum(row["top_k_count"] for row in rows),
        "filtered_total": sum(
            row["filtered_by_rate_count"] for row in rows
        ),
        "weak_survivor_total": sum(
            row["weak_survivor_count"] for row in rows
        ),
    }


def _run_group(
    operator: str,
    payloads: list[dict],
    *,
    chemical_operators: bool,
    spine_chemical: bool,
    hippocampus_input_source: str,
    hippocampus_rate_threshold: bool,
    output_gating: bool,
    fixed_glia_parameters: dict | None = None,
) -> dict:
    gc.collect()
    tracemalloc.start()
    registry = ModuleRegistryV2(
        surprise_operator=operator,
        edge_threshold=EDGE_THRESHOLD,
        chemical_operators=chemical_operators,
        spine_chemical=spine_chemical,
        hippocampus_input_source=hippocampus_input_source,
        hippocampus_rate_threshold=hippocampus_rate_threshold,
        output_gating=output_gating,
        fixed_glia_parameters=fixed_glia_parameters,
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
    alert_rows = [
        row for row in spine_history
        if row["rate_t"] < 0.45
    ]
    nonalert_rows = [
        row for row in spine_history
        if row["rate_t"] >= 0.45
    ]
    return {
        "operator": operator,
        "completed": (
            error is None
            and metrics["world_ticks_processed"] == len(payloads)
        ),
        "error": error,
        "config": {
            "chemical_operators": chemical_operators,
            "spine_chemical": spine_chemical,
            "hippocampus_input_source": hippocampus_input_source,
            "hippocampus_rate_threshold": hippocampus_rate_threshold,
            "output_gating": output_gating,
            "fixed_glia_parameters": fixed_glia_parameters,
        },
        "bus": metrics,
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
        "spine": {
            "rate_t_distribution": _summary([
                row["rate_t"] for row in spine_history
            ]),
            "weight_scale_distribution": _summary([
                row["weight_scale"] for row in spine_history
            ]),
            "all_ticks": _gate_stats(spine_history),
            "rate_below_0_45": _gate_stats(alert_rows),
            "rate_at_least_0_45": _gate_stats(nonalert_rows),
            "last_10_ticks": spine_history[-10:] if error else [],
        },
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def run() -> dict:
    payloads = _s3_payloads()
    controls = {
        "A_weight2_raw_retina": _run_group(
            "predictive",
            payloads,
            chemical_operators=False,
            spine_chemical=True,
            hippocampus_input_source="retina",
            hippocampus_rate_threshold=False,
            output_gating=False,
            fixed_glia_parameters={
                "rate_t": 0.5,
                "weight_scale": 2.0,
            },
        ),
        "B_weight1_spine_topk": _run_group(
            "predictive",
            payloads,
            chemical_operators=False,
            spine_chemical=True,
            hippocampus_input_source="spine_topk",
            hippocampus_rate_threshold=False,
            output_gating=False,
            fixed_glia_parameters={
                "rate_t": 0.5,
                "weight_scale": 1.0,
            },
        ),
    }
    groups = {
        "A_predictive": _run_group(
            "predictive",
            payloads,
            chemical_operators=True,
            spine_chemical=True,
            hippocampus_input_source="spine_topk",
            hippocampus_rate_threshold=True,
            output_gating=True,
        ),
        "B1_retrieval": _run_group(
            "retrieval",
            payloads,
            chemical_operators=True,
            spine_chemical=True,
            hippocampus_input_source="spine_topk",
            hippocampus_rate_threshold=True,
            output_gating=True,
        ),
    }
    s4 = json.loads(S4_INPUT.read_text(encoding="utf-8"))
    s5 = json.loads(S5_INPUT.read_text(encoding="utf-8"))
    return {
        "stage": "S6",
        "world_ticks": len(payloads),
        "edge_threshold": EDGE_THRESHOLD,
        "control_definitions": {
            "A_weight2_raw_retina": (
                "raw Retina edges to Hippocampus; fixed rate_t=0.5, "
                "weight_scale=2.0; output gate off"
            ),
            "B_weight1_spine_topk": (
                "Spine top-K to Hippocampus; fixed rate_t=0.5, "
                "weight_scale=1.0; output gate off"
            ),
        },
        "controls": controls,
        "groups": groups,
        "comparison": {
            "s4_A_situation": (
                s4["groups"]["A_predictive"]["workspace"][
                    "situation_histogram"
                ]
            ),
            "s5_A_situation": (
                s5["groups"]["A_predictive"]["workspace"][
                    "situation_histogram"
                ]
            ),
            "s6_A_situation": (
                groups["A_predictive"]["workspace"]["situation_histogram"]
            ),
            "s4_B1_situation": (
                s4["groups"]["B1_retrieval"]["workspace"][
                    "situation_histogram"
                ]
            ),
            "s5_B1_situation": (
                s5["groups"]["B1_retrieval"]["workspace"][
                    "situation_histogram"
                ]
            ),
            "s6_B1_situation": (
                groups["B1_retrieval"]["workspace"]["situation_histogram"]
            ),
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
