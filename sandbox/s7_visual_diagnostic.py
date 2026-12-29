"""S7 visual-path diagnostic. No learning code or mechanism repair."""

from __future__ import annotations

import gc
import json
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.event_bus import BrainHalt
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.modules.world import ClosedLoopWorld

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s7_visual_diagnostic.json"
TICKS = 400
SEED = 20261103
START = (5, 5)


def _top5_changes(edge_history: list[dict]) -> dict:
    changes = []
    previous = None
    for row in edge_history:
        current = tuple(row["edges"])
        if previous is not None and current != previous:
            changes.append({
                "tick": row["tick"],
                "timestamp": row["world_tick_timestamp"],
                "before": list(previous),
                "after": list(current),
            })
        previous = current
    unique = {
        tuple(row["edges"])
        for row in edge_history
    }
    frequencies = Counter(
        tuple(row["edges"]) for row in edge_history
    )
    change_ticks = [row["tick"] for row in changes]
    gap_ticks = [1, *change_ticks, TICKS]
    gaps = [
        later - earlier
        for earlier, later in zip(gap_ticks, gap_ticks[1:])
    ]
    return {
        "comparison_count": max(0, len(edge_history) - 1),
        "change_count": len(changes),
        "change_rate": (
            len(changes) / (len(edge_history) - 1)
            if len(edge_history) > 1 else 0.0
        ),
        "unique_top5_sets": len(unique),
        "mean_change_gap_ticks": (
            sum(gaps) / len(gaps) if gaps else None
        ),
        "max_change_gap_ticks": max(gaps) if gaps else None,
        "change_ticks": change_ticks,
        "set_frequency": [
            {"count": count, "edges": list(edges)}
            for edges, count in frequencies.most_common()
        ],
        "changes": changes,
        "series": edge_history,
    }


def _run_case(operator: str, collision_danger_enabled: bool) -> dict:
    gc.collect()
    tracemalloc.start()
    registry = ModuleRegistryV2(
        surprise_operator=operator,
        edge_threshold=1.0,
        chemical_operators=True,
        output_gating=True,
        fixed_glia_parameters={
            "rate_t": 0.5,
            "weight_scale": 1.0,
        },
        workspace_modulation=False,
        enable_workspace=True,
        reflex_action_to_world=True,
        collision_danger_enabled=collision_danger_enabled,
    )
    world = ClosedLoopWorld(start=START, prng_seed=SEED)
    registry.bus.register(world)
    halt = None
    try:
        registry.bus.inject_world_tick(world.observation(1))
        registry.bus.run_until_idle(
            target_world_ticks=TICKS,
            max_simulation_time=1000.0,
        )
    except BrainHalt as caught:
        halt = {"code": caught.code, "message": str(caught)}
    metrics = registry.bus.metrics()
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    logs = registry.workspace.logs
    surprise_ticks = [
        log["tick"] for log in logs
        if log["situation"] == "SURPRISED"
    ]
    reason_counts = dict(Counter(log["reason"] for log in logs))
    surprise_reason_counts = dict(Counter(
        log["reason"] for log in logs
        if log["situation"] == "SURPRISED"
    ))
    retrieval_rows = []
    for row in registry.hippocampus.retrieval_history:
        similarity = row["best_similarity"]
        retrieval_rows.append({
            **row,
            "jaccard_distance": (
                1.0 - similarity if similarity is not None else None
            ),
        })
    danger_ticks = [
        item["tick"] for item in registry.hippocampus.danger_emissions
    ]
    collision_without_danger = [
        row for row in registry.hippocampus.retrieval_history
        if row["collision"] and not row["danger_emitted"]
    ]
    return {
        "operator": operator,
        "collision_danger_enabled": collision_danger_enabled,
        "completed": halt is None and metrics["world_ticks_processed"] == TICKS,
        "halt": halt,
        "bus": metrics,
        "workspace_surprise": {
            "count": len(surprise_ticks),
            "ticks": surprise_ticks,
            "reason_counts": reason_counts,
            "surprise_reason_counts": surprise_reason_counts,
        },
        "danger": {
            "count": len(registry.hippocampus.danger_emissions),
            "ticks": danger_ticks,
            "events": registry.hippocampus.danger_emissions,
            "overlap_with_workspace_surprise": sorted(
                set(danger_ticks) & set(surprise_ticks)
            ),
            "collision_without_danger_count": len(collision_without_danger),
            "action_commands": registry.spine.action_command_history,
            "world_decisions": world.danger_decisions,
        },
        "top5": _top5_changes(registry.retina.edge_history),
        "retrieval": {
            "tick_count": len(retrieval_rows),
            "no_candidate_count": sum(
                row["best_similarity"] is None for row in retrieval_rows
            ),
            "threshold_rejection_count": sum(
                row["threshold"] is not None
                and row["best_similarity"] is not None
                and not row["accepted"]
                for row in retrieval_rows
            ),
            "per_tick": retrieval_rows,
        },
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def run() -> dict:
    a_on = _run_case("predictive", True)
    a_off = _run_case("predictive", False)
    b1_on = _run_case("retrieval", True)
    b1_off = _run_case("retrieval", False)
    return {
        "stage": "S7-VISUAL-DIAGNOSTIC",
        "world_ticks": TICKS,
        "learning_rate_code_added": False,
        "runs": {
            "A_collision_danger_enabled": a_on,
            "A_visual_only": a_off,
            "B1_collision_danger_enabled": b1_on,
            "B1_visual_only": b1_off,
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
