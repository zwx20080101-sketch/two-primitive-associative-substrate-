"""S8: compare frozen action weights against STDP/WTA learning."""

from __future__ import annotations

import gc
import json
import math
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.event_bus import BrainHalt
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.modules.world import ClosedLoopWorld
from sandbox.s4_modulation_run import _summary

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s8_hebbian.json"
TICKS = 400
PRNG_SEED = 20261103
START = (5, 5)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
MIN_DANGER_SAMPLES = 30


def _chi_square_df3(count_a: list[int], count_b: list[int]) -> dict:
    total_a = sum(count_a)
    total_b = sum(count_b)
    total = total_a + total_b
    if total_a == 0 or total_b == 0:
        return {
            "chi2": None,
            "df": 3,
            "p_value": None,
            "valid": False,
        }
    column_totals = [
        left + right for left, right in zip(count_a, count_b)
    ]
    if any(value == 0 for value in column_totals):
        return {
            "chi2": None,
            "df": 3,
            "p_value": None,
            "valid": False,
        }
    chi2 = 0.0
    for left, right, column_total in zip(
        count_a,
        count_b,
        column_totals,
    ):
        expected_left = total_a * column_total / total
        expected_right = total_b * column_total / total
        chi2 += (left - expected_left) ** 2 / expected_left
        chi2 += (right - expected_right) ** 2 / expected_right
    # Survival probability for chi-square with three degrees of freedom.
    p_value = (
        math.erfc(math.sqrt(chi2 / 2.0))
        + math.sqrt(2.0 * chi2 / math.pi) * math.exp(-chi2 / 2.0)
    )
    return {
        "chi2": chi2,
        "df": 3,
        "p_value": p_value,
        "valid": True,
    }


def _run_case(*, learning_enabled: bool) -> dict:
    gc.collect()
    tracemalloc.start()
    registry = ModuleRegistryV2(
        surprise_operator="predictive",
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
        hebbian_learning=learning_enabled,
        learned_action_selection=True,
        stdp_seed=PRNG_SEED,
    )
    world = ClosedLoopWorld(
        start=START,
        prng_seed=PRNG_SEED,
        max_ticks=TICKS,
        learned_action_selection=True,
        emit_action_done=learning_enabled,
    )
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

    danger_rows = [
        row for row in world.action_records
        if row["source"] == "DANGER_RETREAT" and row["moved"]
    ]
    direction_counts = Counter(row["action"] for row in danger_rows)
    danger_decisions = len(registry.spine.action_command_history)
    weight_rows = [
        {
            "visual_node": node,
            "action": action,
            "weight": weight,
        }
        for (node, action), weight in sorted(
            registry.spine.action_weights.items()
        )
        if weight > 0.0
    ]
    weights = [row["weight"] for row in weight_rows]
    update_values = [
        row["new_weight"] - row["previous_weight"]
        for row in registry.spine.action_weight_updates
    ]
    choice_counts = Counter(
        row["mode"] for row in registry.spine.direction_choice_history
    )
    return {
        "learning_enabled": learning_enabled,
        "completed": halt is None and metrics["world_ticks_processed"] == TICKS,
        "halt": halt,
        "bus": metrics,
        "danger": {
            "decision_count": danger_decisions,
            "movement_count": len(danger_rows),
            "direction_counts": {
                action: direction_counts.get(action, 0)
                for action in ACTIONS
            },
            "direction_histogram": {
                action: (
                    direction_counts.get(action, 0) / len(danger_rows)
                    if danger_rows else 0.0
                )
                for action in ACTIONS
            },
            "stuck_at_boundary_count": world.stuck_at_boundary_count,
            "stuck_at_center_count": world.stuck_at_center_count,
            "effective_retreat_rate": (
                len(danger_rows) / danger_decisions
                if danger_decisions else None
            ),
            "danger_trigger_rate_per_tick": danger_decisions / TICKS,
            "danger_action_share": (
                len(danger_rows) / (
                    world.random_move_count + world.danger_move_count
                )
                if (world.random_move_count + world.danger_move_count)
                else None
            ),
            "choice_modes": dict(choice_counts),
            "weighted_choice_rate": (
                choice_counts.get("WEIGHTED_ARGMAX", 0) / danger_decisions
                if danger_decisions else None
            ),
        },
        "actions": {
            "total_move_count": (
                world.random_move_count + world.danger_move_count
            ),
            "random_move_count": world.random_move_count,
            "danger_move_count": world.danger_move_count,
            "coverage": {
                "unique_positions": len({
                    tuple(row["pos_after"])
                    for row in world.action_records
                    if row["moved"]
                }),
                "denominator": (
                    world.random_move_count + world.danger_move_count
                ),
            },
            "trajectory": [
                {
                    "tick": row["tick"],
                    "action": row["action"],
                    "source": row["source"],
                    "pos_before": row["pos_before"],
                    "pos_after": row["pos_after"],
                    "moved": row["moved"],
                }
                for row in world.action_records
            ],
        },
        "hebbian": {
            "delta_pool": registry.spine.DELTA_POOL,
            "w_max": registry.spine.W_MAX,
            "visual_cache_seconds": registry.spine.VISUAL_CACHE_SECONDS,
            "weight_update_count": len(registry.spine.action_weight_updates),
            "nonzero_weight_count": len(weight_rows),
            "weight_distribution": _summary(weights),
            "minimum_update_delta": (
                min(update_values) if update_values else None
            ),
            "maximum_update_delta": (
                max(update_values) if update_values else None
            ),
            "nonzero_weights": weight_rows,
            "learning_rate_history": registry.spine.learning_rate_history,
            "direction_choice_history": (
                registry.spine.direction_choice_history
            ),
        },
        "workspace": {
            "situation_counts": (
                registry.workspace.situation_counts.as_dict()
                if registry.workspace else {}
            ),
            "warnings": (
                registry.workspace.warnings.as_dict()
                if registry.workspace else {}
            ),
        },
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def run() -> dict:
    baseline = _run_case(learning_enabled=False)
    learning = _run_case(learning_enabled=True)
    enough_samples = (
        baseline["danger"]["decision_count"] >= MIN_DANGER_SAMPLES
        and learning["danger"]["decision_count"] >= MIN_DANGER_SAMPLES
    )
    direction_counts_baseline = [
        baseline["danger"]["direction_counts"][action]
        for action in ACTIONS
    ]
    direction_counts_learning = [
        learning["danger"]["direction_counts"][action]
        for action in ACTIONS
    ]
    statistics = (
        _chi_square_df3(
            direction_counts_baseline,
            direction_counts_learning,
        )
        if enough_samples
        else {
            "chi2": None,
            "df": 3,
            "p_value": None,
            "valid": False,
            "reason": "INSUFFICIENT_DANGER_SAMPLES",
        }
    )
    status = "FAIL"
    halt = None
    if baseline["halt"] is not None or learning["halt"] is not None:
        status = "FAIL"
    elif not enough_samples:
        status = "HALT"
        halt = "INSUFFICIENT_DANGER_SAMPLES"
    elif statistics["valid"] and statistics["p_value"] < 0.05:
        status = "PASS"
    return {
        "stage": "S8",
        "world_ticks": TICKS,
        "prng_seed": PRNG_SEED,
        "method": {
            "surprise_source": (
                "Hippocampus visual_distance = 1 - best_similarity"
            ),
            "delta_pool": 1.0,
            "w_max": 10.0,
            "visual_cache_seconds": 0.5,
            "min_danger_samples": MIN_DANGER_SAMPLES,
            "chi_square_alpha": 0.05,
        },
        "baseline": baseline,
        "learning": learning,
        "statistics": {
            "test": "Pearson chi-square",
            "actions": list(ACTIONS),
            "baseline_counts": direction_counts_baseline,
            "learning_counts": direction_counts_learning,
            **statistics,
        },
        "first_action_divergence_tick": next(
            (
                left["tick"]
                for left, right in zip(
                    baseline["actions"]["trajectory"],
                    learning["actions"]["trajectory"],
                )
                if left != right
            ),
            None,
        ),
        "status": status,
        "halt": halt,
    }


def main() -> None:
    result = run()
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] == "HALT":
        raise BrainHalt(result["halt"])


if __name__ == "__main__":
    main()
