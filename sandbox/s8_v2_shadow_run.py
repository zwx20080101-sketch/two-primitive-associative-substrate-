"""S8-v2: 2000-tick learning run against a same-frame shadow observer."""

from __future__ import annotations

import gc
import json
import math
import statistics
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.event_bus import BrainHalt
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.modules.shadow import ShadowAgent
from sandbox.modules.world import ClosedLoopWorld
from sandbox.s4_modulation_run import _summary

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s8_v2_shadow.json"
TICKS = 2000
PRNG_SEED = 20261103
START = (5, 5)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
MIN_DANGER_SAMPLES = 30
MAX_EVENT_BACKLOG = 1000


def _chi_square_sf_df3(chi2: float) -> float:
    return (
        math.erfc(math.sqrt(chi2 / 2.0))
        + math.sqrt(2.0 * chi2 / math.pi) * math.exp(-chi2 / 2.0)
    )


def _chi_square_two_groups(
    count_a: list[int],
    count_b: list[int],
) -> dict:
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
    if any(total == 0 for total in column_totals):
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
    return {
        "chi2": chi2,
        "df": 3,
        "p_value": _chi_square_sf_df3(chi2),
        "valid": True,
    }


def _uniformity(counts: dict[str, int]) -> dict:
    values = [counts.get(action, 0) for action in ACTIONS]
    total = sum(values)
    if total == 0:
        return {"chi2": None, "df": 3, "p_value": None, "valid": False}
    expected = total / 4.0
    chi2 = sum((value - expected) ** 2 / expected for value in values)
    return {
        "chi2": chi2,
        "df": 3,
        "p_value": _chi_square_sf_df3(chi2),
        "valid": True,
    }


def _weight_snapshots(
    updates: list[dict],
    ticks: int,
) -> tuple[list[dict], bool]:
    snapshots = []
    ordered = sorted(
        updates,
        key=lambda row: (row["tick"], row["timestamp"]),
    )
    cursor = 0
    state: dict[tuple[str, str], float] = {}
    first_cap_tick: dict[tuple[str, str], int] = {}
    for boundary in range(200, ticks + 1, 200):
        while cursor < len(ordered) and ordered[cursor]["tick"] <= boundary:
            row = ordered[cursor]
            key = (row["visual_node"], row["action"])
            state[key] = row["new_weight"]
            if row["new_weight"] >= 10.0 - 1e-12:
                first_cap_tick.setdefault(key, int(row["tick"]))
            cursor += 1
        values = list(state.values())
        nonzero = [value for value in values if value > 0.0]
        snapshots.append({
            "tick": boundary,
            "nonzero_edge_count": len(nonzero),
            "max_weight": max(nonzero) if nonzero else 0.0,
            "variance": (
                statistics.pvariance(nonzero)
                if len(nonzero) > 1 else 0.0
            ),
        })
    saturated = any(
        ticks - first_tick >= 200
        for first_tick in first_cap_tick.values()
    )
    return snapshots, saturated


def _paired_counts(
    action_records: list[dict],
    shadow_decisions: list[dict],
    *,
    low_tick: int,
    high_tick: int,
) -> tuple[dict[str, int], dict[str, int], int]:
    shadow_by_tick = {
        int(row["tick"]): row for row in shadow_decisions
    }
    learning_counts = Counter()
    shadow_counts = Counter()
    paired = 0
    for record in action_records:
        tick = int(record["tick"])
        if (
            record["source"] != "DANGER_RETREAT"
            or not record["moved"]
            or not (low_tick <= tick < high_tick)
        ):
            continue
        shadow = shadow_by_tick.get(tick)
        if shadow is None:
            continue
        learning_counts[record["action"]] += 1
        shadow_counts[shadow["shadow_action"]] += 1
        paired += 1
    return dict(learning_counts), dict(shadow_counts), paired


def run() -> dict:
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
        hebbian_learning=True,
        learned_action_selection=True,
        stdp_seed=PRNG_SEED,
        shadow_observer=True,
    )
    world = ClosedLoopWorld(
        start=START,
        prng_seed=PRNG_SEED,
        max_ticks=TICKS,
        learned_action_selection=True,
        emit_action_done=True,
    )
    shadow = ShadowAgent(seed=PRNG_SEED)
    registry.bus.register(world)
    registry.bus.register(shadow)

    halt = None
    try:
        registry.bus.inject_world_tick(world.observation(1))
        registry.bus.run_until_idle(
            target_world_ticks=TICKS,
            max_simulation_time=1000.0,
        )
    except BrainHalt as caught:
        halt = {
            "code": caught.code,
            "message": str(caught),
        }

    metrics = registry.bus.metrics()
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    learning_counts, shadow_counts, paired_count = _paired_counts(
        world.action_records,
        shadow.decisions,
        low_tick=1,
        high_tick=TICKS + 1,
    )
    first_counts_l, first_counts_s, first_paired = _paired_counts(
        world.action_records,
        shadow.decisions,
        low_tick=1,
        high_tick=1001,
    )
    last_counts_l, last_counts_s, last_paired = _paired_counts(
        world.action_records,
        shadow.decisions,
        low_tick=1001,
        high_tick=TICKS + 1,
    )
    learning_vector = [
        learning_counts.get(action, 0) for action in ACTIONS
    ]
    shadow_vector = [
        shadow_counts.get(action, 0) for action in ACTIONS
    ]
    global_stats = _chi_square_two_groups(
        learning_vector,
        shadow_vector,
    )
    first_stats = _chi_square_two_groups(
        [first_counts_l.get(a, 0) for a in ACTIONS],
        [first_counts_s.get(a, 0) for a in ACTIONS],
    )
    last_stats = _chi_square_two_groups(
        [last_counts_l.get(a, 0) for a in ACTIONS],
        [last_counts_s.get(a, 0) for a in ACTIONS],
    )
    shadow_all_counts = Counter(
        row["shadow_action"] for row in shadow.decisions
    )
    shadow_uniformity = _uniformity(shadow_all_counts)
    shadow_action_commands = sum(
        row.source_module == "ShadowAgent"
        and row.topic == "spine.action_command"
        for row in registry.bus.trace
    )
    shadow_world_updates = sum(
        row.source_module == "ShadowAgent"
        and row.topic == "world.update"
        for row in registry.bus.trace
    )

    weight_snapshots, weight_saturation = _weight_snapshots(
        registry.spine.action_weight_updates,
        TICKS,
    )
    first_cap_tick = {}
    last_change_tick = {}
    for row in registry.spine.action_weight_updates:
        key = (row["visual_node"], row["action"])
        last_change_tick[key] = int(row["tick"])
        if row["new_weight"] >= registry.spine.W_MAX - 1e-12:
            first_cap_tick.setdefault(key, int(row["tick"]))
    saturated_edges = [
        {
            "visual_node": node,
            "action": action,
            "first_cap_tick": reached_tick,
            "last_change_tick": last_change_tick.get(
                (node, action),
                reached_tick,
            ),
            "unchanged_ticks": TICKS - last_change_tick.get(
                (node, action),
                reached_tick,
            ),
        }
        for (node, action), reached_tick in first_cap_tick.items()
        if TICKS - reached_tick >= 200
    ]
    nonzero_weights = {
        key: value
        for key, value in registry.spine.action_weights.items()
        if value > 0.0
    }
    top_edges = sorted(
        nonzero_weights.items(),
        key=lambda item: (-item[1], item[0]),
    )[:5]
    top_edge_history = []
    for (node, action), final_weight in top_edges:
        updates = [
            row for row in registry.spine.action_weight_updates
            if row["visual_node"] == node and row["action"] == action
        ]
        top_edge_history.append({
            "visual_node": node,
            "action": action,
            "final_weight": final_weight,
            "updates": updates,
        })
    update_deltas = [
        row["new_weight"] - row["previous_weight"]
        for row in registry.spine.action_weight_updates
    ]

    learning_danger_decisions = len(registry.spine.action_command_history)
    shadow_danger_decisions = len(shadow.decisions)
    enough_samples = (
        learning_danger_decisions >= MIN_DANGER_SAMPLES
        and shadow_danger_decisions >= MIN_DANGER_SAMPLES
    )
    bus_halt = halt is not None
    weights_present = bool(nonzero_weights)
    max_weight = max(nonzero_weights.values(), default=0.0)
    pass_statistics = (
        enough_samples
        and global_stats["valid"]
        and global_stats["p_value"] is not None
        and global_stats["p_value"] < 0.05
    )
    if bus_halt:
        status = "HALT"
    elif not enough_samples:
        status = "HALT"
        halt = {
            "code": "INSUFFICIENT_DANGER_SAMPLES",
            "message": (
                f"learning={learning_danger_decisions}, "
                f"shadow={shadow_danger_decisions}, "
                f"minimum={MIN_DANGER_SAMPLES}"
            ),
        }
    elif not weights_present:
        status = "FAIL"
    elif max_weight > registry.spine.W_MAX + 1e-12:
        status = "FAIL"
    elif not pass_statistics:
        status = "FAIL"
    else:
        status = "PASS"

    return {
        "stage": "S8-v2",
        "world_ticks": TICKS,
        "prng_seed": PRNG_SEED,
        "max_event_backlog": MAX_EVENT_BACKLOG,
        "status": status,
        "halt": halt,
        "samples": {
            "learning_danger_decisions": learning_danger_decisions,
            "shadow_danger_decisions": shadow_danger_decisions,
            "paired_direction_samples": paired_count,
        },
        "statistics": {
            "global": {
                "learning_counts": dict(zip(ACTIONS, learning_vector)),
                "shadow_counts": dict(zip(ACTIONS, shadow_vector)),
                **global_stats,
            },
            "ticks_1_1000": {
                "learning_counts": first_counts_l,
                "shadow_counts": first_counts_s,
                "paired_count": first_paired,
                **first_stats,
            },
            "ticks_1001_2000": {
                "learning_counts": last_counts_l,
                "shadow_counts": last_counts_s,
                "paired_count": last_paired,
                **last_stats,
            },
            "shadow_uniformity": {
                "counts": {
                    action: shadow_all_counts.get(action, 0)
                    for action in ACTIONS
                },
                **shadow_uniformity,
            },
        },
        "learning": {
            "danger_move_count": len([
                row for row in world.action_records
                if row["source"] == "DANGER_RETREAT" and row["moved"]
            ]),
            "random_move_count": world.random_move_count,
            "stuck_at_boundary_count": world.stuck_at_boundary_count,
            "stuck_at_center_count": world.stuck_at_center_count,
            "effective_retreat_rate": (
                world.danger_move_count / learning_danger_decisions
                if learning_danger_decisions else None
            ),
            "weight_update_count": len(
                registry.spine.action_weight_updates
            ),
            "nonzero_weight_edge_count": len(nonzero_weights),
            "weight_distribution": _summary(
                list(nonzero_weights.values())
            ),
            "weight_pvariance": (
                statistics.pvariance(list(nonzero_weights.values()))
                if len(nonzero_weights) > 1 else 0.0
            ),
            "minimum_update_delta": (
                min(update_deltas) if update_deltas else None
            ),
            "maximum_update_delta": (
                max(update_deltas) if update_deltas else None
            ),
            "updates_non_decreasing": all(
                delta >= 0.0 for delta in update_deltas
            ),
            "weight_snapshots_every_200_ticks": weight_snapshots,
            "weight_saturation": weight_saturation,
            "saturated_edges": saturated_edges,
            "warnings": (
                ["WEIGHT_SATURATION"] if weight_saturation else []
            ),
            "top_5_edge_histories": top_edge_history,
            "learning_rate_history": registry.spine.learning_rate_history,
            "direction_choice_history": (
                registry.spine.direction_choice_history
            ),
        },
        "shadow": {
            "snapshot_count": len(shadow.snapshots),
            "snapshot_at_decision_count": sum(
                row["snapshot_timestamp"] is not None
                for row in shadow.decisions
            ),
            "decision_count": len(shadow.decisions),
            "action_command_count": shadow_action_commands,
            "world_update_count": shadow_world_updates,
            "records": shadow.decisions,
        },
        "bus": metrics,
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def main() -> None:
    result = run()
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] == "HALT":
        raise BrainHalt(
            result["halt"]["code"],
            result["halt"]["message"],
        )


if __name__ == "__main__":
    main()
