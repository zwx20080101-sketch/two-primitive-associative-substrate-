"""S9: phase-shift adaptation with delay-validated three-factor Hebbian learning."""

from __future__ import annotations

import gc
import json
import math
import re
import statistics
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.event_bus import BrainHalt
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.modules.shadow import ShadowAgent
from sandbox.modules.world import ClosedLoopWorld
from sandbox.s4_modulation_run import _summary
from sandbox.s8_v2_shadow_run import _uniformity

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s9_three_factor.json"
TICKS = 2000
SHIFT_TICK = 1000
SEED = 20261103
START = (5, 5)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
MIN_PUBLIC_NODE_ACTIVATIONS = 10
MIN_PHASE2_DANGER = 30
V_NODE_PATTERN = re.compile(r"^v:V_EDGE_\d_\d$")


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
    columns = [left + right for left, right in zip(count_a, count_b)]
    if any(value == 0 for value in columns):
        return {
            "chi2": None,
            "df": 3,
            "p_value": None,
            "valid": False,
        }
    chi2 = 0.0
    for left, right, column in zip(count_a, count_b, columns):
        expected_left = total_a * column / total
        expected_right = total_b * column / total
        chi2 += (left - expected_left) ** 2 / expected_left
        chi2 += (right - expected_right) ** 2 / expected_right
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


def _run_closed_loop(
    *,
    learning_enabled: bool,
    tracked_visual_node: str | None = None,
    with_shadow: bool = False,
) -> dict:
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
        exploration_rate=0.1,
        stdp_seed=SEED,
        tracked_visual_node=tracked_visual_node,
        shadow_observer=with_shadow,
        three_factor_learning=learning_enabled,
    )
    world = ClosedLoopWorld(
        start=START,
        prng_seed=SEED,
        max_ticks=TICKS,
        learned_action_selection=True,
        emit_action_done=learning_enabled,
        phase_shift_tick=SHIFT_TICK,
        phase1_hazard_row=9,
        phase2_hazard_row=0,
    )
    shadow = ShadowAgent(seed=SEED + 2) if with_shadow else None
    registry.bus.register(world)
    if shadow is not None:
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
    return {
        "registry": registry,
        "world": world,
        "shadow": shadow,
        "halt": halt,
        "metrics": metrics,
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def _node_activation_counts(spine) -> dict[str, dict[str, int]]:
    counts = {1: Counter(), 2: Counter()}
    for row in spine.activation_history:
        phase = 1 if int(row["tick"]) <= SHIFT_TICK else 2
        for node in row["top_k_nodes"]:
            if V_NODE_PATTERN.match(node):
                counts[phase][node] += 1
    nodes = set(counts[1]) | set(counts[2])
    return {
        node: {
            "phase1": counts[1][node],
            "phase2": counts[2][node],
        }
        for node in sorted(nodes)
    }


def _select_public_node(scan_run: dict) -> tuple[str | None, list[dict]]:
    counts = _node_activation_counts(scan_run["registry"].spine)
    candidates = []
    for node, row in counts.items():
        if (
            row["phase1"] > MIN_PUBLIC_NODE_ACTIVATIONS
            and row["phase2"] > MIN_PUBLIC_NODE_ACTIVATIONS
        ):
            candidates.append({
                "node": node,
                "phase1_activations": row["phase1"],
                "phase2_activations": row["phase2"],
                "minimum": min(row["phase1"], row["phase2"]),
                "total": row["phase1"] + row["phase2"],
            })
    candidates.sort(
        key=lambda row: (
            -row["minimum"],
            -row["total"],
            row["node"],
        )
    )
    return (
        candidates[0]["node"] if candidates else None,
        candidates,
    )


def _weight_at(
    updates: list[dict],
    node: str,
    action: str,
    tick: int,
) -> tuple[float, int | None]:
    value = 0.0
    last_tick = None
    for row in sorted(
        updates,
        key=lambda item: (item["tick"], item["timestamp"]),
    ):
        if row["tick"] > tick:
            break
        if row["visual_node"] == node and row["action"] == action:
            value = row["new_weight"]
            last_tick = int(row["tick"])
    return value, last_tick


def _tracked_snapshots(
    updates: list[dict],
    node: str,
) -> list[dict]:
    snapshots = []
    for boundary in range(200, TICKS + 1, 200):
        up, up_tick = _weight_at(updates, node, "UP", boundary)
        down, down_tick = _weight_at(updates, node, "DOWN", boundary)
        snapshots.append({
            "tick": boundary,
            "up_weight": up,
            "down_weight": down,
            "up_last_updated_tick": up_tick,
            "down_last_updated_tick": down_tick,
        })
    return snapshots


def _phase_preference(
    choices: list[dict],
    low_tick: int,
    high_tick: int,
) -> dict:
    rows = [
        row for row in choices
        if low_tick <= int(row["tick"]) <= high_tick
    ]
    counts = Counter(row["chosen_action"] for row in rows)
    return {
        "tick_range": [low_tick, high_tick],
        "decision_count": len(rows),
        "counts": {
            action: counts.get(action, 0) for action in ACTIONS
        },
        "proportions": {
            action: (
                counts.get(action, 0) / len(rows) if rows else 0.0
            )
            for action in ACTIONS
        },
    }


def _shadow_comparison(
    action_records: list[dict],
    shadow_decisions: list[dict],
) -> dict:
    shadow_by_tick = {
        int(row["tick"]): row for row in shadow_decisions
    }
    learning_counts = Counter()
    shadow_counts = Counter()
    paired = 0
    for record in action_records:
        tick = int(record["tick"])
        if record["source"] != "DANGER_RETREAT" or not record["moved"]:
            continue
        shadow = shadow_by_tick.get(tick)
        if shadow is None:
            continue
        learning_counts[record["action"]] += 1
        shadow_counts[shadow["shadow_action"]] += 1
        paired += 1
    return {
        "paired_count": paired,
        "learning_counts": {
            action: learning_counts.get(action, 0) for action in ACTIONS
        },
        "shadow_counts": {
            action: shadow_counts.get(action, 0) for action in ACTIONS
        },
    }


def _top_edge_evolution(
    weights: dict[tuple[str, str], float],
    updates: list[dict],
) -> list[dict]:
    output = []
    for (node, action), final_weight in sorted(
        weights.items(),
        key=lambda item: (-item[1], item[0]),
    )[:5]:
        output.append({
            "visual_node": node,
            "action": action,
            "final_weight": final_weight,
            "updates": [
                row for row in updates
                if row["visual_node"] == node
                and row["action"] == action
            ],
        })
    return output


def run() -> dict:
    scan = _run_closed_loop(learning_enabled=False)
    selected_node, candidates = _select_public_node(scan)
    if selected_node is None:
        halt = scan["halt"] or {
            "code": "PUBLIC_NODE_NOT_FOUND",
            "message": "no visual node exceeded 10 activations in both phases",
        }
        return {
            "stage": "S9",
            "world_ticks": TICKS,
            "status": "HALT",
            "halt": halt,
            "scan": {
                "completed": scan["halt"] is None,
                "halt": scan["halt"],
                "candidates": candidates,
                "memory_peak_mib": scan["memory_peak_mib"],
            },
        }

    learned = _run_closed_loop(
        learning_enabled=True,
        tracked_visual_node=selected_node,
        with_shadow=True,
    )
    registry = learned["registry"]
    world = learned["world"]
    shadow = learned["shadow"]
    spine = registry.spine

    final_node_counts = _node_activation_counts(spine).get(
        selected_node,
        {"phase1": 0, "phase2": 0},
    )
    phase2_danger = sum(
        int(row["tick"]) > SHIFT_TICK
        for row in spine.action_command_history
    )
    phase1_pref = _phase_preference(
        spine.direction_choice_history,
        801,
        SHIFT_TICK,
    )
    phase2_pref = _phase_preference(
        spine.direction_choice_history,
        1801,
        TICKS,
    )
    phase2_early = _phase_preference(
        spine.direction_choice_history,
        SHIFT_TICK + 1,
        1200,
    )
    old_polarization_rate = (
        phase2_early["proportions"]["UP"]
        if phase2_early["decision_count"] else None
    )

    moved_by_tick = {
        int(row["tick"]): row
        for row in world.action_records
        if row["source"] == "DANGER_RETREAT" and row["moved"]
    }
    first_explore_down = next(
        (
            int(row["tick"])
            for row in spine.direction_choice_history
            if int(row["tick"]) > SHIFT_TICK
            and row["mode"] == "EXPLORE_RANDOM"
            and row["chosen_action"] == "DOWN"
            and row["tick"] in moved_by_tick
        ),
        None,
    )
    selection_crossover = None
    for row in spine.direction_choice_history:
        tick = int(row["tick"])
        if tick <= SHIFT_TICK or tick not in moved_by_tick:
            continue
        weights = row.get("tracked_weights", {})
        last_updated = row.get("tracked_last_updated_tick", {})
        up_weight = float(weights.get("UP", 0.0))
        down_weight = float(weights.get("DOWN", 0.0))
        down_is_at_least = down_weight >= up_weight and down_weight > 0.0
        tie_resolved_by_newer = (
            down_weight > up_weight
            or int(last_updated.get("DOWN", -10**9))
            > int(last_updated.get("UP", -10**9))
        )
        if (
            down_is_at_least
            and tie_resolved_by_newer
            and row["chosen_action"] == "DOWN"
        ):
            selection_crossover = {
                "tick": tick,
                "up_weight": up_weight,
                "down_weight": down_weight,
                "up_last_updated_tick": last_updated.get("UP"),
                "down_last_updated_tick": last_updated.get("DOWN"),
                "action": row["chosen_action"],
                "mode": row["mode"],
            }
            break

    updates = spine.action_weight_updates
    snapshots = _tracked_snapshots(updates, selected_node)
    nonzero_weights = {
        key: value for key, value in spine.action_weights.items()
        if value > 0.0
    }
    final_up = spine.action_weights.get((selected_node, "UP"), 0.0)
    final_down = spine.action_weights.get((selected_node, "DOWN"), 0.0)
    phase1_end_up, phase1_end_up_tick = _weight_at(
        updates, selected_node, "UP", SHIFT_TICK
    )
    phase1_end_down, phase1_end_down_tick = _weight_at(
        updates, selected_node, "DOWN", SHIFT_TICK
    )

    comparison = _shadow_comparison(
        world.action_records,
        shadow.decisions if shadow else [],
    )
    learning_vector = [
        comparison["learning_counts"][action] for action in ACTIONS
    ]
    shadow_vector = [
        comparison["shadow_counts"][action] for action in ACTIONS
    ]
    comparison_stats = _chi_square_two_groups(
        learning_vector,
        shadow_vector,
    )

    first_dopamine = next(
        (
            row for row in spine.dopamine_history
            if row["dopamine"] == 1.0
        ),
        None,
    )
    weight_saturation = any(
        weight >= spine.W_MAX - 1e-12
        for weight in nonzero_weights.values()
    )
    status = "PASS"
    halt = None
    if scan["halt"] is not None or learned["halt"] is not None:
        status = "HALT"
        halt = scan["halt"] or learned["halt"]
    elif phase2_danger < MIN_PHASE2_DANGER:
        status = "HALT"
        halt = {
            "code": "INSUFFICIENT_DANGER_SAMPLES",
            "message": f"phase2={phase2_danger}, minimum={MIN_PHASE2_DANGER}",
        }
    elif (
        final_node_counts["phase1"] <= MIN_PUBLIC_NODE_ACTIVATIONS
        or final_node_counts["phase2"] <= MIN_PUBLIC_NODE_ACTIVATIONS
    ):
        status = "HALT"
        halt = {
            "code": "PUBLIC_NODE_INACTIVE_IN_PHASE",
            "message": str(final_node_counts),
        }
    elif phase1_end_down >= phase1_end_up:
        status = "FAIL"
    elif selection_crossover is None:
        status = "FAIL"
    elif any(
        row["delta"] < 0.0
        or row["new_weight"] > spine.W_MAX + 1e-12
        for row in updates
    ):
        status = "FAIL"

    return {
        "stage": "S9",
        "world_ticks": TICKS,
        "seed": SEED,
        "status": status,
        "halt": halt,
        "method": {
            "phase1": {
                "ticks": [1, 1000],
                "hazard_row": 9,
                "safe_direction": "UP",
            },
            "phase2": {
                "ticks": [1001, 2000],
                "hazard_row": 0,
                "safe_direction": "DOWN",
            },
            "exploration_rate": 0.1,
            "visual_cache_seconds": 0.5,
            "delta_pool": 1.0,
            "w_max": 10.0,
            "dopamine_threshold": 0.05,
            "selection_tie_order": [
                "highest score",
                "latest action-weight update",
                "uniform PRNG among remaining ties",
            ],
        },
        "node_selection": {
            "scan_completed": scan["halt"] is None,
            "selected_node": selected_node,
            "selected_scan_counts": next(
                row for row in candidates if row["node"] == selected_node
            ),
            "final_counts": final_node_counts,
            "top_candidates": candidates[:10],
        },
        "phase1_end_preference": phase1_pref,
        "phase2_end_preference": phase2_pref,
        "phase2_early_200": phase2_early,
        "old_polarization_rate": old_polarization_rate,
        "phase2_danger_decisions": phase2_danger,
        "first_explore_down_tick": first_explore_down,
        "selection_crossover": selection_crossover,
        "tracked_weights": {
            "phase1_end_up": phase1_end_up,
            "phase1_end_down": phase1_end_down,
            "phase1_end_up_last_updated_tick": phase1_end_up_tick,
            "phase1_end_down_last_updated_tick": phase1_end_down_tick,
            "final_up": final_up,
            "final_down": final_down,
            "snapshots_every_200_ticks": snapshots,
        },
        "dopamine": {
            "resolved_count": len(spine.dopamine_history),
            "positive_count": sum(
                row["dopamine"] == 1.0
                for row in spine.dopamine_history
            ),
            "trigger_rate": (
                sum(
                    row["dopamine"] == 1.0
                    for row in spine.dopamine_history
                ) / len(spine.dopamine_history)
                if spine.dopamine_history else None
            ),
            "unresolved_count": len(spine.pending_three_factor),
            "first_positive_chain": first_dopamine,
            "events": spine.dopamine_history,
        },
        "weights": {
            "update_count": len(updates),
            "nonzero_edge_count": len(nonzero_weights),
            "distribution": _summary(list(nonzero_weights.values())),
            "pvariance": (
                statistics.pvariance(list(nonzero_weights.values()))
                if len(nonzero_weights) > 1 else 0.0
            ),
            "saturated": weight_saturation,
            "top_5_edges": _top_edge_evolution(
                nonzero_weights,
                updates,
            ),
        },
        "shadow": {
            "snapshot_count": (
                len(shadow.snapshots) if shadow else 0
            ),
            "decision_count": (
                len(shadow.decisions) if shadow else 0
            ),
            "action_command_count": sum(
                row.source_module == "ShadowAgent"
                and row.topic == "spine.action_command"
                for row in registry.bus.trace
            ),
            "world_update_count": sum(
                row.source_module == "ShadowAgent"
                and row.topic == "world.update"
                for row in registry.bus.trace
            ),
            "direction_counts": {
                action: sum(
                    row["shadow_action"] == action
                    for row in (shadow.decisions if shadow else [])
                )
                for action in ACTIONS
            },
            "uniformity": _uniformity({
                action: sum(
                    row["shadow_action"] == action
                    for row in (shadow.decisions if shadow else [])
                )
                for action in ACTIONS
            }),
            "paired_comparison": comparison,
            "chi_square": comparison_stats,
        },
        "bus": learned["metrics"],
        "memory_scan_mib": scan["memory_peak_mib"],
        "memory_learning_mib": learned["memory_peak_mib"],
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
