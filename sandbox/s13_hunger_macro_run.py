"""S13: Hunger homeostasis and argmax-aligned macro metrics."""

from __future__ import annotations

import gc
import json
import statistics
import tracemalloc
from pathlib import Path

from sandbox.event_bus import BrainHalt
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.modules.shadow import ShadowAgent
from sandbox.modules.world import ClosedLoopWorld
from sandbox.s10_macro_calibration_run import (
    _phase_sample_count,
    _position_monitor,
    _top_edge_evolution,
    _weight_state_at,
)
from sandbox.s11_pain_valence_run import (
    _pain_delta_summary,
    _pain_dopamine_profile,
)
from sandbox.s12_linear_pain_run import (
    _coordinate_heatmap,
    _movement_diversity,
)
from sandbox.s4_modulation_run import _summary
from sandbox.s8_v2_shadow_run import _uniformity
from sandbox.s9_three_factor_run import (
    _chi_square_two_groups,
    _phase_preference,
    _shadow_comparison,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s13_hunger_macro.json"

FORMAL_TICKS = 10500
FORMAL_SHIFT_TICK = 2500
FORMAL_SEED = 20261103
FORMAL_START = (5, 5)

SCAN_TICKS = 200
SCAN_SHIFT_TICK = 100
SCAN_SEED = 20261107
SCAN_START = (5, 0)

PHASE2_RESET = (5, 7)
PHASE1_HAZARD_ROWS = (9,)
PHASE2_HAZARD_ROWS = (0, 1, 2)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

PAIN_THRESHOLD = 0.1
EXPLORATION_RATE = 0.2
MIN_PHASE1_DANGER = 30
MIN_PHASE1_BASELINE = 10
MIN_PHASE2_POSITIVE_D = 18
MAX_SIMULATION_TIME = 1500.0


def _run_closed_loop(
    *,
    seed: int,
    ticks: int,
    shift_tick: int,
    start: tuple[int, int],
    learning_enabled: bool,
    with_shadow: bool,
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
        learned_action_selection=learning_enabled,
        exploration_rate=EXPLORATION_RATE,
        stdp_seed=int(seed),
        shadow_observer=with_shadow,
        three_factor_learning=learning_enabled,
        pain_valence_learning=learning_enabled,
        pain_threshold=PAIN_THRESHOLD,
    )
    world = ClosedLoopWorld(
        start=start,
        prng_seed=int(seed),
        max_ticks=int(ticks),
        learned_action_selection=learning_enabled,
        emit_action_done=learning_enabled,
        phase_shift_tick=int(shift_tick),
        phase1_hazard_row=PHASE1_HAZARD_ROWS[0],
        phase2_hazard_row=PHASE2_HAZARD_ROWS[0],
        phase1_hazard_rows=PHASE1_HAZARD_ROWS,
        phase2_hazard_rows=PHASE2_HAZARD_ROWS,
        phase2_reset_position=PHASE2_RESET,
        pain_profile="linear_s12",
        hunger_enabled=True,
    )
    shadow = ShadowAgent(seed=int(seed) + 2) if with_shadow else None
    registry.bus.register(world)
    if shadow is not None:
        registry.bus.register(shadow)

    halt = None
    try:
        registry.bus.inject_world_tick(world.observation(1))
        registry.bus.run_until_idle(
            target_world_ticks=int(ticks),
            max_simulation_time=MAX_SIMULATION_TIME,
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


def _directional_weight_metric(
    state: dict[tuple[str, str], float],
    action: str,
) -> dict:
    values = [
        state.get((f"v:V_EDGE_{x}_{y}", action), 0.0)
        for x in range(10)
        for y in range(10)
    ]
    nonzero = sorted(
        (value for value in values if value > 0.0),
        reverse=True,
    )
    top5 = nonzero[:5]
    return {
        "top5_mean": sum(top5) / len(top5) if top5 else 0.0,
        "top5_values": top5,
        "max_edge": max(nonzero, default=0.0),
        "total_sum_reference_only": sum(values),
        "nonzero_edge_count": len(nonzero),
    }


def _directional_weight_metric_at(
    updates: list[dict],
    tick: int,
) -> dict:
    state = _weight_state_at(updates, tick)
    return {
        "tick": int(tick),
        "up": _directional_weight_metric(state, "UP"),
        "down": _directional_weight_metric(state, "DOWN"),
    }


def _top5_snapshots(
    updates: list[dict],
    ticks: int,
    required_ticks: tuple[int, ...],
) -> list[dict]:
    boundaries = set(range(200, ticks + 1, 200))
    boundaries.update(required_ticks)
    return [
        _directional_weight_metric_at(updates, tick)
        for tick in sorted(boundaries)
    ]


def _top5_crossovers(
    updates: list[dict],
    *,
    phase2_start: int,
    end_tick: int,
) -> list[dict]:
    state = {}
    was_above = False
    records = []
    ordered = sorted(
        updates,
        key=lambda item: (item["tick"], item["timestamp"]),
    )
    cursor = 0
    while cursor < len(ordered):
        tick = int(ordered[cursor]["tick"])
        while cursor < len(ordered) and int(ordered[cursor]["tick"]) == tick:
            row = ordered[cursor]
            state[(row["visual_node"], row["action"])] = float(
                row["new_weight"]
            )
            cursor += 1
        if tick <= phase2_start or tick > end_tick:
            continue
        up = _directional_weight_metric(state, "UP")
        down = _directional_weight_metric(state, "DOWN")
        is_above = down["top5_mean"] > up["top5_mean"]
        if is_above and not was_above:
            records.append({
                "tick": tick,
                "up_top5_mean": up["top5_mean"],
                "down_top5_mean": down["top5_mean"],
                "up_max_edge": up["max_edge"],
                "down_max_edge": down["max_edge"],
            })
        was_above = is_above
    return records


def _hunger_summary(world: ClosedLoopWorld) -> dict:
    events = world.hunger_event_records
    resets = [
        row for row in events
        if row["event"] in {"RESET", "RESET_ON_MOVE"}
    ]
    increments = [
        row for row in events if row["event"] == "INCREMENT"
    ]
    safe_starts = [
        row for row in events if row["event"] == "SAFE_START"
    ]
    return {
        "hunger_peak": world.hunger_peak,
        "final_hunger": world.hunger,
        "event_count": len(events),
        "safe_start_count": len(safe_starts),
        "increment_record_count": len(increments),
        "reset_count": len(resets),
        "safe_start_records": safe_starts,
        "reset_records": resets,
        "increment_samples": increments[:10] + increments[-10:],
    }


def run_scan() -> dict:
    scan = _run_closed_loop(
        seed=SCAN_SEED,
        ticks=SCAN_TICKS,
        shift_tick=SCAN_SHIFT_TICK,
        start=SCAN_START,
        learning_enabled=False,
        with_shadow=False,
    )
    pain = _pain_delta_summary(scan["world"].action_records)
    danger_max = pain["danger_moves_abs_delta_pain"]["max"]
    halt = scan["halt"]
    if halt is None and danger_max < PAIN_THRESHOLD:
        halt = {
            "code": "PAIN_GRADIENT_TOO_FLAT",
            "message": (
                f"max danger abs(delta_pain)={danger_max:.6f} "
                f"< {PAIN_THRESHOLD:.2f}"
            ),
        }
    danger_ticks = {
        int(row["tick"])
        for row in scan["registry"].spine.action_command_history
    }
    return {
        "completed": scan["halt"] is None,
        "halt": halt,
        "seed": SCAN_SEED,
        "world_ticks": SCAN_TICKS,
        "shift_tick": SCAN_SHIFT_TICK,
        "start": list(SCAN_START),
        "pain_threshold": PAIN_THRESHOLD,
        "pain": pain,
        "movement_diversity": _movement_diversity(
            scan["world"].action_records
        ),
        "heatmap": _coordinate_heatmap(
            scan["world"],
            SCAN_TICKS,
        ),
        "position_monitor": _position_monitor(
            scan["world"],
            ticks=SCAN_TICKS,
            danger_ticks=danger_ticks,
        ),
        "hunger": _hunger_summary(scan["world"]),
        "phase_reset_records": scan["world"].phase_reset_records,
        "bus": scan["metrics"],
        "memory_peak_mib": scan["memory_peak_mib"],
    }


def run() -> dict:
    scan = run_scan()
    if scan["halt"] is not None:
        return {
            "stage": "S13",
            "status": "HALT",
            "halt": scan["halt"],
            "method": {
                "formal_seed": FORMAL_SEED,
                "formal_ticks": FORMAL_TICKS,
                "formal_shift_tick": FORMAL_SHIFT_TICK,
                "pain_threshold": PAIN_THRESHOLD,
                "exploration_rate": EXPLORATION_RATE,
                "max_simulation_time": MAX_SIMULATION_TIME,
            },
            "pain_scan": scan,
            "formal_run": None,
            "limited_conclusion": (
                "S13 only tests Hunger-gated linear physical-Pain driven "
                "three-factor Hebbian plasticity; it does not establish "
                "causal reasoning."
            ),
        }

    learned = _run_closed_loop(
        seed=FORMAL_SEED,
        ticks=FORMAL_TICKS,
        shift_tick=FORMAL_SHIFT_TICK,
        start=FORMAL_START,
        learning_enabled=True,
        with_shadow=True,
    )
    registry = learned["registry"]
    world = learned["world"]
    shadow = learned["shadow"]
    spine = registry.spine

    updates = spine.action_weight_updates
    required_ticks = (
        FORMAL_SHIFT_TICK,
        10000,
        FORMAL_TICKS,
    )
    top5_snapshots = _top5_snapshots(
        updates,
        FORMAL_TICKS,
        required_ticks,
    )
    top5_by_tick = {row["tick"]: row for row in top5_snapshots}
    phase1_end = top5_by_tick[FORMAL_SHIFT_TICK]
    phase2_final = top5_by_tick[FORMAL_TICKS]
    crossover_records = _top5_crossovers(
        updates,
        phase2_start=FORMAL_SHIFT_TICK,
        end_tick=FORMAL_TICKS,
    )

    phase1_count = _phase_sample_count(
        spine.action_command_history,
        1,
        FORMAL_SHIFT_TICK,
    )
    phase2_count = _phase_sample_count(
        spine.action_command_history,
        2,
        FORMAL_SHIFT_TICK,
    )
    phase1_baseline_count = sum(
        2301 <= int(row["tick"]) <= 2500
        for row in spine.action_command_history
    )
    phase1_baseline_pref = _phase_preference(
        spine.direction_choice_history,
        2301,
        2500,
    )
    phase2_early = _phase_preference(
        spine.direction_choice_history,
        2501,
        3000,
    )
    phase2_late = _phase_preference(
        spine.direction_choice_history,
        10001,
        FORMAL_TICKS,
    )

    danger_ticks = {
        int(row["tick"]) for row in spine.action_command_history
    }
    position = _position_monitor(
        world,
        ticks=FORMAL_TICKS,
        danger_ticks=danger_ticks,
    )
    dopamine = _pain_dopamine_profile(spine.dopamine_history)
    phase2_positive_d = sum(
        float(row["dopamine"]) == 1.0
        and int(row["action_tick"]) > FORMAL_SHIFT_TICK
        for row in spine.dopamine_history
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
    shadow_chi = _chi_square_two_groups(
        learning_vector,
        shadow_vector,
    )
    nonzero_weights = {
        key: value for key, value in spine.action_weights.items()
        if value > 0.0
    }
    weight_saturation = any(
        value >= spine.W_MAX - 1e-12
        for value in nonzero_weights.values()
    )

    top5_pass = (
        phase2_final["down"]["top5_mean"]
        > phase2_final["up"]["top5_mean"]
    )
    status = "PASS"
    halt = None
    fail = None
    if learned["halt"] is not None:
        status = "HALT"
        halt = learned["halt"]
    elif phase1_baseline_count < MIN_PHASE1_BASELINE:
        status = "HALT"
        halt = {
            "code": "PHASE1_BASELINE_INSUFFICIENT",
            "message": (
                f"last200={phase1_baseline_count}, "
                f"minimum={MIN_PHASE1_BASELINE}"
            ),
        }
    elif phase1_count < MIN_PHASE1_DANGER:
        status = "HALT"
        halt = {
            "code": "INSUFFICIENT_DANGER_SAMPLES",
            "message": (
                f"phase1={phase1_count}, "
                f"minimum={MIN_PHASE1_DANGER}"
            ),
        }
    elif any(
        row["delta"] < 0.0
        or row["new_weight"] > spine.W_MAX + 1e-12
        for row in updates
    ):
        status = "FAIL"
        fail = {"code": "WEIGHT_CONSTRAINT_VIOLATION"}
    elif phase2_positive_d < MIN_PHASE2_POSITIVE_D:
        status = "FAIL"
        fail = {
            "code": "PHASE2_POSITIVE_D_BELOW_TARGET",
            "message": (
                f"positive={phase2_positive_d}, "
                f"target={MIN_PHASE2_POSITIVE_D}"
            ),
        }
    elif not top5_pass:
        status = "FAIL"
        fail = {"code": "NO_TOP5_MACRO_CROSSOVER"}

    return {
        "stage": "S13",
        "status": status,
        "halt": halt,
        "fail": fail,
        "method": {
            "formal_seed": FORMAL_SEED,
            "formal_ticks": FORMAL_TICKS,
            "formal_shift_tick": FORMAL_SHIFT_TICK,
            "phase1_hazard_rows": list(PHASE1_HAZARD_ROWS),
            "phase2_hazard_rows": list(PHASE2_HAZARD_ROWS),
            "phase2_reset_position": list(PHASE2_RESET),
            "pain_profile": "linear_s12",
            "pain_threshold": PAIN_THRESHOLD,
            "hunger_increment_per_safe_tick": 0.01,
            "hunger_effective_cap": 0.3,
            "exploration_rate": EXPLORATION_RATE,
            "max_simulation_time": MAX_SIMULATION_TIME,
            "primary_metric": "top5_mean_weight",
            "phase1_min_danger": MIN_PHASE1_DANGER,
            "phase1_last200_minimum": MIN_PHASE1_BASELINE,
            "phase2_positive_d_target": MIN_PHASE2_POSITIVE_D,
        },
        "pain_scan": scan,
        "formal_run": {
            "halt": learned["halt"],
            "sample_counts": {
                "phase1_danger_decisions": phase1_count,
                "phase1_last200_danger_decisions": (
                    phase1_baseline_count
                ),
                "phase2_danger_decisions": phase2_count,
                "phase2_positive_d": phase2_positive_d,
            },
            "preferences": {
                "phase1_last200": phase1_baseline_pref,
                "phase2_early_500": phase2_early,
                "phase2_late_500": phase2_late,
            },
            "pain_dopamine": dopamine,
            "macro_top5": {
                "snapshots": top5_snapshots,
                "phase1_end": phase1_end,
                "phase2_final": phase2_final,
                "top5_pass": top5_pass,
                "crossover_records": crossover_records,
            },
            "weights": {
                "update_count": len(updates),
                "nonzero_edge_count": len(nonzero_weights),
                "distribution": _summary(
                    list(nonzero_weights.values())
                ),
                "pvariance": (
                    statistics.pvariance(
                        list(nonzero_weights.values())
                    )
                    if len(nonzero_weights) > 1 else 0.0
                ),
                "saturated": weight_saturation,
                "top_5_edges": _top_edge_evolution(
                    nonzero_weights,
                    updates,
                ),
            },
            "hunger": _hunger_summary(world),
            "movement": {
                "diversity": _movement_diversity(
                    world.action_records
                ),
                "heatmap": _coordinate_heatmap(
                    world,
                    FORMAL_TICKS,
                ),
                "low_pain_freshness_random_count": (
                    world.freshness_random_count
                ),
                "baseline_random_count": (
                    world.baseline_random_count
                ),
            },
            "action_sources": {
                "random_move_count": world.random_move_count,
                "danger_move_count": world.danger_move_count,
                "stuck_at_boundary_count": (
                    world.stuck_at_boundary_count
                ),
                "stuck_at_center_count": (
                    world.stuck_at_center_count
                ),
            },
            "position_monitor": position,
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
                "chi_square": shadow_chi,
            },
            "bus": learned["metrics"],
            "memory_learning_mib": learned["memory_peak_mib"],
        },
        "limited_conclusion": (
            "S13 only tests Hunger-gated linear physical-Pain driven "
            "three-factor Hebbian plasticity; it does not establish "
            "causal reasoning."
        ),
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
