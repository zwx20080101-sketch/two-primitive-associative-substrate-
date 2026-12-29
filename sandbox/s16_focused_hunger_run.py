"""S16: S13 geometry with event-window and focused Stuck-adjusted Hunger."""

from __future__ import annotations

import gc
import json
import statistics
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.event_bus import BrainHalt
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.modules.shadow import ShadowAgent
from sandbox.modules.world import ClosedLoopWorld
from sandbox.s11_pain_valence_run import (
    _pain_delta_summary,
    _pain_dopamine_profile,
)
from sandbox.s12_linear_pain_run import (
    _coordinate_heatmap,
    _movement_diversity,
)
from sandbox.s13_hunger_macro_run import (
    _hunger_summary,
    _top5_crossovers,
    _top5_snapshots,
)
from sandbox.s14_event_window_run import (
    _decision_preference,
    _hunger_trigger_summary,
    _position_monitor_compat,
    _shadow_comparison_all_danger,
)
from sandbox.s4_modulation_run import _summary
from sandbox.s8_v2_shadow_run import _uniformity
from sandbox.s9_three_factor_run import _chi_square_two_groups

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s16_focused_hunger.json"

FORMAL_TICKS = 10500
FORMAL_SHIFT_TICK = 2500
FORMAL_SEED = 20261103
FORMAL_START = (5, 5)

SCAN_TICKS = 200
SCAN_SHIFT_TICK = 100
SCAN_SEED = 20261110
SCAN_START = (5, 0)

PHASE1_HAZARD_ROWS = (9,)
PHASE2_HAZARD_ROWS = (0, 1, 2)
PHASE2_RESET = (5, 7)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

PAIN_THRESHOLD = 0.1
EXPLORATION_RATE = 0.2
HUNGER_EXPLORATION_THRESHOLD = 0.2
PHASE1_EVENT_WINDOW = 30
MIN_PHASE2_POSITIVE_D = 18
MAX_SIMULATION_TIME = 3000.0
MAX_EVENTS = 250_000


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
        learned_action_selection=True,
        exploration_rate=EXPLORATION_RATE,
        stdp_seed=int(seed),
        shadow_observer=with_shadow,
        three_factor_learning=learning_enabled,
        pain_valence_learning=learning_enabled,
        pain_threshold=PAIN_THRESHOLD,
        hunger_exploration_enabled=True,
        hunger_selection_mode="stuck_adjusted_argmax",
    )
    registry.bus.max_events = MAX_EVENTS
    world = ClosedLoopWorld(
        start=start,
        prng_seed=int(seed),
        max_ticks=int(ticks),
        learned_action_selection=True,
        emit_action_done=learning_enabled,
        phase_shift_tick=int(shift_tick),
        phase1_hazard_row=PHASE1_HAZARD_ROWS[0],
        phase2_hazard_row=PHASE2_HAZARD_ROWS[0],
        phase1_hazard_rows=PHASE1_HAZARD_ROWS,
        phase2_hazard_rows=PHASE2_HAZARD_ROWS,
        phase2_reset_position=PHASE2_RESET,
        pain_profile="linear_s12",
        hunger_enabled=True,
        hunger_exploration_enabled=True,
        hunger_increment=0.01,
        stuck_reset_requires_pain_change=True,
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


def _hunger_selection_summary(
    world: ClosedLoopWorld,
    spine,
) -> dict:
    mode_counts = Counter(
        row["mode"] for row in spine.direction_choice_history
        if row.get("trigger_source") == "HUNGER"
    )
    return {
        "stuck_adjusted_argmax_count": (
            spine.hunger_stuck_adjusted_argmax_count
        ),
        "mode_counts": dict(mode_counts),
        "stuck_increment_count": (
            world.direction_stuck_increment_count
        ),
        "blacklist_clear_count": (
            world.direction_blacklist_clear_count
        ),
        "final_stuck_counts": dict(world.direction_stuck_counts),
        "final_move_streaks": dict(world.direction_move_streaks),
        "clear_requires_pain_change": (
            world.stuck_reset_requires_pain_change
        ),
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
        "pain": pain,
        "movement_diversity": _movement_diversity(
            scan["world"].action_records
        ),
        "hunger_triggers": _hunger_trigger_summary(
            scan["world"],
            scan["registry"].spine,
        ),
        "hunger_selection": _hunger_selection_summary(
            scan["world"],
            scan["registry"].spine,
        ),
        "hunger": _hunger_summary(scan["world"]),
        "heatmap": _coordinate_heatmap(
            scan["world"],
            SCAN_TICKS,
        ),
        "position_monitor": _position_monitor_compat(
            scan["world"],
            SCAN_TICKS,
            danger_ticks,
        ),
        "phase_reset_records": scan["world"].phase_reset_records,
        "bus": scan["metrics"],
        "memory_peak_mib": scan["memory_peak_mib"],
    }


def run() -> dict:
    scan = run_scan()
    if scan["halt"] is not None:
        return {
            "stage": "S16",
            "status": "HALT",
            "halt": scan["halt"],
            "method": {
                "formal_seed": FORMAL_SEED,
                "formal_ticks": FORMAL_TICKS,
                "formal_shift_tick": FORMAL_SHIFT_TICK,
                "pain_threshold": PAIN_THRESHOLD,
                "exploration_rate": EXPLORATION_RATE,
                "max_simulation_time": MAX_SIMULATION_TIME,
                "max_events": MAX_EVENTS,
            },
            "pain_scan": scan,
            "formal_run": None,
            "limited_conclusion": (
                "S16 only tests focused, Stuck-adjusted Hunger "
                "exploration with three-factor Hebbian plasticity; it "
                "does not establish causal reasoning."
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
    top5_snapshots = _top5_snapshots(
        updates,
        FORMAL_TICKS,
        (FORMAL_SHIFT_TICK, 10000, FORMAL_TICKS),
    )
    top5_by_tick = {row["tick"]: row for row in top5_snapshots}
    phase1_end = top5_by_tick[FORMAL_SHIFT_TICK]
    phase2_final = top5_by_tick[FORMAL_TICKS]
    crossover_records = _top5_crossovers(
        updates,
        phase2_start=FORMAL_SHIFT_TICK,
        end_tick=FORMAL_TICKS,
    )

    phase1_decisions = [
        row for row in world.danger_decisions
        if int(row["phase"]) == 1
    ]
    phase1_window = list(world.phase1_danger_window)
    baseline_window_complete = len(phase1_window) == PHASE1_EVENT_WINDOW
    baseline_counts = {
        action: sum(
            row.get("action") == action for row in phase1_window
        )
        for action in ACTIONS
    }
    baseline = {
        "event_count": len(phase1_window),
        "complete": baseline_window_complete,
        "first_tick": (
            phase1_window[0]["tick"] if phase1_window else None
        ),
        "last_tick": (
            phase1_window[-1]["tick"] if phase1_window else None
        ),
        "counts": baseline_counts,
        "proportions": {
            action: (
                baseline_counts[action] / len(phase1_window)
                if phase1_window else 0.0
            )
            for action in ACTIONS
        },
        "events": phase1_window,
    }
    phase2_early = _decision_preference(
        [
            row for row in world.danger_decisions
            if 2501 <= int(row["tick"]) <= 3000
        ],
        2501,
        3000,
    )
    phase2_late = _decision_preference(
        [
            row for row in world.danger_decisions
            if 10001 <= int(row["tick"]) <= 10500
        ],
        10001,
        10500,
    )

    danger_ticks = {
        int(row["tick"]) for row in world.danger_decisions
    }
    position = _position_monitor_compat(
        world,
        FORMAL_TICKS,
        danger_ticks,
    )
    dopamine = _pain_dopamine_profile(spine.dopamine_history)
    phase2_positive_d = sum(
        float(row["dopamine"]) == 1.0
        and int(row["action_tick"]) > FORMAL_SHIFT_TICK
        for row in spine.dopamine_history
    )

    comparison = _shadow_comparison_all_danger(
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
    top5_pass = (
        phase2_final["down"]["top5_mean"]
        > phase2_final["up"]["top5_mean"]
    )
    stuck_accounting_consistent = (
        world.direction_stuck_increment_count
        == world.stuck_at_boundary_count
    )
    weight_saturation = any(
        value >= spine.W_MAX - 1e-12
        for value in nonzero_weights.values()
    )

    status = "PASS"
    halt = None
    fail = None
    if learned["halt"] is not None:
        status = "HALT"
        halt = learned["halt"]
    elif not baseline_window_complete:
        status = "HALT"
        halt = {
            "code": "HUNGER_INSUFFICIENT_EXPLORATION",
            "message": (
                f"phase1 event window={len(phase1_window)}/"
                f"{PHASE1_EVENT_WINDOW}"
            ),
        }
    elif any(
        row["delta"] < 0.0
        or row["new_weight"] > spine.W_MAX + 1e-12
        for row in updates
    ):
        status = "FAIL"
        fail = {"code": "WEIGHT_CONSTRAINT_VIOLATION"}
    elif not stuck_accounting_consistent:
        status = "FAIL"
        fail = {
            "code": "HUNGER_STUCK_ACCOUNTING_MISMATCH",
            "message": (
                f"direction={world.direction_stuck_increment_count}, "
                f"boundary={world.stuck_at_boundary_count}"
            ),
        }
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
        "stage": "S16",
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
            "hunger_increment": 0.01,
            "hunger_selection_mode": "stuck_adjusted_argmax",
            "stuck_clear_requires_pain_change": True,
            "phase1_event_window": PHASE1_EVENT_WINDOW,
            "phase2_positive_d_target": MIN_PHASE2_POSITIVE_D,
            "exploration_rate": EXPLORATION_RATE,
            "max_simulation_time": MAX_SIMULATION_TIME,
            "max_events": MAX_EVENTS,
            "primary_metric": "top5_mean_weight",
        },
        "pain_scan": scan,
        "formal_run": {
            "halt": learned["halt"],
            "sample_counts": {
                "phase1_total_danger_decisions": len(phase1_decisions),
                "phase2_danger_decisions": sum(
                    int(row["phase"]) == 2
                    for row in world.danger_decisions
                ),
                "phase2_positive_d": phase2_positive_d,
            },
            "phase1_event_baseline": baseline,
            "preferences": {
                "phase2_early_500": phase2_early,
                "phase2_late_500": phase2_late,
            },
            "pain_dopamine": dopamine,
            "hunger_triggers": _hunger_trigger_summary(world, spine),
            "hunger_selection": _hunger_selection_summary(world, spine),
            "stuck_accounting_consistent": (
                stuck_accounting_consistent
            ),
            "hunger": _hunger_summary(world),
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
            },
            "movement": {
                "diversity": _movement_diversity(
                    world.action_records
                ),
                "heatmap": _coordinate_heatmap(
                    world,
                    FORMAL_TICKS,
                ),
            },
            "action_sources": {
                "random_move_count": world.random_move_count,
                "danger_move_count": world.danger_move_count,
                "hunger_move_count": world.hunger_move_count,
                "hunger_safe_move_count": world.hunger_safe_move_count,
                "hunger_danger_move_count": (
                    world.hunger_danger_move_count
                ),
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
            "S16 only tests focused, Stuck-adjusted Hunger exploration "
            "with three-factor Hebbian plasticity; it does not establish "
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
