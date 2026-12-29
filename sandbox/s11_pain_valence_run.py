"""S11: continuous physical Pain drives three-factor credit assignment."""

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
from sandbox.s10_macro_calibration_run import (
    _macro_snapshots,
    _phase_sample_count,
    _position_monitor,
    _strictly_increasing,
    _top_edge_evolution,
)
from sandbox.s4_modulation_run import _summary
from sandbox.s8_v2_shadow_run import _uniformity
from sandbox.s9_three_factor_run import (
    _chi_square_two_groups,
    _phase_preference,
    _shadow_comparison,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s11_pain_valence.json"

FORMAL_TICKS = 2000
FORMAL_SHIFT_TICK = 1000
FORMAL_SEED = 20261103
SCAN_TICKS = 200
SCAN_SHIFT_TICK = 100
SCAN_SEED = 20261105

START = (5, 5)
PHASE2_RESET = (5, 7)
PHASE1_HAZARD_ROWS = (9,)
PHASE2_HAZARD_ROWS = (0, 1, 2)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

PAIN_THRESHOLD = 0.1
MIN_PHASE_DANGER = 30


def _run_closed_loop(
    *,
    seed: int,
    ticks: int,
    shift_tick: int,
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
        exploration_rate=0.1,
        stdp_seed=int(seed),
        shadow_observer=with_shadow,
        three_factor_learning=learning_enabled,
        pain_valence_learning=learning_enabled,
        pain_threshold=PAIN_THRESHOLD,
    )
    world = ClosedLoopWorld(
        start=START,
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
        pain_profile="quadratic_s11",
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


def _pain_delta_summary(
    action_records: list[dict],
) -> dict:
    moved = [
        row for row in action_records
        if row.get("moved")
        and row.get("delta_pain") is not None
    ]
    danger = [
        row for row in moved
        if row.get("source") == "DANGER_RETREAT"
    ]
    all_abs = [abs(float(row["delta_pain"])) for row in moved]
    danger_abs = [abs(float(row["delta_pain"])) for row in danger]
    all_signed = [float(row["delta_pain"]) for row in moved]
    danger_signed = [float(row["delta_pain"]) for row in danger]
    all_summary = _summary(all_abs)
    danger_summary = _summary(danger_abs)
    all_summary["min"] = min(all_abs) if all_abs else None
    danger_summary["min"] = min(danger_abs) if danger_abs else None
    return {
        "all_moves_abs_delta_pain": all_summary,
        "danger_moves_abs_delta_pain": danger_summary,
        "all_moves_signed_delta_pain": _summary(all_signed),
        "danger_moves_signed_delta_pain": _summary(danger_signed),
        "all_move_count": len(moved),
        "danger_move_count": len(danger),
    }


def _pain_dopamine_profile(events: list[dict]) -> dict:
    positive = [
        row for row in events if float(row["dopamine"]) == 1.0
    ]
    by_action = {}
    for action in ACTIONS:
        selected = [row for row in events if row["action"] == action]
        action_positive = [
            row for row in selected if float(row["dopamine"]) == 1.0
        ]
        by_action[action] = {
            "resolved_count": len(selected),
            "positive_count": len(action_positive),
            "positive_rate": (
                len(action_positive) / len(selected)
                if selected else None
            ),
        }
    delta_values = [
        float(row["delta_pain"]) for row in events
    ]
    return {
        "resolved_count": len(events),
        "positive_count": len(positive),
        "negative_count": len(events) - len(positive),
        "positive_rate": (
            len(positive) / len(events) if events else None
        ),
        "delta_pain": _summary(delta_values),
        "by_action": by_action,
        "events": events,
    }


def run_scan() -> dict:
    scan = _run_closed_loop(
        seed=SCAN_SEED,
        ticks=SCAN_TICKS,
        shift_tick=SCAN_SHIFT_TICK,
        learning_enabled=False,
        with_shadow=False,
    )
    pain = _pain_delta_summary(scan["world"].action_records)
    danger_max = pain["danger_moves_abs_delta_pain"]["max"]
    flat = danger_max < PAIN_THRESHOLD
    halt = scan["halt"]
    if halt is None and flat:
        halt = {
            "code": "PAIN_GRADIENT_TOO_FLAT",
            "message": (
                f"max danger abs(delta_pain)={danger_max:.6f} "
                f"< {PAIN_THRESHOLD:.2f}"
            ),
        }
    return {
        "completed": scan["halt"] is None,
        "halt": halt,
        "seed": SCAN_SEED,
        "world_ticks": SCAN_TICKS,
        "shift_tick": SCAN_SHIFT_TICK,
        "pain_threshold": PAIN_THRESHOLD,
        "pain": pain,
        "phase_reset_records": scan["world"].phase_reset_records,
        "bus": scan["metrics"],
        "memory_peak_mib": scan["memory_peak_mib"],
    }


def run() -> dict:
    scan = run_scan()
    if scan["halt"] is not None:
        return {
            "stage": "S11",
            "status": "HALT",
            "halt": scan["halt"],
            "method": {
                "formal_seed": FORMAL_SEED,
                "formal_ticks": FORMAL_TICKS,
                "formal_shift_tick": FORMAL_SHIFT_TICK,
                "phase1_hazard_rows": list(PHASE1_HAZARD_ROWS),
                "phase2_hazard_rows": list(PHASE2_HAZARD_ROWS),
                "phase2_reset_position": list(PHASE2_RESET),
                "pain_threshold": PAIN_THRESHOLD,
            },
            "pain_scan": scan,
            "formal_run": None,
            "limited_conclusion": (
                "S11 only tests single-step physical-Pain driven "
                "three-factor Hebbian plasticity; it does not establish "
                "causal reasoning."
            ),
        }

    learned = _run_closed_loop(
        seed=FORMAL_SEED,
        ticks=FORMAL_TICKS,
        shift_tick=FORMAL_SHIFT_TICK,
        learning_enabled=True,
        with_shadow=True,
    )
    registry = learned["registry"]
    world = learned["world"]
    shadow = learned["shadow"]
    spine = registry.spine

    updates = spine.action_weight_updates
    macro_200 = _macro_snapshots(updates, FORMAL_TICKS)
    macro_by_tick = {row["tick"]: row for row in macro_200}
    phase1_end = macro_by_tick[FORMAL_SHIFT_TICK]
    phase2_initial = macro_by_tick[1200]
    phase2_final = macro_by_tick[FORMAL_TICKS]
    phase2_down_totals = [
        macro_by_tick[tick]["down"]["sum"]
        for tick in (1200, 1400, 1600, 1800, 2000)
    ]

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
    phase1_pref = _phase_preference(
        spine.direction_choice_history,
        801,
        FORMAL_SHIFT_TICK,
    )
    phase2_early = _phase_preference(
        spine.direction_choice_history,
        FORMAL_SHIFT_TICK + 1,
        1200,
    )
    phase2_late = _phase_preference(
        spine.direction_choice_history,
        1801,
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

    phase1_macro_established = (
        phase1_end["up"]["sum"] > phase1_end["down"]["sum"]
    )
    phase2_macro_conditions = {
        "down_total_strictly_increasing": _strictly_increasing(
            phase2_down_totals
        ),
        "down_total_exceeds_up_total": (
            phase2_final["down"]["sum"] > phase2_final["up"]["sum"]
        ),
        "down_behavior_increases_from_early_to_late": (
            phase2_late["proportions"]["DOWN"]
            > phase2_early["proportions"]["DOWN"]
        ),
        "late_down_choice_rate_above_half": (
            phase2_late["proportions"]["DOWN"] > 0.5
        ),
    }
    macro_shift = all(phase2_macro_conditions.values())

    status = "PASS"
    halt = None
    fail = None
    if learned["halt"] is not None:
        status = "HALT"
        halt = learned["halt"]
    elif phase1_count < MIN_PHASE_DANGER or phase2_count < MIN_PHASE_DANGER:
        status = "HALT"
        halt = {
            "code": "INSUFFICIENT_DANGER_SAMPLES",
            "message": (
                f"phase1={phase1_count}, phase2={phase2_count}, "
                f"minimum={MIN_PHASE_DANGER}"
            ),
        }
    elif any(
        row["delta"] < 0.0
        or row["new_weight"] > spine.W_MAX + 1e-12
        for row in updates
    ):
        status = "FAIL"
        fail = {"code": "WEIGHT_CONSTRAINT_VIOLATION"}
    elif not phase1_macro_established:
        status = "FAIL"
        fail = {"code": "PHASE1_MACRO_POLARIZATION_NOT_ESTABLISHED"}
    elif not macro_shift:
        status = "FAIL"
        fail = {"code": "NO_PAIN_DRIVEN_MACRO_SHIFT"}

    return {
        "stage": "S11",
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
            "pain_threshold": PAIN_THRESHOLD,
            "phase1_pain_formula": "(y / 9.0) ** 2",
            "phase2_pain_formula": "(1.0 - y / 9.0) ** 2",
            "minimum_danger_per_phase": MIN_PHASE_DANGER,
        },
        "pain_scan": scan,
        "formal_run": {
            "halt": learned["halt"],
            "sample_counts": {
                "phase1_danger_decisions": phase1_count,
                "phase2_danger_decisions": phase2_count,
            },
            "preferences": {
                "phase1_end": phase1_pref,
                "phase2_early": phase2_early,
                "phase2_late": phase2_late,
            },
            "pain_dopamine": dopamine,
            "macro_weights": {
                "snapshots_every_200_ticks": macro_200,
                "phase1_end": phase1_end,
                "phase2_initial_1200": phase2_initial,
                "phase2_final_2000": phase2_final,
                "phase2_down_totals_1200_to_2000": phase2_down_totals,
                "conditions": phase2_macro_conditions,
                "macro_shift": macro_shift,
                "phase1_macro_polarization_established": (
                    phase1_macro_established
                ),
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
            "S11 only tests single-step physical-Pain driven "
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
