"""S10: macro weight tracking with a frozen dopamine threshold."""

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
from sandbox.s8_v2_shadow_run import _uniformity
from sandbox.s9_three_factor_run import (
    _chi_square_two_groups,
    _phase_preference,
    _shadow_comparison,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s10_macro_calibration.json"
CALIBRATION = ROOT / "results" / "s10_dopamine_calibration.json"

FORMAL_TICKS = 2000
FORMAL_SHIFT_TICK = 1000
FORMAL_SEED = 20261103
DIAGNOSTIC_TICKS = 400
DIAGNOSTIC_SHIFT_TICK = 200
DIAGNOSTIC_SEED = 20261104

START = (5, 5)
PHASE2_RESET = (5, 7)
PHASE1_HAZARD_ROWS = (9,)
PHASE2_HAZARD_ROWS = (0, 1, 2)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

BASE_DOPAMINE_THRESHOLD = 0.05
RAISED_DOPAMINE_THRESHOLD = 0.15
D_BASE_RAISE_RATE = 0.90
D_RAISED_HALT_RATE = 0.95
MIN_PHASE_DANGER = 30


def _run_closed_loop(
    *,
    seed: int,
    ticks: int,
    shift_tick: int,
    dopamine_threshold: float,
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
        hebbian_learning=True,
        learned_action_selection=True,
        exploration_rate=0.1,
        stdp_seed=int(seed),
        shadow_observer=with_shadow,
        three_factor_learning=True,
        dopamine_threshold=float(dopamine_threshold),
    )
    world = ClosedLoopWorld(
        start=START,
        prng_seed=int(seed),
        max_ticks=int(ticks),
        learned_action_selection=True,
        emit_action_done=True,
        phase_shift_tick=int(shift_tick),
        phase1_hazard_row=PHASE1_HAZARD_ROWS[0],
        phase2_hazard_row=PHASE2_HAZARD_ROWS[0],
        phase1_hazard_rows=PHASE1_HAZARD_ROWS,
        phase2_hazard_rows=PHASE2_HAZARD_ROWS,
        phase2_reset_position=PHASE2_RESET,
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


def _dopamine_profile(
    events: list[dict],
    threshold: float,
) -> dict:
    action_rows = {}
    for action in ACTIONS:
        selected = [row for row in events if row["action"] == action]
        positives = [
            row for row in selected
            if float(row["delta_s"]) > threshold
        ]
        action_rows[action] = {
            "resolved_count": len(selected),
            "positive_count": len(positives),
            "positive_rate": (
                len(positives) / len(selected) if selected else None
            ),
        }
    positives = [
        row for row in events
        if float(row["delta_s"]) > threshold
    ]
    negatives = len(events) - len(positives)
    return {
        "threshold": threshold,
        "resolved_count": len(events),
        "positive_count": len(positives),
        "negative_count": negatives,
        "positive_rate": (
            len(positives) / len(events) if events else None
        ),
        "by_action": action_rows,
    }


def _freeze_calibration(calibration: dict) -> None:
    CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION.write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_frozen_threshold() -> float:
    payload = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if payload.get("status") != "FROZEN":
        raise BrainHalt(
            "DOPAMINE_THRESHOLD_NOT_FROZEN",
            str(payload.get("status")),
        )
    return float(payload["selected_threshold"])


def _diagnose_dopamine_threshold() -> tuple[dict, dict | None]:
    run = _run_closed_loop(
        seed=DIAGNOSTIC_SEED,
        ticks=DIAGNOSTIC_TICKS,
        shift_tick=DIAGNOSTIC_SHIFT_TICK,
        dopamine_threshold=BASE_DOPAMINE_THRESHOLD,
        with_shadow=False,
    )
    events = run["registry"].spine.dopamine_history
    base = _dopamine_profile(events, BASE_DOPAMINE_THRESHOLD)
    raised = _dopamine_profile(events, RAISED_DOPAMINE_THRESHOLD)
    calibration = {
        "stage": "S10-diagnostic",
        "seed": DIAGNOSTIC_SEED,
        "world_ticks": DIAGNOSTIC_TICKS,
        "shift_tick": DIAGNOSTIC_SHIFT_TICK,
        "status": "FROZEN",
        "selection_rule": {
            "raise_if_base_rate_gt": D_BASE_RAISE_RATE,
            "halt_if_raised_rate_gt": D_RAISED_HALT_RATE,
        },
        "base": base,
        "raised": raised,
        "selected_threshold": BASE_DOPAMINE_THRESHOLD,
        "formal_threshold_may_change": False,
    }
    halt = None
    if run["halt"] is not None:
        halt = run["halt"]
        calibration["status"] = "HALT"
    elif not events:
        halt = {
            "code": "NO_DIAGNOSTIC_DOPAMINE_SAMPLES",
            "message": "no resolved diagnostic dopamine events",
        }
        calibration["status"] = "HALT"
    elif base["positive_rate"] > D_BASE_RAISE_RATE:
        calibration["selected_threshold"] = RAISED_DOPAMINE_THRESHOLD
        calibration["raised_due_to_base_rate"] = True
        if raised["positive_rate"] > D_RAISED_HALT_RATE:
            halt = {
                "code": "D_SIGNAL_NON_DISCRIMINATIVE",
                "message": (
                    f"base={base['positive_rate']:.6f}, "
                    f"raised={raised['positive_rate']:.6f}, "
                    f"maximum={D_RAISED_HALT_RATE:.2f}"
                ),
            }
            calibration["status"] = "HALT"
    calibration["halt"] = halt
    _freeze_calibration(calibration)
    diagnostic = {
        "completed": run["halt"] is None,
        "halt": run["halt"],
        "events": events,
        "unresolved_count": len(
            run["registry"].spine.pending_three_factor
        ),
        "memory_peak_mib": run["memory_peak_mib"],
        "bus": run["metrics"],
    }
    return calibration, diagnostic


def _weight_state_at(
    updates: list[dict],
    tick: int,
) -> dict[tuple[str, str], float]:
    state = {}
    for row in sorted(
        updates,
        key=lambda item: (item["tick"], item["timestamp"]),
    ):
        if int(row["tick"]) > tick:
            break
        state[(row["visual_node"], row["action"])] = float(
            row["new_weight"]
        )
    return state


def _macro_snapshot(
    updates: list[dict],
    tick: int,
) -> dict:
    state = _weight_state_at(updates, tick)
    output = {"tick": tick}
    for action in ("UP", "DOWN"):
        values = [
            state.get((f"v:V_EDGE_{x}_{y}", action), 0.0)
            for x in range(10)
            for y in range(10)
        ]
        nonzero = [value for value in values if value > 0.0]
        output[action.lower()] = {
            "sum": sum(values),
            "nonzero_edge_count": len(nonzero),
            "mean_nonzero": (
                sum(nonzero) / len(nonzero) if nonzero else 0.0
            ),
            "mean_all_100_visual_nodes": sum(values) / 100.0,
        }
    return output


def _macro_snapshots(
    updates: list[dict],
    ticks: int,
) -> list[dict]:
    return [
        _macro_snapshot(updates, boundary)
        for boundary in range(200, ticks + 1, 200)
    ]


def _phase_sample_count(
    action_command_history: list[dict],
    phase: int,
    shift_tick: int,
) -> int:
    return sum(
        ((int(row["tick"]) <= shift_tick) if phase == 1
         else (int(row["tick"]) > shift_tick))
        for row in action_command_history
    )


def _position_monitor(
    world: ClosedLoopWorld | None,
    *,
    ticks: int,
    danger_ticks: set[int],
) -> dict:
    if world is None:
        return {}
    trace = [
        row for row in world.position_trace
        if int(row["tick"]) <= ticks
    ]
    intervals = []
    for start in range(1, ticks + 1, 50):
        end = min(ticks, start + 49)
        rows = [
            row for row in trace
            if start <= int(row["tick"]) <= end
        ]
        if not rows:
            continue
        xs = [int(row["position"][0]) for row in rows]
        ys = [int(row["position"][1]) for row in rows]
        intervals.append({
            "start_tick": start,
            "end_tick": end,
            "variance_x": statistics.pvariance(xs),
            "variance_y": statistics.pvariance(ys),
            "last_position": rows[-1]["position"],
            "unique_cells": len({
                tuple(row["position"]) for row in rows
            }),
        })

    longest_same_position = {
        "length": 0,
        "start_tick": None,
        "end_tick": None,
        "position": None,
    }
    run_start = None
    previous = None
    for index, row in enumerate(trace):
        position = tuple(row["position"])
        tick = int(row["tick"])
        continues = (
            index > 0
            and position == previous
            and tick not in danger_ticks
        )
        if not continues:
            run_start = index
        length = index - run_start + 1
        if length > longest_same_position["length"]:
            longest_same_position = {
                "length": length,
                "start_tick": int(trace[run_start]["tick"]),
                "end_tick": tick,
                "position": list(position),
            }
        previous = position

    longest_same_row = {
        "length": 0,
        "start_tick": None,
        "end_tick": None,
        "row": None,
    }
    row_start = None
    previous_row = None
    for index, row in enumerate(trace):
        row_value = int(row["position"][1])
        if index == 0 or row_value != previous_row:
            row_start = index
        length = index - row_start + 1
        if length > longest_same_row["length"]:
            longest_same_row = {
                "length": length,
                "start_tick": int(trace[row_start]["tick"]),
                "end_tick": int(row["tick"]),
                "row": row_value,
            }
        previous_row = row_value

    warning = None
    if longest_same_position["length"] >= 200:
        warning = {
            "code": "AGENT_STUCK_IN_CORNER",
            **longest_same_position,
        }
    return {
        "trace_count": len(trace),
        "unique_cells_visited": len({
            tuple(row["position"]) for row in trace
        }),
        "every_50_ticks": intervals,
        "longest_same_position": longest_same_position,
        "longest_same_row": longest_same_row,
        "warning": warning,
        "phase_reset_records": world.phase_reset_records,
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


def _strictly_increasing(values: list[float]) -> bool:
    return all(
        right > left
        for left, right in zip(values, values[1:])
    )


def run() -> dict:
    calibration, diagnostic = _diagnose_dopamine_threshold()
    if calibration.get("halt") is not None:
        return {
            "stage": "S10",
            "status": "HALT",
            "halt": calibration["halt"],
            "method": {
                "formal_seed": FORMAL_SEED,
                "formal_ticks": FORMAL_TICKS,
                "formal_shift_tick": FORMAL_SHIFT_TICK,
                "phase1_hazard_rows": list(PHASE1_HAZARD_ROWS),
                "phase2_hazard_rows": list(PHASE2_HAZARD_ROWS),
                "phase2_reset_position": list(PHASE2_RESET),
                "diagnostic_seed": DIAGNOSTIC_SEED,
                "diagnostic_ticks": DIAGNOSTIC_TICKS,
            },
            "diagnostic": diagnostic,
            "threshold_calibration": calibration,
            "formal_run": None,
            "limited_conclusion": (
                "S10 only tests single-step immediate-Valence driven "
                "macro co-occurrence plasticity; it does not establish "
                "causal reasoning."
            ),
        }

    frozen_threshold = _load_frozen_threshold()
    learned = _run_closed_loop(
        seed=FORMAL_SEED,
        ticks=FORMAL_TICKS,
        shift_tick=FORMAL_SHIFT_TICK,
        dopamine_threshold=frozen_threshold,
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

    d_profile = _dopamine_profile(
        spine.dopamine_history,
        frozen_threshold,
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
    macro_break = all(phase2_macro_conditions.values())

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
    elif not macro_break:
        status = "FAIL"
        fail = {"code": "NO_MACRO_POLARIZATION_BREAK"}

    return {
        "stage": "S10",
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
            "diagnostic_seed": DIAGNOSTIC_SEED,
            "diagnostic_ticks": DIAGNOSTIC_TICKS,
            "selected_dopamine_threshold": frozen_threshold,
            "minimum_danger_per_phase": MIN_PHASE_DANGER,
        },
        "diagnostic": diagnostic,
        "threshold_calibration": calibration,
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
            "macro_weights": {
                "snapshots_every_200_ticks": macro_200,
                "phase1_end": phase1_end,
                "phase2_initial_1200": phase2_initial,
                "phase2_final_2000": phase2_final,
                "phase2_down_totals_1200_to_2000": phase2_down_totals,
                "conditions": phase2_macro_conditions,
                "macro_polarization_break": macro_break,
                "phase1_macro_polarization_established": (
                    phase1_macro_established
                ),
            },
            "dopamine": {
                **d_profile,
                "events": spine.dopamine_history,
                "unresolved_count": len(spine.pending_three_factor),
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
            "S10 only tests single-step immediate-Valence driven macro "
            "co-occurrence weight drift; it does not establish causal "
            "reasoning."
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
