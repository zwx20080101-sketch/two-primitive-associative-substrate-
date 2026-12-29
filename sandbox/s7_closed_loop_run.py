"""S7: event-driven closed-loop world with spinal action commands."""

from __future__ import annotations

import argparse
import gc
import json
import math
import tracemalloc
from collections import Counter
from pathlib import Path

from sandbox.event_bus import BrainHalt
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.modules.world import ClosedLoopWorld
from sandbox.s4_modulation_run import _entropy, _summary

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "s7_closed_loop.json"
TICKS = 400
DEFAULT_SEED = 20261103
START = (5, 5)


def _movement_positions(records: list[dict], source: str | None = None) -> set:
    return {
        tuple(record["pos_after"])
        for record in records
        if record["moved"]
        and (source is None or record["source"] == source)
    }


def _run_case(
    operator: str,
    workspace_enabled: bool,
    *,
    prng_seed: int,
    ticks: int,
) -> dict:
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
        enable_workspace=workspace_enabled,
        reflex_action_to_world=True,
    )
    world = ClosedLoopWorld(
        start=START,
        prng_seed=prng_seed,
        max_ticks=ticks,
    )
    registry.bus.register(world)

    halt = None
    try:
        registry.bus.inject_world_tick(world.observation(1))
        registry.bus.run_until_idle(
            target_world_ticks=ticks,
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

    actual_moves = world.random_move_count + world.danger_move_count
    positions = _movement_positions(world.action_records)
    random_positions = _movement_positions(
        world.action_records,
        source="RANDOM_WALK",
    )
    danger_positions = _movement_positions(
        world.action_records,
        source="DANGER_RETREAT",
    )
    trace_times = [row.timestamp for row in registry.bus.trace]
    time_backward_steps = sum(
        later < earlier
        for earlier, later in zip(trace_times, trace_times[1:])
    )
    time_equal_steps = sum(
        later == earlier
        for earlier, later in zip(trace_times, trace_times[1:])
    )
    workspace_logs = registry.workspace.logs if registry.workspace else []
    focus_values = [
        str(log["focus_node"])
        for log in workspace_logs
        if log.get("broadcast")
    ]
    situation_counts = (
        registry.workspace.situation_counts.as_dict()
        if registry.workspace
        else {}
    )
    raw_danger = registry.spine.danger_signal_count
    merged_danger = len(registry.spine.action_command_history)
    visual_danger = sum(
        row.get("trigger_reason") == "VISUAL_DIFFERENCE"
        for row in registry.spine.action_command_history
    )
    collision_fallback = sum(
        row.get("trigger_reason") == "COLLISION_FLAG_FALLBACK"
        for row in registry.spine.action_command_history
    )
    random_blocked = sum(
        record["source"] == "RANDOM_WALK" and not record["moved"]
        for record in world.action_records
    )
    boundary_rate = (
        world.boundary_collision_count / actual_moves
        if actual_moves else None
    )
    tick_times = [
        row["timestamp"] for row in world.world_tick_timestamps
    ]
    retina_times = registry.retina.timing_history
    for record in world.action_records:
        update_time = record["update_timestamp"]
        next_tick_time = next(
            (timestamp for timestamp in tick_times if timestamp > update_time),
            None,
        )
        next_retina = next(
            (
                timing for timing in retina_times
                if timing["world_tick_timestamp"] > update_time
            ),
            None,
        )
        record["next_world_tick_timestamp"] = next_tick_time
        record["retina_input_timestamp"] = (
            next_retina["world_tick_timestamp"]
            if next_retina is not None else None
        )
        record["retina_output_timestamp"] = (
            next_retina["retina_output_timestamp"]
            if next_retina is not None else None
        )
    retina_by_tick = {
        row["tick"]: row
        for row in registry.retina.edge_history
    }
    for decision in world.danger_decisions:
        retina_row = retina_by_tick.get(decision["tick"], {})
        previous_edges = retina_by_tick.get(
            decision["tick"] - 1,
            {},
        ).get("edges")
        decision["retina_output_timestamp"] = retina_row.get(
            "retina_output_timestamp"
        )
        decision["previous_retinal_edges"] = previous_edges
        decision["retinal_changed"] = (
            previous_edges is not None
            and decision.get("retinal_edges") is not None
            and previous_edges != decision["retinal_edges"]
        )
    decisions_by_tick = {
        row["tick"]: row for row in world.danger_decisions
    }
    for record in world.action_records:
        if record.get("source") != "DANGER_RETREAT":
            continue
        decision = decisions_by_tick.get(record["tick"])
        if decision is not None:
            record["previous_retinal_edges"] = decision[
                "previous_retinal_edges"
            ]
            record["retinal_changed"] = decision["retinal_changed"]
            record["trigger_retina_output_timestamp"] = decision.get(
                "retina_output_timestamp"
            )
    first_action = next(
        (
            record for record in world.action_records
            if record.get("source") == "DANGER_RETREAT"
            and record.get("moved") is True
            and record.get("retinal_changed") is True
            and record.get("retinal_edges")
            and record.get("danger_signal_timestamp") is not None
            and record.get("retina_output_timestamp") is not None
        ),
        None,
    )
    if first_action is None:
        first_action = next(
            (
                record for record in reversed(world.action_records)
                if record.get("retina_output_timestamp") is not None
            ),
            None,
        )

    return {
        "operator": operator,
        "workspace_enabled": workspace_enabled,
        "completed": halt is None and metrics["world_ticks_processed"] == ticks,
        "halt": halt,
        "bus": metrics,
        "event_seq": {
            "initial": 0,
            "first_event": (
                registry.bus.trace[0].event_seq if registry.bus.trace else None
            ),
            "last_event": (
                registry.bus.trace[-1].event_seq if registry.bus.trace else None
            ),
        },
        "time": {
            "max_simulation_time": registry.bus.max_simulation_time,
            "time_backward_steps": time_backward_steps,
            "equal_timestamp_steps": time_equal_steps,
            "nondecreasing": time_backward_steps == 0,
        },
        "workspace": {
            "situation_counts": situation_counts,
            "log_count": len(workspace_logs),
            "broadcast_count": len(focus_values),
            "focus_entropy": _entropy(focus_values),
            "warnings": (
                registry.workspace.warnings.as_dict()
                if registry.workspace else {}
            ),
        },
        "glia": {
            "rate_t": 0.5,
            "weight_scale": 1.0,
            "modulation_request_count": (
                registry.workspace.modulation_request_count
                if registry.workspace else 0
            ),
        },
        "actions": {
            "actual_move_count": actual_moves,
            "random_attempt_count": world.random_attempt_count,
            "random_move_count": world.random_move_count,
            "random_blocked_count": random_blocked,
            "danger_signal_total": raw_danger,
            "visual_difference_count": visual_danger,
            "collision_fallback_count": collision_fallback,
            "danger_signal_ticks": [
                row["tick"] for row in registry.spine.action_command_history
            ],
            "min_danger_signal_interval": (
                min(
                    later["tick"] - earlier["tick"]
                    for earlier, later in zip(
                        registry.spine.action_command_history,
                        registry.spine.action_command_history[1:],
                    )
                )
                if len(registry.spine.action_command_history) > 1
                else None
            ),
            "merged_danger_decision_count": merged_danger,
            "danger_move_count": world.danger_move_count,
            "stuck_at_boundary_count": world.stuck_at_boundary_count,
            "stuck_at_center_count": world.stuck_at_center_count,
            "effective_retreat_rate": (
                world.danger_move_count / merged_danger
                if merged_danger else None
            ),
            "boundary_collision_count": world.boundary_collision_count,
            "boundary_collision_rate": boundary_rate,
            "source_distribution": {
                "RANDOM_WALK": (
                    world.random_move_count / actual_moves
                    if actual_moves else 0.0
                ),
                "DANGER_RETREAT": (
                    world.danger_move_count / actual_moves
                    if actual_moves else 0.0
                ),
                "STUCK_AT_BOUNDARY": (
                    world.stuck_at_boundary_count / raw_danger
                    if raw_danger else None
                ),
                "STUCK_AT_CENTER": (
                    world.stuck_at_center_count / raw_danger
                    if raw_danger else None
                ),
            },
            "coverage": {
                "unique_positions": len(positions),
                "coverage_rate": (
                    len(positions) / actual_moves if actual_moves else 0.0
                ),
                "random_unique_positions": len(random_positions),
                "random_coverage_rate": (
                    len(random_positions) / world.random_move_count
                    if world.random_move_count else 0.0
                ),
                "danger_unique_positions": len(danger_positions),
                "danger_coverage_rate": (
                    len(danger_positions) / world.danger_move_count
                    if world.danger_move_count else 0.0
                ),
            },
            "decision_sequence": world.decision_sequence,
            "trajectory": [
                {
                    "tick": row["tick"],
                    "action": row["action"],
                    "source": row["source"],
                    "pos_before": row["pos_before"],
                    "pos_after": row["pos_after"],
                    "moved": row["moved"],
                    "collision": row["collision"],
                }
                for row in world.action_records
            ],
            "danger_coordinate_sequence": [
                {
                    "tick": row["tick"],
                    "coordinate": row["coordinate"],
                    "trigger_reason": row.get("trigger_reason"),
                    "best_similarity": row.get("best_similarity"),
                    "visual_distance": row.get("visual_distance"),
                    "retrieval_threshold": row.get("retrieval_threshold"),
                    "retinal_edges": row.get("retinal_edges"),
                    "danger_signal_timestamp": row["danger_signal_timestamp"],
                    "action_command_timestamp": row["timestamp"],
                    "merged_signal_count": row["merged_signal_count"],
                }
                for row in registry.spine.action_command_history
            ],
            "danger_decisions": world.danger_decisions,
            "first_20_decisions": world.decision_sequence[:20],
            "timing_chain": first_action,
        },
        "retina": {
            "self_edge_ratio": _summary(registry.retina.self_edge_ratios),
            "timing_tick_count": len(registry.retina.timing_history),
            "edge_history": registry.retina.edge_history,
        },
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def run(prng_seed: int = DEFAULT_SEED, ticks: int = TICKS) -> dict:
    a_workspace = _run_case(
        "predictive",
        workspace_enabled=True,
        prng_seed=prng_seed,
        ticks=ticks,
    )
    b1_workspace = _run_case(
        "retrieval",
        workspace_enabled=True,
        prng_seed=prng_seed,
        ticks=ticks,
    )
    a_no_workspace = _run_case(
        "predictive",
        workspace_enabled=False,
        prng_seed=prng_seed,
        ticks=ticks,
    )

    x_topics = a_workspace["bus"]["topic_counts"]
    y_topics = a_no_workspace["bus"]["topic_counts"]
    topic_diff = {
        topic: x_topics.get(topic, 0) - y_topics.get(topic, 0)
        for topic in sorted(set(x_topics) | set(y_topics))
        if x_topics.get(topic, 0) != y_topics.get(topic, 0)
    }
    decoupled = (
        a_workspace["actions"]["decision_sequence"]
        == a_no_workspace["actions"]["decision_sequence"]
        and a_workspace["actions"]["danger_coordinate_sequence"]
        == a_no_workspace["actions"]["danger_coordinate_sequence"]
        and topic_diff == {"workspace.log": 400}
    )
    return {
        "stage": "S7",
        "world_ticks": ticks,
        "prng_seed": prng_seed,
        "start": list(START),
        "architecture_change": (
            "Spine -> World spine.action_command "
            "(spinal reflex action pathway)"
        ),
        "groups": {
            "A_workspace_enabled": a_workspace,
            "B1_workspace_enabled": b1_workspace,
        },
        "ablation": {
            "X_workspace_enabled": a_workspace,
            "Y_workspace_disabled": a_no_workspace,
            "topic_count_difference_X_minus_Y": topic_diff,
            "action_sequence_equal": (
                a_workspace["actions"]["decision_sequence"]
                == a_no_workspace["actions"]["decision_sequence"]
            ),
            "danger_coordinate_sequence_equal": (
                a_workspace["actions"]["danger_coordinate_sequence"]
                == a_no_workspace["actions"]["danger_coordinate_sequence"]
            ),
            "ROUTE_A_DECOUPLED": decoupled,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run(prng_seed=args.seed, ticks=args.ticks)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
