"""S7 closed-loop world: asynchronous environment and reflex actions."""

from __future__ import annotations

import random
from collections import deque

from sandbox.event_bus import Event
from sandbox.l1_world import World as L1World, proprio_nodes
from sandbox.modules.base import BrainModule


class ClosedLoopWorld(BrainModule):
    """World has injected PRNG/state only; it has no Workspace dependency."""

    module_id = "World"
    processing_delay = 0.0
    subscriptions = frozenset({
        "spine.action_command",
        "world.sample",
        "world.random_decision",
        "world.tick",
        "world.update",
    })
    ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
    MOVE_VECTORS = {
        "UP": (0, -1),
        "DOWN": (0, 1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }

    def __init__(
        self,
        start=(5, 5),
        prng_seed: int = 20261103,
        max_ticks: int = 400,
        learned_action_selection: bool = False,
        emit_action_done: bool = False,
        phase_shift_tick: int | None = None,
        phase1_hazard_row: int = 9,
        phase2_hazard_row: int = 0,
        phase1_hazard_rows: tuple[int, ...] | list[int] | None = None,
        phase2_hazard_rows: tuple[int, ...] | list[int] | None = None,
        phase2_reset_position: tuple[int, int] | None = None,
        pain_profile: str = "linear_s12",
        hunger_enabled: bool = False,
        hunger_exploration_enabled: bool = False,
        hunger_increment: float = 0.01,
        stuck_reset_requires_pain_change: bool = False,
    ):
        super().__init__()
        self.environment = L1World(start=tuple(start))
        self.rng = random.Random(int(prng_seed))
        self.max_ticks = int(max_ticks)
        self.learned_action_selection = bool(learned_action_selection)
        self.emit_action_done = bool(emit_action_done)
        self.phase_shift_tick = phase_shift_tick
        self.phase1_hazard_row = int(phase1_hazard_row)
        self.phase2_hazard_row = int(phase2_hazard_row)
        self.phase1_hazard_rows = (
            (self.phase1_hazard_row,)
            if phase1_hazard_rows is None
            else tuple(int(row) for row in phase1_hazard_rows)
        )
        self.phase2_hazard_rows = (
            (self.phase2_hazard_row,)
            if phase2_hazard_rows is None
            else tuple(int(row) for row in phase2_hazard_rows)
        )
        self.phase2_reset_position = (
            tuple(phase2_reset_position)
            if phase2_reset_position is not None
            else None
        )
        self.pain_profile = str(pain_profile)
        if self.pain_profile not in {
            "linear_s12",
            "linear_s15",
            "quadratic_s11",
        }:
            raise ValueError(f"unknown pain profile: {pain_profile}")
        for row in self.phase1_hazard_rows + self.phase2_hazard_rows:
            if not 0 <= row < 10:
                raise ValueError(f"hazard row outside canvas: {row}")
        if self.phase2_reset_position is not None:
            x, y = self.phase2_reset_position
            if not (0 <= x < 10 and 0 <= y < 10):
                raise ValueError(
                    f"phase2 reset outside canvas: {self.phase2_reset_position}"
                )
        self.phase = 1
        self.hazard_rows = (
            self.phase1_hazard_rows
            if phase_shift_tick is not None else ()
        )
        self.hazard_row = self.hazard_rows[0] if self.hazard_rows else None
        self.position_trace: list[dict] = []
        self.phase_reset_records: list[dict] = []
        self.current_pain = self._pain_at_position(
            tuple(self.environment.pos)
        )
        self.hunger_enabled = bool(hunger_enabled)
        self.hunger_exploration_enabled = bool(
            hunger_exploration_enabled
        )
        self.hunger_increment = float(hunger_increment)
        if self.hunger_increment < 0.0:
            raise ValueError("hunger_increment must be non-negative")
        self.stuck_reset_requires_pain_change = bool(
            stuck_reset_requires_pain_change
        )
        if self.hunger_exploration_enabled:
            self.subscriptions = self.subscriptions | {
                "world.hunger_decision",
            }
        self.hunger = 0.0
        self.current_effective_pain = self.current_pain
        self._last_safe = self.current_pain < 0.1
        self.hunger_event_records: list[dict] = []
        self.hunger_peak = 0.0
        self.direction_stuck_counts = {
            action: 0 for action in self.ACTIONS
        }
        self.direction_move_streaks = {
            action: 0 for action in self.ACTIONS
        }
        self.direction_stuck_increment_count = 0
        self.direction_blacklist_clear_count = 0
        self._pending_pain_by_tick: dict[int, float] = {}
        self._pending_base_pain_by_tick: dict[int, float] = {}
        self._hunger_decision_ticks: set[int] = set()
        self.direction_history: list[dict] = []
        self.freshness_random_count = 0
        self.baseline_random_count = 0
        self.last_action: str | None = None
        self.last_result = "STAYED"
        self.last_collision = False
        self.last_trail_new = False
        self.last_stable = True
        self._pending_commands: dict[int, Event] = {}
        self._scheduled_danger_updates: set[int] = set()
        self._danger_resolved_ticks: set[int] = set()
        self._random_decided_ticks: set[int] = set()
        self._last_update_at: float | None = None
        self.last_action_record: dict | None = None
        self.action_records: list[dict] = []
        self.danger_decisions: list[dict] = []
        self.decision_sequence: list[dict] = []
        self.random_attempt_count = 0
        self.random_move_count = 0
        self.random_skipped_for_danger_count = 0
        self.danger_decision_count = 0
        self.danger_move_count = 0
        self.stuck_at_boundary_count = 0
        self.stuck_at_center_count = 0
        self.boundary_collision_count = 0
        self.raw_action_command_count = 0
        self.hunger_action_count = 0
        self.hunger_safe_decision_count = 0
        self.hunger_danger_decision_count = 0
        self.hunger_move_count = 0
        self.hunger_safe_move_count = 0
        self.hunger_danger_move_count = 0
        self.phase1_danger_window = deque(maxlen=30)
        self.world_tick_timestamps: list[dict] = []

    def handle_event(self, event: Event) -> None:
        if event.topic == "world.tick":
            self.record_world_tick_time(
                int(event.payload["tick"]),
                event.timestamp,
            )
            tick = int(event.payload["tick"])
            if (
                self.phase_shift_tick is not None
                and self.phase == 1
                and tick > self.phase_shift_tick
            ):
                self.environment_shift()
            self._advance_hunger(tick)
            if (
                self.hunger_exploration_enabled
                and self.hunger > 0.2
                and tick not in self._hunger_decision_ticks
            ):
                self._hunger_decision_ticks.add(tick)
                self.emit(
                    "world.hunger_decision",
                    {"tick": tick},
                    delay=0.35,
                    caused_by=event,
                )
            if tick < self.max_ticks:
                self.emit(
                    "world.sample",
                    {"tick": tick + 1},
                    delay=0.05,
                    caused_by=event,
                )
            if tick % 10 == 0:
                # Give the full per-tick neural chain time to deliver a
                # danger command before the random-walk decision.
                self.emit(
                    "world.random_decision",
                    {"tick": tick},
                    delay=0.4,
                    caused_by=event,
                )
            return
        if event.topic == "world.sample":
            tick = int(event.payload["tick"])
            if tick <= self.max_ticks:
                self.emit(
                    "world.tick",
                    self.observation(tick),
                    delay=1e-6,
                    caused_by=event,
                )
            return
        if event.topic == "spine.action_command":
            self._receive_action_command(event)
            return
        if event.topic == "world.random_decision":
            self._decide_random_walk(int(event.payload["tick"]), event)
            return
        if event.topic == "world.hunger_decision":
            self._request_hunger_action(
                int(event.payload["tick"]),
                event,
            )
            return
        if event.topic == "world.update":
            self._resolve_update(event)
            return
        raise ValueError(event.topic)

    def _observation_grid(self) -> list[list[float]]:
        grid = [[0.0 for _ in range(10)] for _ in range(10)]
        for hazard_row in self.hazard_rows:
            for x in range(10):
                grid[x][hazard_row] = 1.0
        for x, y in self.environment.trail:
            grid[x][y] = 0.5
        x, y = self.environment.pos
        grid[x][y] = 1.0
        return grid

    def _pain_at_position(self, position: tuple[int, int]) -> float:
        """Continuous physical valence; never derived from visual novelty."""
        y = int(position[1])
        if not 0 <= y < 10:
            raise ValueError(f"pain position outside canvas: {position}")
        if self.pain_profile == "quadratic_s11":
            if self.phase == 1:
                pain = (y / 9.0) ** 2
            else:
                pain = (1.0 - y / 9.0) ** 2
        elif self.pain_profile == "linear_s15" and self.phase == 2:
            if y <= 1:
                pain = 1.0
            else:
                pain = max(0.0, (9.0 - y) / 8.0)
        elif self.phase == 1:
            pain = y / 9.0
        else:
            pain = max(0.0, (9.0 - y) / 7.0)
        return min(1.0, max(0.0, pain))

    def _effective_pain(self) -> float:
        return min(
            1.0,
            self.current_pain + min(self.hunger, 0.3),
        )

    def _record_hunger_event(
        self,
        tick: int,
        event: str,
        **extra,
    ) -> None:
        if not self.hunger_enabled:
            return
        self.hunger_event_records.append({
            "tick": int(tick),
            "event": event,
            "position": list(self.environment.pos),
            "pain": self.current_pain,
            "hunger": self.hunger,
            "effective_pain": self.current_effective_pain,
            **extra,
        })

    def _advance_hunger(self, tick: int) -> None:
        if not self.hunger_enabled:
            self.current_effective_pain = self.current_pain
            return
        safe = self.current_pain < 0.1
        if safe:
            if not self._last_safe:
                self._record_hunger_event(tick, "SAFE_START")
            self.hunger += self.hunger_increment
            self.hunger_peak = max(self.hunger_peak, self.hunger)
            self.current_effective_pain = self._effective_pain()
            if tick % 10 == 0:
                self._record_hunger_event(tick, "INCREMENT")
            self._last_safe = True
            return
        if self.hunger > 0.0 or self._last_safe:
            self._record_hunger_event(
                tick,
                "RESET",
                hunger_before_reset=self.hunger,
            )
        self.hunger = 0.0
        self.current_effective_pain = self.current_pain
        self._last_safe = False

    def observation(self, tick: int) -> dict:
        if (
            self.phase_shift_tick is not None
            and self.phase == 1
            and tick > self.phase_shift_tick
        ):
            self.environment_shift()
        pos = self.environment.pos
        if not self.position_trace or self.position_trace[-1]["tick"] != tick:
            self.position_trace.append({
                "tick": tick,
                "position": list(pos),
                "phase": self.phase,
                "hazard_rows": list(self.hazard_rows),
            })
        nodes = proprio_nodes(
            pos,
            self.last_action,
            self.last_result,
            self.last_collision,
            self.last_trail_new,
            self.last_stable,
        )
        payload = {
            "tick": tick,
            "grid": self._observation_grid(),
            "position": list(pos),
            "action": self.last_action,
            "flash": self.last_collision,
            "phase": self.phase,
            "hazard_row": self.hazard_row,
            "hazard_rows": list(self.hazard_rows),
            "pain": self.current_pain,
            "pain_effective": self.current_effective_pain,
            "hunger": self.hunger,
            "pain_profile": self.pain_profile,
            "proprio": {
                "nodes": [f"p:{node}" for node in sorted(nodes)],
                "summary": {
                    "pos": list(pos),
                    "result": self.last_result,
                    "collision": self.last_collision,
                },
            },
        }
        self.last_collision = False
        return payload

    def environment_shift(self) -> None:
        """Change the passable high-contrast band and optional physical reset."""
        previous = list(self.environment.pos)
        self.phase = 2
        self.hazard_rows = self.phase2_hazard_rows
        self.hazard_row = self.hazard_rows[0]
        if self.phase2_reset_position is not None:
            self.environment.pos = self.phase2_reset_position
        self.current_pain = self._pain_at_position(
            tuple(self.environment.pos)
        )
        if self.current_pain >= 0.1:
            self.hunger = 0.0
        self.current_effective_pain = self._effective_pain()
        self._last_safe = self.current_pain < 0.1
        self.phase_reset_records.append({
            "phase": 2,
            "previous_position": previous,
            "position": list(self.environment.pos),
            "hazard_rows": list(self.hazard_rows),
            "pain": self.current_pain,
            "pain_effective": self.current_effective_pain,
            "hunger": self.hunger,
            "pain_profile": self.pain_profile,
        })

    def record_world_tick_time(self, tick: int, timestamp: float) -> None:
        self.world_tick_timestamps.append({
            "tick": tick,
            "timestamp": timestamp,
        })
        if self.last_action_record is not None:
            self.last_action_record["next_world_tick_timestamp"] = timestamp

    def _receive_action_command(self, event: Event) -> None:
        self.raw_action_command_count += 1
        tick = int(event.payload["tick"])
        trigger_source = str(
            event.payload.get("trigger_source", "VISUAL_DIFFERENCE")
        )
        if trigger_source == "HUNGER":
            if (
                tick in self._pending_commands
                or tick in self._danger_resolved_ticks
            ):
                return
            self.hunger_action_count += 1
        self._pending_pain_by_tick.setdefault(
            tick,
            self.current_effective_pain,
        )
        self._pending_base_pain_by_tick.setdefault(
            tick,
            self.current_pain,
        )
        previous = self._pending_commands.get(tick)
        if (
            previous is None
            or (
                previous.payload.get("trigger_source") == "HUNGER"
                and trigger_source != "HUNGER"
            )
            or (
                previous.payload.get("trigger_source")
                == trigger_source
                and int(event.payload.get("source_event_seq", -1))
                > int(previous.payload.get("source_event_seq", -1))
            )
        ):
            self._pending_commands[tick] = event
        if (
            tick not in self._scheduled_danger_updates
            and tick not in self._danger_resolved_ticks
        ):
            self._scheduled_danger_updates.add(tick)
            self.emit(
                "world.update",
                {
                    "kind": (
                        "HUNGER_DECISION"
                        if trigger_source == "HUNGER"
                        else "DANGER_DECISION"
                    ),
                    "tick": tick,
                },
                delay=0.1,
                caused_by=event,
            )

    def _decide_random_walk(self, tick: int, caused_by: Event) -> None:
        if tick in self._random_decided_ticks:
            return
        self._random_decided_ticks.add(tick)
        if tick in self._pending_commands or tick in self._danger_resolved_ticks:
            self.random_skipped_for_danger_count += 1
            return
        if (
            self.hunger_exploration_enabled
            and self.hunger > 0.2
        ):
            self.random_skipped_for_danger_count += 1
            return
        self.random_attempt_count += 1
        action = self._choose_random_walk_action(tick)
        self._schedule_action_update(
            tick=tick,
            action=action,
            source="RANDOM_WALK",
            caused_by=caused_by,
        )

    def _request_hunger_action(
        self,
        tick: int,
        caused_by: Event,
    ) -> None:
        if tick in self._pending_commands or tick in self._danger_resolved_ticks:
            return
        self.emit(
            "world.hunger_request",
            {
                "tick": tick,
                "coordinate": list(self.environment.pos),
                "position": list(self.environment.pos),
                "pain": self.current_pain,
                "pain_effective": self.current_effective_pain,
                "hunger": self.hunger,
                "stuck_counts": dict(self.direction_stuck_counts),
            },
            delay=0.0,
            target_module="Spine",
            caused_by=caused_by,
        )

    def _choose_random_walk_action(self, tick: int) -> str:
        if self.current_pain >= 0.1:
            self.baseline_random_count += 1
            return self.rng.choice(self.ACTIONS)
        recent_counts = {action: 0 for action in self.ACTIONS}
        for row in self.direction_history:
            row_tick = int(row["tick"])
            if tick - 100 < row_tick < tick:
                recent_counts[row["action"]] += 1
        unseen = [
            action for action in self.ACTIONS
            if recent_counts[action] == 0
        ]
        self.freshness_random_count += 1
        return self.rng.choice(unseen if unseen else self.ACTIONS)

    def _schedule_action_update(
        self,
        *,
        tick: int,
        action: str,
        source: str,
        caused_by: Event,
        extra: dict | None = None,
    ) -> Event:
        return self.emit(
            "world.update",
            {
                "kind": "MOVE",
                "tick": tick,
                "action": action,
                "action_source": source,
                "trigger_timestamp": caused_by.timestamp,
                **(extra or {}),
            },
            delay=0.1,
            caused_by=caused_by,
        )

    def _record_decision(
        self,
        tick: int,
        action: str,
        source: str,
        blocked: bool,
    ) -> None:
        self.decision_sequence.append({
            "tick": tick,
            "action": action,
            "source": source,
            "blocked": blocked,
        })

    def _record_command_decision(self, decision: dict) -> None:
        if decision["counts_as_danger"]:
            self.danger_decisions.append(decision)
            if decision["phase"] == 1:
                self.phase1_danger_window.append({
                    "tick": decision["tick"],
                    "action": decision.get(
                        "selected_action",
                        decision["action"],
                    ),
                    "result": decision["result"],
                    "trigger_source": decision["trigger_source"],
                })
        elif decision["trigger_source"] == "HUNGER":
            self.hunger_safe_decision_count += 1

    def _resolve_retreat(self, tick: int, update: Event) -> dict | None:
        command = self._pending_commands.pop(tick, None)
        self._scheduled_danger_updates.discard(tick)
        pain_before = self._pending_pain_by_tick.pop(
            tick,
            self.current_effective_pain,
        )
        pain_base_before = self._pending_base_pain_by_tick.pop(
            tick,
            self.current_pain,
        )
        if command is None or tick in self._danger_resolved_ticks:
            return None
        self._danger_resolved_ticks.add(tick)
        trigger_source = str(
            command.payload.get("trigger_source", "VISUAL_DIFFERENCE")
        )
        counts_as_danger = (
            trigger_source == "VISUAL_DIFFERENCE"
            or (
                trigger_source == "HUNGER"
                and pain_base_before >= 0.1
            )
        )
        if counts_as_danger:
            self.danger_decision_count += 1
            if trigger_source == "HUNGER":
                self.hunger_danger_decision_count += 1
        action_source = (
            "HUNGER_EXPLORATION"
            if trigger_source == "HUNGER"
            else "DANGER_RETREAT"
        )
        target = command.payload.get("coordinate")
        ax, ay = self.environment.pos
        decision = {
            "tick": tick,
            "agent_position": [ax, ay],
            "danger_coordinate": target,
            "danger_signal_timestamp": command.payload.get(
                "danger_signal_timestamp"
            ),
            "action_command_timestamp": command.timestamp,
            "world_update_timestamp": update.timestamp,
            "trigger_reason": command.payload.get("trigger_reason"),
            "best_similarity": command.payload.get("best_similarity"),
            "visual_distance": command.payload.get("visual_distance"),
            "retrieval_threshold": command.payload.get(
                "retrieval_threshold"
            ),
            "retinal_edges": command.payload.get("retinal_edges"),
            "phase": self.phase,
            "trigger_source": trigger_source,
            "counts_as_danger": counts_as_danger,
            "pain_before": pain_before,
            "pain_base_before": pain_base_before,
            "pain_after": None,
            "delta_pain": None,
            "action": None,
            "selected_action": None,
            "result": None,
        }
        if self.learned_action_selection:
            action = command.payload.get("suggested_action")
            if action not in self.ACTIONS:
                raise ValueError(
                    f"invalid learned action: {action!r}"
                )
        else:
            if target is None:
                self.stuck_at_center_count += 1
                self._record_decision(tick, "STUCK", "STUCK_AT_CENTER", True)
                decision["action"] = "STUCK"
                decision["result"] = "STUCK_AT_CENTER"
                self._record_command_decision(decision)
                return None
            x, y = int(target[0]), int(target[1])
            dx, dy = ax - x, ay - y
            if dx == 0 and dy == 0:
                self.stuck_at_center_count += 1
                self._record_decision(tick, "STUCK", "STUCK_AT_CENTER", True)
                decision["action"] = "STUCK"
                decision["result"] = "STUCK_AT_CENTER"
                self._record_command_decision(decision)
                return None
            if abs(dx) >= abs(dy):
                action = "RIGHT" if dx > 0 else "LEFT"
            else:
                action = "DOWN" if dy > 0 else "UP"
        decision["selected_action"] = action
        mx, my = self.MOVE_VECTORS[action]
        nx, ny = ax + mx, ay + my
        if not (0 <= nx < 10 and 0 <= ny < 10):
            self.stuck_at_boundary_count += 1
            self.boundary_collision_count += 1
            self._update_direction_memory(
                action,
                moved=False,
                collision=True,
                delta_pain=0.0,
            )
            self._record_decision(tick, "STUCK", "STUCK_AT_BOUNDARY", True)
            decision["action"] = "STUCK"
            decision["result"] = "STUCK_AT_BOUNDARY"
            self._record_command_decision(decision)
            return None
        self._record_decision(tick, action, action_source, False)
        decision["action"] = action
        decision["result"] = "MOVED"
        self._record_command_decision(decision)
        return {
            "tick": tick,
            "action": action,
            "source": action_source,
            "trigger_source": trigger_source,
            "counts_as_danger": counts_as_danger,
            "pos_before": [ax, ay],
            "pos_after": None,
            "moved": None,
            "collision": False,
            "update_timestamp": update.timestamp,
            "next_world_tick_timestamp": None,
            "danger_signal_timestamp": command.payload.get(
                "danger_signal_timestamp"
            ),
            "action_command_timestamp": command.timestamp,
            "danger_coordinate": target,
            "phase": self.phase,
            "trigger_reason": command.payload.get("trigger_reason"),
            "best_similarity": command.payload.get("best_similarity"),
            "visual_distance": command.payload.get("visual_distance"),
            "retrieval_threshold": command.payload.get(
                "retrieval_threshold"
            ),
            "retinal_edges": command.payload.get("retinal_edges"),
            "trigger_timestamp": update.payload.get("trigger_timestamp"),
            "retina_input_timestamp": None,
            "retina_output_timestamp": None,
            "pain_before": pain_before,
            "pain_base_before": pain_base_before,
            "pain_after": None,
            "delta_pain": None,
        }

    def _resolve_random(self, event: Event) -> dict:
        tick = int(event.payload["tick"])
        action = str(event.payload["action"])
        ax, ay = self.environment.pos
        mx, my = self.MOVE_VECTORS[action]
        nx, ny = ax + mx, ay + my
        blocked = not (0 <= nx < 10 and 0 <= ny < 10)
        pain_before = self.current_effective_pain
        self._record_decision(tick, action, "RANDOM_WALK", blocked)
        return {
            "tick": tick,
            "action": action,
            "source": "RANDOM_WALK",
            "pos_before": [ax, ay],
            "pos_after": None,
            "moved": None,
            "collision": blocked,
            "update_timestamp": event.timestamp,
            "next_world_tick_timestamp": None,
            "danger_signal_timestamp": None,
            "action_command_timestamp": None,
            "danger_coordinate": None,
            "phase": self.phase,
            "trigger_timestamp": event.payload.get("trigger_timestamp"),
            "retina_input_timestamp": None,
            "retina_output_timestamp": None,
            "pain_before": pain_before,
            "pain_base_before": self.current_pain,
            "pain_after": None,
            "delta_pain": None,
        }

    def _resolve_update(self, event: Event) -> None:
        record = None
        if event.payload.get("kind") in {
            "DANGER_DECISION",
            "HUNGER_DECISION",
        }:
            record = self._resolve_retreat(int(event.payload["tick"]), event)
        elif event.payload.get("kind") == "MOVE" and (
            event.payload.get("action_source") == "RANDOM_WALK"
        ):
            record = self._resolve_random(event)
        else:
            raise ValueError(f"unknown world.update kind: {event.payload}")
        if record is not None:
            self._apply_action_record(record, event)

    def _apply_action_record(self, record: dict, event: Event) -> None:
        action = str(record["action"])
        result = self.environment.step(action)
        self.current_pain = self._pain_at_position(
            tuple(self.environment.pos)
        )
        if self.hunger_enabled and self.current_pain >= 0.1:
            if self.hunger > 0.0:
                self._record_hunger_event(
                    int(event.payload["tick"]),
                    "RESET_ON_MOVE",
                    hunger_before_reset=self.hunger,
                )
            self.hunger = 0.0
        self.current_effective_pain = self._effective_pain()
        self._last_safe = self.current_pain < 0.1
        self.last_action = action
        self.last_result = result["result"]
        self.last_collision = bool(result["collision"])
        self.last_trail_new = bool(result["trail_new"])
        self.last_stable = bool(result["stable"])
        self._last_update_at = event.timestamp
        moved = result["pos_after"] != result["pos_before"]
        record["pos_after"] = list(result["pos_after"])
        record["moved"] = moved
        record["collision"] = bool(result["collision"])
        if not moved and bool(result["collision"]):
            self.stuck_at_boundary_count += 1
            self.boundary_collision_count += 1
        pain_before = float(record.get("pain_before", self.current_pain))
        pain_base_before = float(
            record.get("pain_base_before", pain_before)
        )
        record["pain_base_after"] = self.current_pain
        record["pain_after"] = self.current_effective_pain
        record["delta_pain"] = pain_before - self.current_effective_pain
        record["hunger"] = self.hunger
        self._update_direction_memory(
            action,
            moved=moved,
            collision=bool(result["collision"]),
            delta_pain=float(record["delta_pain"]),
        )
        record["stuck_count"] = self.direction_stuck_counts[action]
        if record["source"] == "RANDOM_WALK" and moved:
            self.random_move_count += 1
        if record.get("counts_as_danger") and moved:
            self.danger_move_count += 1
        if record["source"] == "HUNGER_EXPLORATION" and moved:
            self.hunger_move_count += 1
            if record.get("counts_as_danger"):
                self.hunger_danger_move_count += 1
            else:
                self.hunger_safe_move_count += 1
        self.action_records.append(record)
        self.last_action_record = record
        if moved and self.emit_action_done:
            tick = int(event.payload["tick"])
            source = str(record["source"])
            self.emit(
                "world.action_done",
                {
                    "tick": tick,
                    "action": action,
                    "action_source": source,
                    "trigger_source": record.get(
                        "trigger_source",
                        "VISUAL_DIFFERENCE",
                    ),
                    "counts_as_danger": record.get(
                        "counts_as_danger",
                        source == "DANGER_RETREAT",
                    ),
                    "phase": self.phase,
                    "surprise_value": record.get("visual_distance"),
                    "best_similarity": record.get("best_similarity"),
                    "retrieval_threshold": record.get("retrieval_threshold"),
                    "retinal_edges": record.get("retinal_edges"),
                    "position_before": record.get("pos_before"),
                    "position_after": record.get("pos_after"),
                    "pain_before": record.get("pain_before"),
                    "pain_after": record.get("pain_after"),
                    "pain_base_before": pain_base_before,
                    "pain_base_after": record.get("pain_base_after"),
                    "delta_pain": record.get("delta_pain"),
                    "hunger": record.get("hunger"),
                },
                caused_by=event,
            )
        if moved:
            self.direction_history.append({
                "tick": int(event.payload["tick"]),
                "action": action,
                "source": record["source"],
                "phase": self.phase,
            })

    def _update_direction_memory(
        self,
        action: str,
        *,
        moved: bool,
        collision: bool,
        delta_pain: float,
    ) -> None:
        if not moved and collision:
            self.direction_stuck_counts[action] += 1
            self.direction_stuck_increment_count += 1
            self.direction_move_streaks[action] = 0
            return
        if not moved:
            return
        if (
            self.stuck_reset_requires_pain_change
            and abs(delta_pain) <= 1e-12
        ):
            return
        streak = self.direction_move_streaks[action] + 1
        if streak >= 2:
            if self.direction_stuck_counts[action] > 0:
                self.direction_blacklist_clear_count += 1
            self.direction_stuck_counts[action] = 0
            streak = 0
        self.direction_move_streaks[action] = streak

