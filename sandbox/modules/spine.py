"""Spine skeleton: relay local activity and proprioception."""

import math
import random

from sandbox.event_bus import Event
from sandbox.modules.base import BrainModule


class Spine(BrainModule):
    module_id = "Spine"
    processing_delay = 0.02
    ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
    VISUAL_CACHE_SECONDS = 0.5
    DELTA_POOL = 1.0
    W_MAX = 10.0
    base_subscriptions = frozenset({
        "retina.output",
        "retina.flash_signal",
        "hippocampus.danger_signal",
    })

    def __init__(
        self,
        chemical_operators: bool = False,
        output_gating: bool = False,
        initial_glia_parameters: dict | None = None,
        reflex_action_to_world: bool = False,
        hebbian_learning: bool = False,
        learned_action_selection: bool = False,
        stdp_seed: int = 20261103,
        shadow_observer: bool = False,
        three_factor_learning: bool = False,
        exploration_rate: float = 0.0,
        tracked_visual_node: str | None = None,
        dopamine_threshold: float = 0.05,
        pain_valence_learning: bool = False,
        pain_threshold: float = 0.1,
        hunger_exploration_enabled: bool = False,
        hunger_selection_mode: str = "argmax",
    ):
        super().__init__()
        self.chemical_operators = bool(chemical_operators)
        self.output_gating = bool(output_gating)
        self.reflex_action_to_world = bool(reflex_action_to_world)
        self.hebbian_learning = bool(hebbian_learning)
        self.learned_action_selection = bool(learned_action_selection)
        self.shadow_observer = bool(shadow_observer)
        self.three_factor_learning = bool(three_factor_learning)
        self.exploration_rate = float(exploration_rate)
        self.tracked_visual_node = tracked_visual_node
        self.dopamine_threshold = float(dopamine_threshold)
        if not math.isfinite(self.dopamine_threshold):
            raise ValueError("dopamine_threshold must be finite")
        self.pain_valence_learning = bool(pain_valence_learning)
        self.pain_threshold = float(pain_threshold)
        if not math.isfinite(self.pain_threshold):
            raise ValueError("pain_threshold must be finite")
        self.hunger_exploration_enabled = bool(
            hunger_exploration_enabled
        )
        self.hunger_selection_mode = str(hunger_selection_mode)
        if self.hunger_selection_mode not in {
            "argmax",
            "anti_inertia_random",
            "stuck_adjusted_argmax",
        }:
            raise ValueError(
                f"unknown hunger selection mode: {hunger_selection_mode}"
            )
        self.subscriptions = (
            self.base_subscriptions | {"glia.modulation"}
            if self.chemical_operators
            else self.base_subscriptions
        )
        if self.reflex_action_to_world:
            self.subscriptions = self.subscriptions | {"spine.action_dispatch"}
        if self.hebbian_learning:
            self.subscriptions = self.subscriptions
            self.subscriptions = self.subscriptions | {
                "world.action_done",
                "hippocampus.surprise",
            }
        if self.hunger_exploration_enabled:
            self.subscriptions = self.subscriptions | {
                "world.hunger_request",
            }
        initial = dict(initial_glia_parameters or {})
        initial_rate = float(initial.get("rate_t", 0.5))
        initial_scale = float(initial.get("weight_scale", 1.0))
        self.glia_rate_t = initial_rate
        self.glia_weight_scale = initial_scale
        self._glia_auto_parameters = {
            "rate_t": initial_rate,
            "weight_scale": initial_scale,
        }
        self._glia_bias = {"rate_t": 0.0, "weight_scale": 0.0}
        self._glia_bias_expires_at: float | None = None
        self._glia_decay_tau = 2.0
        self.activation_history: list[dict] = []
        self.danger_signal_count = 0
        self._danger_by_tick: dict[int, Event] = {}
        self._scheduled_action_dispatch: set[int] = set()
        self.danger_signal_counts_by_tick: dict[int, int] = {}
        self.action_command_history: list[dict] = []
        self.recent_active_visuals: dict[str, tuple[float, float]] = {}
        self.action_weights: dict[tuple[str, str], float] = {}
        self.action_weight_updates: list[dict] = []
        self.direction_choice_history: list[dict] = []
        self.learning_rate_history: list[dict] = []
        self._stdp_rng = random.Random(int(stdp_seed))
        self._explore_rng = random.Random(int(stdp_seed) + 1)
        self._hunger_rng = random.Random(int(stdp_seed) + 3)
        self.hunger_random_branch_count = 0
        self.hunger_argmax_branch_count = 0
        self.hunger_stuck_adjusted_argmax_count = 0
        self.action_weight_last_update: dict[tuple[str, str], int] = {}
        self.pending_three_factor: list[dict] = []
        self.dopamine_history: list[dict] = []
        self._three_factor_measured_ticks: set[int] = set()
        self.latest_visual_surprise: float | None = None
        for x in range(10):
            for y in range(10):
                self.l0_handle.learn([f"v:V_EDGE_{x}_{y}"], t=0)

    def handle_event(self, event: Event) -> None:
        if event.topic == "world.hunger_request":
            self._handle_hunger_request(event)
            return
        if event.topic == "glia.modulation":
            self._glia_auto_parameters = dict(
                event.payload.get("auto_parameters", self._glia_auto_parameters)
            )
            self._glia_bias = dict(
                event.payload.get("workspace_bias", self._glia_bias)
            )
            self._glia_bias_expires_at = event.payload.get("bias_expires_at")
            self._glia_decay_tau = float(
                event.payload.get("decay_tau", self._glia_decay_tau)
            )
            self._advance_chemical_state(event.timestamp)
            return
        if event.topic == "world.action_done":
            if self.hebbian_learning and self.three_factor_learning:
                if self.pain_valence_learning:
                    self._learn_from_pain_action(event)
                else:
                    self._queue_three_factor(event)
            elif self.hebbian_learning:
                self._learn_from_action(event)
            return
        if event.topic == "hippocampus.surprise":
            self.latest_visual_surprise = float(
                event.payload.get("visual_distance", 0.0)
            )
            if self.three_factor_learning:
                self._resolve_pending_three_factor(event)
            return
        if event.topic == "spine.action_dispatch":
            tick = int(event.payload["tick"])
            self._scheduled_action_dispatch.discard(tick)
            danger_event = self._danger_by_tick.pop(tick, None)
            if danger_event is None:
                return
            coordinate = danger_event.payload.get("coordinate")
            suggested_action = None
            direction_scores = None
            if self.learned_action_selection:
                suggested_action, direction_scores = self._select_action(
                    event.timestamp,
                    tick=tick,
                    trigger_source="VISUAL_DIFFERENCE",
                )
            if self.shadow_observer:
                self.emit(
                    "spine.shadow_decision",
                    {
                        "tick": tick,
                        "timestamp": event.timestamp,
                        "visual_activations": self._recent_visuals(
                            event.timestamp
                        ),
                        "surprise_value": danger_event.payload.get(
                            "visual_distance"
                        ),
                        "learning_suggested_action": suggested_action,
                    },
                    delay=0.0,
                    caused_by=danger_event,
                )
            command = self.emit(
                "spine.action_command",
                {
                    "tick": tick,
                    "trigger_kind": "DANGER_RETREAT",
                    "trigger_source": "VISUAL_DIFFERENCE",
                    "coordinate": coordinate,
                    "coordinate_source": "ContextRecord.position",
                    "suggested_action": suggested_action,
                    "direction_scores": direction_scores,
                    "source_event_seq": danger_event.event_seq,
                    "trigger_reason": danger_event.payload.get(
                        "trigger_reason"
                    ),
                    "best_similarity": danger_event.payload.get(
                        "best_similarity"
                    ),
                    "visual_distance": danger_event.payload.get(
                        "visual_distance"
                    ),
                    "retrieval_threshold": danger_event.payload.get(
                        "retrieval_threshold"
                    ),
                    "retinal_edges": danger_event.payload.get(
                        "retinal_edges"
                    ),
                    "danger_signal_timestamp": danger_event.timestamp,
                    "danger_signal_tick": tick,
                    "merged_signal_count": (
                        self.danger_signal_counts_by_tick.get(tick, 1)
                    ),
                },
                target_module="World",
                caused_by=danger_event,
            )
            self.action_command_history.append({
                "tick": tick,
                "timestamp": command.timestamp,
                "trigger_source": "VISUAL_DIFFERENCE",
                "danger_signal_timestamp": danger_event.timestamp,
                "coordinate": coordinate,
                "suggested_action": suggested_action,
                "direction_scores": direction_scores,
                "trigger_reason": danger_event.payload.get("trigger_reason"),
                "best_similarity": danger_event.payload.get(
                    "best_similarity"
                ),
                "visual_distance": danger_event.payload.get(
                    "visual_distance"
                ),
                "retrieval_threshold": danger_event.payload.get(
                    "retrieval_threshold"
                ),
                "retinal_edges": danger_event.payload.get("retinal_edges"),
                "source_event_seq": danger_event.event_seq,
                "merged_signal_count": self.danger_signal_counts_by_tick.get(
                    tick, 1
                ),
            })
            return
        if event.topic == "retina.flash_signal":
            self.emit(
                "spine.activation",
                {
                    "tick": event.payload.get("tick"),
                    "nodes": [event.payload["flash_node"]]
                    if event.payload.get("flash_node") else [],
                    "reason": "FLASH",
                },
                priority=0,
                caused_by=event,
            )
            return
        if event.topic == "hippocampus.danger_signal":
            if self.reflex_action_to_world:
                tick = int(event.payload.get("tick", 0))
                self.danger_signal_count += 1
                self.danger_signal_counts_by_tick[tick] = (
                    self.danger_signal_counts_by_tick.get(tick, 0) + 1
                )
                previous = self._danger_by_tick.get(tick)
                if previous is None or event.event_seq > previous.event_seq:
                    self._danger_by_tick[tick] = event
                if tick not in self._scheduled_action_dispatch:
                    self._scheduled_action_dispatch.add(tick)
                    self.emit(
                        "spine.action_dispatch",
                        {"tick": tick},
                        delay=0.01,
                        caused_by=event,
                    )
                return
            self.emit(
                "spine.activation",
                {
                    "tick": event.payload.get("tick"),
                    "nodes": [event.payload["danger_node"]]
                    if event.payload.get("danger_node") else [],
                    "reason": "DANGER",
                },
                priority=0,
                caused_by=event,
            )
            return

        self._advance_chemical_state(event.timestamp)
        edges = list(event.payload.get("edges", ()))
        proprio = dict(event.payload.get("proprio", {}))
        tick = int(event.payload.get("tick", 0))
        activated_edges = []
        activation_values = {}
        base_activation_values = {}
        candidate_activation_count = 0
        pre_gate_count = 0
        post_gate_count = 0
        filtered_by_rate_count = 0
        weak_survivor_count = 0
        if not event.payload.get("sparse") and edges:
            self.l0_handle.learn(edges, t=tick)
            activated = self.l0_handle.activate(edges)
            visual = {
                node: float(value)
                for node, value in activated.items()
                if node.startswith("v:")
            }
            candidate_activation_count = len(visual)
            scaled = {
                node: value * self.glia_weight_scale
                for node, value in visual.items()
            }
            pre_gate_count = len(scaled)
            eligible = {
                node: value
                for node, value in scaled.items()
                if not self.output_gating or value >= self.glia_rate_t
            }
            post_gate_count = len(eligible)
            filtered_by_rate_count = pre_gate_count - post_gate_count
            weak_survivor_count = sum(
                value < 0.5 for value in eligible.values()
            )
            ordered_nodes = sorted(
                eligible,
                key=lambda node: (-eligible[node], node),
            )[:5]
            activated_edges = ordered_nodes
            activation_values = {
                node: eligible[node]
                for node in ordered_nodes
            }
            base_activation_values = {
                node: visual[node]
                for node in ordered_nodes
            }
            self._remember_visuals(
                activation_values,
                event.timestamp,
            )
        top_values = list(activation_values.values())
        self.activation_history.append({
            "tick": tick,
            "timestamp": event.timestamp,
            "weight_scale": self.glia_weight_scale,
            "rate_t": self.glia_rate_t,
            "candidate_activation_count": candidate_activation_count,
            "pre_gate_count": pre_gate_count,
            "post_gate_count": post_gate_count,
            "filtered_by_rate_count": filtered_by_rate_count,
            "weak_survivor_count": weak_survivor_count,
            "top_k_count": len(activated_edges),
            "top_k_values": top_values,
            "top_k_nodes": list(activated_edges),
            "unique_top_k_values": len({round(value, 12) for value in top_values}),
            "max_activation": max(top_values) if top_values else 0.0,
            "mean_activation": (
                sum(top_values) / len(top_values) if top_values else 0.0
            ),
        })
        self.emit(
            "spine.activation",
            {
                "tick": tick,
                "edges": activated_edges,
                "modulated_edges": activated_edges,
                "activation_values": activation_values,
                "base_activation_values": base_activation_values,
                "top_k_count": len(activated_edges),
                "pre_gate_count": pre_gate_count,
                "post_gate_count": post_gate_count,
                "filtered_by_rate_count": filtered_by_rate_count,
                "weak_survivor_count": weak_survivor_count,
                "actual_edges": edges,
                "position": event.payload.get("position"),
                "action": event.payload.get("action"),
                "collision": event.payload.get("collision", False),
                "glia_rate_t": self.glia_rate_t,
                "glia_weight_scale": self.glia_weight_scale,
                "timestamp": event.timestamp,
                "observation_time": event.payload.get("observation_time"),
            },
            caused_by=event,
        )
        self.emit(
            "proprio.output",
            {
                "tick": event.payload.get("tick"),
                "top2_nodes": sorted(proprio.get("nodes", ()))[:2],
                "summary": proprio.get("summary", {}),
                "timestamp": event.timestamp,
            },
            caused_by=event,
        )
        if len(edges) > 5:
            self.emit(
                "spine.overload_signal",
                {
                    "tick": event.payload.get("tick"),
                    "overload_duration": 1,
                    "affected_nodes": edges,
                },
                priority=0,
                target_module="Glia",
                caused_by=event,
            )

    def _handle_hunger_request(self, event: Event) -> None:
        tick = int(event.payload["tick"])
        stuck_counts = dict(event.payload.get("stuck_counts", {}))
        if (
            self.hunger_selection_mode == "anti_inertia_random"
            and self._hunger_rng.random() < 0.8
        ):
            hunger_selection_mode = "HUNGER_WEIGHTED_RANDOM"
            weights = {
                action: 1.0 / (1.0 + int(stuck_counts.get(action, 0)))
                for action in self.ACTIONS
            }
            suggested_action = self._hunger_rng.choices(
                self.ACTIONS,
                weights=[weights[action] for action in self.ACTIONS],
                k=1,
            )[0]
            visuals = self._recent_visuals(event.timestamp)
            direction_scores = {
                action: sum(
                    activation
                    * self.action_weights.get((node, action), 0.0)
                    for node, activation in visuals.items()
                )
                for action in self.ACTIONS
            }
            self.direction_choice_history.append({
                "tick": tick,
                "timestamp": event.timestamp,
                "trigger_source": "HUNGER",
                "chosen_action": suggested_action,
                "mode": "HUNGER_WEIGHTED_RANDOM",
                "scores": direction_scores,
                "tie_actions": [],
                "tie_last_updated_tick": {},
                "stuck_counts": stuck_counts,
                "visual_node_count": len(visuals),
            })
            self.hunger_random_branch_count += 1
        elif self.hunger_selection_mode == "stuck_adjusted_argmax":
            hunger_selection_mode = "HUNGER_STUCK_ADJUSTED_ARGMAX"
            suggested_action, direction_scores = (
                self._select_stuck_adjusted_action(
                    event.timestamp,
                    tick=tick,
                    stuck_counts=stuck_counts,
                )
            )
            self.hunger_stuck_adjusted_argmax_count += 1
        else:
            hunger_selection_mode = "HUNGER_ARGMAX"
            suggested_action, direction_scores = self._select_action(
                event.timestamp,
                tick=tick,
                trigger_source="HUNGER",
                apply_exploration=False,
            )
            self.hunger_argmax_branch_count += 1
        if self.shadow_observer:
            self.emit(
                "spine.shadow_decision",
                {
                    "tick": tick,
                    "timestamp": event.timestamp,
                    "visual_activations": self._recent_visuals(
                        event.timestamp
                    ),
                    "surprise_value": self.latest_visual_surprise,
                    "learning_suggested_action": suggested_action,
                    "trigger_source": "HUNGER",
                },
                delay=0.0,
                caused_by=event,
            )
        command = self.emit(
            "spine.action_command",
            {
                "tick": tick,
                "trigger_kind": "HUNGER_EXPLORATION",
                "trigger_source": "HUNGER",
                "coordinate": event.payload.get("coordinate"),
                "coordinate_source": "World.current_position",
                "suggested_action": suggested_action,
                "direction_scores": direction_scores,
                "source_event_seq": event.event_seq,
                "trigger_reason": "HUNGER",
                "best_similarity": None,
                "visual_distance": self.latest_visual_surprise,
                "retrieval_threshold": None,
                "retinal_edges": [],
                "danger_signal_timestamp": None,
                "danger_signal_tick": None,
                "trigger_timestamp": event.timestamp,
                "hunger": event.payload.get("hunger"),
                "hunger_selection_mode": hunger_selection_mode,
                "stuck_counts": stuck_counts,
                "pain": event.payload.get("pain"),
                "pain_effective": event.payload.get("pain_effective"),
                "merged_signal_count": 1,
            },
            target_module="World",
            caused_by=event,
        )
        self.action_command_history.append({
            "tick": tick,
            "timestamp": command.timestamp,
            "trigger_source": "HUNGER",
            "coordinate": event.payload.get("coordinate"),
            "suggested_action": suggested_action,
            "direction_scores": direction_scores,
            "trigger_reason": "HUNGER",
            "visual_distance": self.latest_visual_surprise,
            "hunger": event.payload.get("hunger"),
            "hunger_selection_mode": hunger_selection_mode,
            "stuck_counts": stuck_counts,
            "pain": event.payload.get("pain"),
            "source_event_seq": event.event_seq,
            "merged_signal_count": 1,
        })

    def _select_stuck_adjusted_action(
        self,
        timestamp: float,
        *,
        tick: int,
        stuck_counts: dict,
    ) -> tuple[str, dict[str, float]]:
        visuals = self._recent_visuals(timestamp)
        adjusted_scores = {
            action: sum(
                activation
                * self.action_weights.get((node, action), 0.0)
                for node, activation in visuals.items()
            )
            / (1.0 + int(stuck_counts.get(action, 0)))
            for action in self.ACTIONS
        }
        maximum = max(adjusted_scores.values(), default=0.0)
        tie_actions = []
        tie_last_updated = {}
        if maximum <= 0.0:
            chosen = self._hunger_rng.choice(self.ACTIONS)
            mode = "HUNGER_STUCK_ADJUSTED_ZERO_RANDOM"
        else:
            tie_actions = [
                action for action in self.ACTIONS
                if adjusted_scores[action] == maximum
            ]
            tie_last_updated = {
                action: max(
                    (
                        self.action_weight_last_update.get(
                            (node, action),
                            -10**9,
                        )
                        for node in visuals
                    ),
                    default=-10**9,
                )
                for action in tie_actions
            }
            newest = max(tie_last_updated.values())
            candidates = [
                action for action in tie_actions
                if tie_last_updated[action] == newest
            ]
            chosen = self._hunger_rng.choice(candidates)
            mode = "HUNGER_STUCK_ADJUSTED_ARGMAX"
        self.direction_choice_history.append({
            "tick": tick,
            "timestamp": timestamp,
            "trigger_source": "HUNGER",
            "chosen_action": chosen,
            "mode": mode,
            "scores": adjusted_scores,
            "tie_actions": tie_actions,
            "tie_last_updated_tick": tie_last_updated,
            "stuck_counts": dict(stuck_counts),
            "visual_node_count": len(visuals),
        })
        return chosen, adjusted_scores

    def _recent_visuals(self, timestamp: float) -> dict[str, float]:
        cutoff = timestamp - self.VISUAL_CACHE_SECONDS
        self.recent_active_visuals = {
            node: entry
            for node, entry in self.recent_active_visuals.items()
            if entry[0] >= cutoff
        }
        return {
            node: activation
            for node, (_, activation) in self.recent_active_visuals.items()
        }

    def _remember_visuals(
        self,
        activations: dict[str, float],
        timestamp: float,
    ) -> None:
        self._recent_visuals(timestamp)
        for node, activation in activations.items():
            self.recent_active_visuals[node] = (
                timestamp,
                float(activation),
            )

    def _select_action(
        self,
        timestamp: float,
        tick: int | None = None,
        trigger_source: str = "VISUAL_DIFFERENCE",
        apply_exploration: bool = True,
    ) -> tuple[str, dict[str, float]]:
        visuals = self._recent_visuals(timestamp)
        scores = {
            action: sum(
                activation
                * self.action_weights.get((node, action), 0.0)
                for node, activation in visuals.items()
            )
            for action in self.ACTIONS
        }
        tracked_scores = {}
        tracked_last_updated = {}
        tracked_weights = {}
        if self.tracked_visual_node is not None:
            for action in self.ACTIONS:
                key = (self.tracked_visual_node, action)
                tracked_weights[action] = self.action_weights.get(key, 0.0)
                tracked_scores[action] = (
                    visuals.get(self.tracked_visual_node, 0.0)
                    * self.action_weights.get(key, 0.0)
                )
                tracked_last_updated[action] = (
                    self.action_weight_last_update.get(key, -10**9)
                )
        maximum = max(scores.values(), default=0.0)
        explore = (
            apply_exploration
            and
            self.exploration_rate > 0.0
            and self._explore_rng.random() < self.exploration_rate
        )
        tie_timestamp = {}
        tie_actions = []
        if explore:
            chosen = self._explore_rng.choice(self.ACTIONS)
            mode = "EXPLORE_RANDOM"
        elif maximum <= 0.0:
            chosen = self._stdp_rng.choice(self.ACTIONS)
            mode = "ZERO_WEIGHT_RANDOM"
        else:
            tie_actions = [
                action for action in self.ACTIONS
                if scores[action] == maximum
            ]
            tie_timestamp = {
                action: max(
                    (
                        self.action_weight_last_update.get(
                            (node, action),
                            -10**9,
                        )
                        for node in visuals
                    ),
                    default=-10**9,
                )
                for action in tie_actions
            }
            newest = max(tie_timestamp.values())
            tied_at_max = [
                action for action in tie_actions
                if tie_timestamp[action] == newest
            ]
            chosen = self._stdp_rng.choice(tied_at_max)
            mode = (
                "WEIGHT_TIE_RECENT"
                if len(tie_actions) > 1
                else "WEIGHTED_ARGMAX"
            )
        self.direction_choice_history.append({
            "tick": tick,
            "timestamp": timestamp,
            "trigger_source": trigger_source,
            "chosen_action": chosen,
            "mode": mode,
            "scores": scores,
            "tie_actions": tie_actions,
            "tie_last_updated_tick": tie_timestamp,
            "tracked_visual_node": self.tracked_visual_node,
            "tracked_scores": tracked_scores,
            "tracked_weights": tracked_weights,
            "tracked_last_updated_tick": tracked_last_updated,
            "visual_node_count": len(visuals),
        })
        return chosen, scores

    def _learn_from_action(self, event: Event) -> None:
        if event.payload.get("action_source") != "DANGER_RETREAT":
            return
        raw_surprise = event.payload.get("surprise_value")
        if raw_surprise is None:
            return
        surprise = min(1.0, max(0.0, float(raw_surprise)))
        if not math.isfinite(surprise):
            return
        learning_rate = self.learning_rate_for_surprise(surprise)
        visuals = self._recent_visuals(event.timestamp)
        dopamine = None
        self._apply_wta_update(
            action=str(event.payload["action"]),
            surprise=surprise,
            visuals=visuals,
            learning_tick=int(event.payload.get("tick", 0)),
            dopamine=dopamine,
            event=event,
        )

    def _apply_wta_update(
        self,
        *,
        action: str,
        surprise: float,
        visuals: dict[str, float],
        learning_tick: int,
        dopamine: float | None,
        event: Event,
    ) -> None:
        learning_rate = self.learning_rate_for_surprise(surprise)
        if dopamine is not None:
            learning_rate *= dopamine
        denominator = sum(visuals.values()) + 1e-6
        changed = []
        if learning_rate > 0.0 and visuals:
            for node, activation in sorted(visuals.items()):
                key = (node, action)
                previous = self.action_weights.get(key, 0.0)
                delta = (
                    learning_rate
                    * self.DELTA_POOL
                    * activation
                    / denominator
                )
                updated = min(self.W_MAX, previous + delta)
                self.action_weights[key] = updated
                if updated != previous:
                    update = {
                        "tick": event.payload.get("tick"),
                        "timestamp": event.timestamp,
                        "visual_node": node,
                        "action": action,
                        "previous_weight": previous,
                        "delta": updated - previous,
                        "new_weight": updated,
                    }
                    self.action_weight_updates.append(update)
                    self.action_weight_last_update[key] = learning_tick
                    changed.append(update)
        self.learning_rate_history.append({
            "tick": event.payload.get("tick"),
            "timestamp": event.timestamp,
            "surprise_value": surprise,
            "learning_rate": learning_rate,
            "visual_node_count": len(visuals),
            "changed_weight_count": len(changed),
            "dopamine": dopamine,
        })

    def _queue_three_factor(self, event: Event) -> None:
        if event.payload.get("action_source") != "DANGER_RETREAT":
            return
        surprise_before = event.payload.get("surprise_value")
        if surprise_before is None:
            return
        self.pending_three_factor.append({
            "action": str(event.payload["action"]),
            "tick": int(event.payload.get("tick", 0)),
            "action_done_timestamp": event.timestamp,
            "surprise_before": float(surprise_before),
            "visuals": self._recent_visuals(event.timestamp),
        })

    def _learn_from_pain_action(self, event: Event) -> None:
        action_source = event.payload.get("action_source")
        if action_source == "HUNGER_EXPLORATION":
            if not event.payload.get("counts_as_danger"):
                return
        elif action_source != "DANGER_RETREAT":
            return
        raw_surprise = event.payload.get("surprise_value")
        pain_before = event.payload.get("pain_before")
        pain_after = event.payload.get("pain_after")
        if (
            raw_surprise is None
            or pain_before is None
            or pain_after is None
        ):
            return
        pain_before = float(pain_before)
        pain_after = float(pain_after)
        if not math.isfinite(pain_before) or not math.isfinite(pain_after):
            return
        surprise = min(1.0, max(0.0, float(raw_surprise)))
        if not math.isfinite(surprise):
            return
        delta_pain = pain_before - pain_after
        dopamine = (
            1.0
            if delta_pain > self.pain_threshold
            else 0.0
        )
        action = str(event.payload["action"])
        visuals = self._recent_visuals(event.timestamp)
        self.dopamine_history.append({
            "signal_type": "PAIN",
            "trigger_source": event.payload.get(
                "trigger_source",
                "VISUAL_DIFFERENCE",
            ),
            "action_tick": int(event.payload.get("tick", 0)),
            "surprise_tick": None,
            "surprise_before": surprise,
            "surprise_after": None,
            "delta_s": None,
            "pain_before": pain_before,
            "pain_after": pain_after,
            "delta_pain": delta_pain,
            "dopamine": dopamine,
            "action": action,
            "visual_nodes": sorted(visuals),
            "action_done_timestamp": event.timestamp,
            "surprise_timestamp": None,
            "pain_threshold": self.pain_threshold,
        })
        self._apply_wta_update(
            action=action,
            surprise=surprise,
            visuals=visuals,
            learning_tick=int(event.payload.get("tick", 0)),
            dopamine=dopamine,
            event=event,
        )

    def _resolve_pending_three_factor(self, event: Event) -> None:
        surprise = float(event.payload.get("visual_distance", 0.0))
        current_timestamp = float(event.timestamp)
        unresolved = []
        for pending in self.pending_three_factor:
            if (
                current_timestamp <= pending["action_done_timestamp"]
                or int(event.payload.get("tick", 0)) <= pending["tick"]
            ):
                unresolved.append(pending)
                continue
            delta_s = pending["surprise_before"] - surprise
            dopamine = (
                1.0
                if delta_s > self.dopamine_threshold
                else 0.0
            )
            self.dopamine_history.append({
                "action_tick": pending["tick"],
                "surprise_tick": event.payload.get("tick"),
                "surprise_before": pending["surprise_before"],
                "surprise_after": surprise,
                "delta_s": delta_s,
                "dopamine": dopamine,
                "action": pending["action"],
                "visual_nodes": sorted(pending["visuals"]),
                "action_done_timestamp": pending["action_done_timestamp"],
                "surprise_timestamp": current_timestamp,
                "dopamine_threshold": self.dopamine_threshold,
            })
            self._apply_wta_update(
                action=pending["action"],
                surprise=pending["surprise_before"],
                visuals=pending["visuals"],
                learning_tick=int(event.payload.get("tick", 0)),
                dopamine=dopamine,
                event=event,
            )
        self.pending_three_factor = unresolved

    @staticmethod
    def learning_rate_for_surprise(surprise: float) -> float:
        if surprise < 0.2:
            return 0.0
        return min((surprise - 0.2) * 5.0, 3.0)

    def flush_action_command(self, tick: int) -> Event | None:
        danger_event = self._danger_by_tick.pop(tick, None)
        if danger_event is None:
            return None
        coordinate = danger_event.payload.get("coordinate")
        command = self.emit(
            "spine.action_command",
            {
                "tick": tick,
                "trigger_kind": "DANGER_RETREAT",
                "coordinate": coordinate,
                "coordinate_source": "ContextRecord.position",
                "source_event_seq": danger_event.event_seq,
                "danger_signal_timestamp": danger_event.timestamp,
                "danger_signal_tick": tick,
                "merged_signal_count": self.danger_signal_counts_by_tick.get(
                    tick, 1
                ),
            },
            target_module="World",
            caused_by=danger_event,
        )
        self.action_command_history.append({
            "tick": tick,
            "timestamp": command.timestamp,
            "coordinate": coordinate,
            "source_event_seq": danger_event.event_seq,
            "merged_signal_count": self.danger_signal_counts_by_tick.get(
                tick, 1
            ),
        })
        return command

    def emit_overload(self, tick: int, affected_nodes: list[str],
                      caused_by: Event) -> Event:
        return self.emit(
            "spine.overload_signal",
            {
                "tick": tick,
                "overload_duration": 1,
                "affected_nodes": affected_nodes,
            },
            priority=0,
            target_module="Glia",
            caused_by=caused_by,
        )

    def _advance_chemical_state(self, timestamp: float) -> None:
        factor = 1.0
        if (
            self._glia_bias_expires_at is not None
            and timestamp > self._glia_bias_expires_at
        ):
            factor = math.exp(
                -(timestamp - self._glia_bias_expires_at)
                / self._glia_decay_tau
            )
        self.glia_rate_t = min(
            0.8,
            max(
                0.1,
                self._glia_auto_parameters["rate_t"]
                + self._glia_bias["rate_t"] * factor,
            ),
        )
        self.glia_weight_scale = min(
            2.0,
            max(
                0.5,
                self._glia_auto_parameters["weight_scale"]
                + self._glia_bias["weight_scale"] * factor,
            ),
        )

