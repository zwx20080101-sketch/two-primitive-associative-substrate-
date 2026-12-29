"""Passive shadow observer with zero physical and action authority."""

from __future__ import annotations

import random

from sandbox.event_bus import Event
from sandbox.modules.base import BrainModule


class ShadowAgent(BrainModule):
    module_id = "ShadowAgent"
    processing_delay = 0.0
    subscriptions = frozenset({
        "retina.output",
        "spine.shadow_decision",
    })
    ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

    def __init__(self, seed: int = 20261103):
        super().__init__()
        self.rng = random.Random(int(seed))
        self.snapshots: dict[int, dict] = {}
        self.decisions: list[dict] = []
        self.action_weights: dict = {}

    def handle_event(self, event: Event) -> None:
        tick = int(event.payload.get("tick", 0))
        if event.topic == "retina.output":
            self.snapshots[tick] = {
                "tick": tick,
                "timestamp": event.timestamp,
                "edges": list(event.payload.get("edges", ())),
                "self_edge_energy_ratio": event.payload.get(
                    "self_edge_energy_ratio"
                ),
            }
            return
        if event.topic != "spine.shadow_decision":
            raise ValueError(event.topic)
        snapshot = self.snapshots.get(tick)
        action = self.rng.choice(self.ACTIONS)
        self.decisions.append({
            "tick": tick,
            "timestamp": event.timestamp,
            "snapshot_timestamp": (
                snapshot["timestamp"] if snapshot else None
            ),
            "edges": snapshot["edges"] if snapshot else None,
            "visual_activations": event.payload.get("visual_activations", {}),
            "surprise_value": event.payload.get("surprise_value"),
            "learning_suggested_action": event.payload.get(
                "learning_suggested_action"
            ),
            "zero_weight_scores": {
                name: 0.0 for name in self.ACTIONS
            },
            "shadow_action": action,
        })

