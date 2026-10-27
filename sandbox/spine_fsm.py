"""L2 SpineFSM: Heartbeat's action policy in TaskState=IDLE."""

from __future__ import annotations

import random

from sandbox.l1_world import ACTIONS

CYCLE = ["UP", "RIGHT", "DOWN", "LEFT"]


def action_from_r2(r2: float) -> str:
    """Pre-registered mapping; no random.choice."""
    return ACTIONS[int(r2 * 5)]


class SpineFSM:
    def __init__(self, seed: int = 20261026):
        self.rng = random.Random(seed)
        self.last_action: str | None = None
        self.draws = 0
        self.stats = {
            "INIT": {"ticks": 0, "waste": 0, "effective": 0},
            "S1": {"ticks": 0, "waste": 0, "effective": 0},
            "S2": {"ticks": 0, "waste": 0, "effective": 0},
            "S3": {"ticks": 0, "waste": 0, "effective": 0},
        }

    def next_action(self, t: int) -> dict:
        if t == 0:
            self.stats["INIT"]["ticks"] += 1
            self.last_action = "STAY"
            return {"tick": t, "stage": "INIT", "action": "STAY",
                    "r1": None, "r2": None, "r2_used": False}

        if 1 <= t <= 200:
            stage = "S1"
        elif 201 <= t <= 600:
            stage = "S2"
        elif 601 <= t <= 1000:
            stage = "S3"
        else:
            raise ValueError(f"tick outside Gate 2 range: {t}")

        r1 = self.rng.random()
        r2 = self.rng.random()
        self.draws += 2

        if stage == "S1":
            action = action_from_r2(r2)
            r2_used = True
        elif stage == "S2":
            if r1 < 0.7:
                action = self.last_action
                r2_used = False
            else:
                action = action_from_r2(r2)
                r2_used = True
        else:  # S3
            if r1 < 0.9:
                action = CYCLE[(t - 601) % 4]
                r2_used = False
            else:
                action = action_from_r2(r2)
                r2_used = True

        st = self.stats[stage]
        st["ticks"] += 1
        if stage == "S1":
            # r1 is the decision draw and is wasted; r2 selects the action.
            st["waste"] += 1
            st["effective"] += 1
        elif r2_used:
            st["effective"] += 1
        else:
            st["waste"] += 1

        self.last_action = action
        return {"tick": t, "stage": stage, "action": action,
                "r1": r1, "r2": r2, "r2_used": r2_used}
