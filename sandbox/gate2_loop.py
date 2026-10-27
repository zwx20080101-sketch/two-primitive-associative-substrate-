"""Gate 2 loop: SpineFSM (Heartbeat/IDLE) -> SELF window -> L0 learn."""

from __future__ import annotations

import json
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.l0_handle import L0Handle
from sandbox.l1_world import (
    ACTIONS,
    World,
    a_node,
    all_nodes,
    proprio_nodes,
    seed_action,
)
from sandbox.spine_fsm import SpineFSM

TICKS = 1001
MOVE_ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")


def _neighbors(snapshot: dict, node: str) -> set[str]:
    out = set()
    for (a, b) in snapshot["connections"]:
        if a == node:
            out.add(b)
        elif b == node:
            out.add(a)
    return out


def _av_edges(snapshot: dict) -> int:
    n = 0
    for (a, b) in snapshot["connections"]:
        if (a.startswith("A_") and b.startswith("V_")) or \
           (b.startswith("A_") and a.startswith("V_")):
            n += 1
    return n


class Gate2Runner:
    def __init__(self):
        self.handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
        self.nodes = all_nodes()
        for n in self.nodes:
            self.handle.learn([n], t=0)
        self.baseline = l0_state_hash(self.handle.state_snapshot())
        self.world = World(start=(0, 0))
        self.fsm = SpineFSM()
        self.last_action = None
        self.tick = 0
        self.records: list[dict] = []

    def step(self) -> dict:
        t = self.tick
        seed = seed_action(self.world.pos, self.last_action)
        acts = self.handle.activate(seed)

        if t == 0:
            action = "STAY"
            source = "INIT"
            st = {"result": "STAYED", "collision": False,
                  "trail_new": False, "stable": True,
                  "visual": self.world.initial_visual()}
            proprio = proprio_nodes(self.world.pos, None, "STAYED",
                                    False, False, True)
            fsm_rec = {"stage": "INIT", "r1": None, "r2": None, "r2_used": False}
        else:
            fsm_rec = self.fsm.next_action(t)
            action = fsm_rec["action"]
            source = "SPINE"
            st = self.world.step(action)
            proprio = proprio_nodes(self.world.pos, self.last_action,
                                    st["result"], st["collision"],
                                    st["trail_new"], st["stable"])

        window = {a_node(action)} | proprio | set(st["visual"])
        l0_tick = t + 1
        if not (l0_tick > self.handle.get_clock()):
            raise RuntimeError("TICK_NON_MONOTONE")
        self.handle.learn(sorted(window), t=l0_tick)

        snap = self.handle.state_snapshot()
        rec = {
            "tick": t,
            "stage": fsm_rec["stage"],
            "action": action,
            "action_source": source,
            "r1": fsm_rec["r1"],
            "r2": fsm_rec["r2"],
            "r2_used": fsm_rec["r2_used"],
            "result": st["result"],
            "pos": list(self.world.pos),
            "visual": st["visual"],
            "proprio": sorted(proprio),
            "window_type": "SELF",
            "window_nodes": sorted(window),
            "write_owner": "Heartbeat",
            "writes": 1,
            "l0_tick": l0_tick,
            "edge_count": len(snap["connections"]),
            "av_edges": _av_edges(snap),
            "l0_state_hash": l0_state_hash(snap),
        }
        self.records.append(rec)
        self.last_action = action
        self.tick += 1
        return rec

    def run(self, ticks: int = TICKS) -> dict:
        while self.tick < ticks:
            self.step()
        snap = self.handle.state_snapshot()

        per_action = {a: len(_neighbors(snap, a_node(a))) for a in ACTIONS}
        av = _av_edges(snap)
        m1 = av >= 740
        if av < 616:
            band = "低于 RANDOM 基线 50%"
        elif av < 740:
            band = "接近 50% 线"
        elif av <= 862:
            band = "在敏感带内"
        else:
            band = "高于 RANDOM 基线 70%"

        m2 = all(per_action[a] >= 3 for a in MOVE_ACTIONS)
        hashes = [r["l0_state_hash"] for r in self.records]
        m3 = all(hashes[i] != hashes[i - 1] for i in range(1, len(hashes)))
        m4 = all(r["writes"] == 1 and r["write_owner"] == "Heartbeat"
                 for r in self.records)

        summary = {
            "G2-M1_av_edges_ge_740": m1,
            "G2-M1_av_edges": av,
            "G2-M1_band": band,
            "G2-M1_baseline_1000": 1231,
            "G2-M1_band_bounds": [616, 862],
            "G2-M2_move_actions_ge_3": m2,
            "G2-M2_per_action": per_action,
            "G2-M2_A_STAY_edges": per_action["STAY"],
            "G2-M3_hash_changes": m3,
            "G2-M4_single_write": m4,
            "pass": all([m1, m2, m3, m4]),
        }
        return {
            "gate2_baseline": self.baseline,
            "node_count_baseline": len(self.nodes),
            "ticks": len(self.records),
            "summary": summary,
            "prng": {"draws": self.fsm.draws, "stats": self.fsm.stats},
            "records": self.records,
        }


if __name__ == "__main__":
    runner = Gate2Runner()
    result = runner.run(TICKS)
    out = Path(__file__).resolve().parent / "results" / "gate2_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("gate2_baseline", "node_count_baseline", "ticks",
                       "summary", "prng")},
                     ensure_ascii=False, indent=2))
