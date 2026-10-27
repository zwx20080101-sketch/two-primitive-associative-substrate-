"""L1 Gate 1 loop: RANDOM action -> world -> events -> L0 learn -> next seed."""

from __future__ import annotations

import json
import random
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.gate0_run import topk
from sandbox.l0_handle import L0Handle
from sandbox.l1_world import (
    ACTIONS,
    P_EXT_1,
    World,
    a_node,
    all_nodes,
    proprio_nodes,
    seed_action,
)

TICKS = 500
PRNG_SEED = 20261026
K = 16


def _neighbors(snapshot: dict, node: str) -> set[str]:
    out = set()
    for (a, b) in snapshot["connections"]:
        if a == node:
            out.add(b)
        elif b == node:
            out.add(a)
    return out


def _count(snapshot: dict, a: str, b: str) -> int:
    key = (a, b) if a < b else (b, a)
    rec = snapshot["connections"].get(key)
    return 0 if rec is None else rec["count"]


class L1Runner:
    def __init__(self, start=(0, 0), prng_seed: int = PRNG_SEED):
        self.handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
        self.nodes = all_nodes()
        # Fixed dictionary: initialization-time learn of every node (no edges).
        for n in self.nodes:
            self.handle.learn([n], t=0)
        self.baseline = l0_state_hash(self.handle.state_snapshot())

        self.world = World(start=start)
        self.rng = random.Random(prng_seed)
        self.last_action = None
        self.tick = 0
        self.prev_top = None
        self.records: list[dict] = []
        self.m6: list[dict] = []

    def step(self) -> dict:
        t = self.tick
        seed = seed_action(self.world.pos, self.last_action)
        acts = self.handle.activate(seed)
        top = topk(acts, self.nodes, K)
        prev_names = {n for n, _ in self.prev_top} if self.prev_top else None
        cur_names = {n for n, _ in top}
        overlap = None if prev_names is None else len(prev_names & cur_names) / K

        if t == 0:
            # Deterministic initialization: STAY, no PRNG consumption, no P_LAST_A.
            action = "STAY"
            action_source = "INIT"
            st = {
                "result": "STAYED",
                "collision": False,
                "trail_new": False,
                "stable": True,
                "visual": self.world.initial_visual(),
            }
            proprio = proprio_nodes(
                self.world.pos, None, "STAYED", False, False, True,
            )
        else:
            action = self.rng.choice(ACTIONS)
            action_source = "RANDOM"
            st = self.world.step(action)
            proprio = proprio_nodes(
                self.world.pos, self.last_action, st["result"], st["collision"],
                st["trail_new"], st["stable"],
            )

        external = t > 0 and t % 50 == 0
        write_owner = "EXTERNAL" if external else "SELF"
        hub = P_EXT_1 if external else a_node(action)
        window = {hub} | proprio | set(st["visual"])

        l0_tick = t + 1
        if not (l0_tick > self.handle.get_clock()):
            raise RuntimeError("TICK_NON_MONOTONE")
        self.handle.learn(sorted(window), t=l0_tick)

        snap = self.handle.state_snapshot()
        state_hash = l0_state_hash(snap)
        rec = {
            "tick": t,
            "action": action,
            "action_source": action_source,
            "result": st["result"],
            "pos": list(self.world.pos),
            "collision": st["collision"],
            "trail_new": st["trail_new"],
            "stable": st["stable"],
            "visual": st["visual"],
            "proprio": sorted(proprio),
            "window_type": write_owner,
            "window_nodes": sorted(window),
            "write_owner": write_owner,
            "writes": 1,
            "l0_tick": l0_tick,
            "support_size": sum(1 for v in acts.values() if v > 0.5),
            "max_act": max(acts.values()) if acts else 0.0,
            "overlap": overlap,
            "topk": [n for n, _ in top],
            "edge_count": len(snap["connections"]),
            "l0_state_hash": state_hash,
        }
        self.records.append(rec)

        if external:
            n_ext = _neighbors(snap, P_EXT_1)
            a_ok = len(n_ext) > 0
            b_ok = all(_count(snap, P_EXT_1, a_node(a)) == 0 for a in ACTIONS)
            sym = {}
            c_ok = True
            for a in ACTIONS:
                n_a = _neighbors(snap, a_node(a))
                d = len(n_ext ^ n_a)
                sym[a_node(a)] = d
                if d == 0:
                    c_ok = False
            self.m6.append({
                "tick": t,
                "a_deg": a_ok,
                "b_no_mixed_edges": b_ok,
                "c_neighbor_sets_differ": c_ok,
                "symdiff": sym,
            })

        self.prev_top = [(n, acts.get(n, 0.0)) for n in cur_names]
        self.last_action = action
        self.tick += 1
        return rec

    def run(self, ticks: int = TICKS) -> dict:
        while self.tick < ticks:
            self.step()

        edges = [r["edge_count"] for r in self.records]
        m1 = len(self.world.trail) > 1
        m2_failures = []
        for i in range(1, min(10, len(edges))):
            if edges[i] <= edges[i - 1]:
                w = set(self.records[i]["window_nodes"])
                prior = [j for j in range(i)
                         if set(self.records[j]["window_nodes"]) == w]
                m2_failures.append({
                    "tick": i,
                    "edge_count": edges[i],
                    "prev_edge_count": edges[i - 1],
                    "window_nodes": self.records[i]["window_nodes"],
                    "same_window_prior_ticks": prior,
                })
        m2 = not m2_failures
        hashes = [r["l0_state_hash"] for r in self.records]
        m3 = all(hashes[i] != hashes[i - 1] for i in range(1, len(hashes)))

        overlaps = [r["overlap"] for r in self.records if r["overlap"] is not None]
        low = sum(1 for o in overlaps if o < 1.0)
        longest_one = 0
        run_len = 0
        for o in overlaps:
            if o == 1.0:
                run_len += 1
                longest_one = max(longest_one, run_len)
            else:
                run_len = 0
        m4 = low >= 50 and longest_one < 100

        grams = set()
        acts_seq = [r["action"] for r in self.records]
        for i in range(len(acts_seq) - 2):
            grams.add(tuple(acts_seq[i:i + 3]))
        m5 = len(grams) > 1
        m6 = len(self.m6) == 10 and all(
            x["a_deg"] and x["b_no_mixed_edges"] and x["c_neighbor_sets_differ"]
            for x in self.m6
        )
        m7 = all(r["writes"] == 1 and r["write_owner"] in ("SELF", "EXTERNAL")
                 for r in self.records)

        summary = {
            "M1_canvas_coverage": m1,
            "M2_edge_growth_first10": m2,
            "M2_edges_first10": edges[:10],
            "M2_failures": m2_failures,
            "M3_hash_changes": m3,
            "M4_nonfixed": m4,
            "M4_low_overlap_ticks": low,
            "M4_longest_overlap1_run": longest_one,
            "M5_action_3gram_types": len(grams),
            "M6_pass": m6,
            "M7_single_write": m7,
            "pass": all([m1, m2, m3, m4, m5, m6, m7]),
            "pass_except_m2": all([m1, m3, m4, m5, m6, m7]),
        }
        return {
            "gate1_baseline": self.baseline,
            "node_count_baseline": len(self.nodes),
            "ticks": len(self.records),
            "summary": summary,
            "m6": self.m6,
            "records": self.records,
        }


if __name__ == "__main__":
    runner = L1Runner()
    result = runner.run(TICKS)
    out = Path(__file__).resolve().parent / "results" / "gate1_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("gate1_baseline", "node_count_baseline", "ticks", "summary")},
                     ensure_ascii=False, indent=2))
