"""E80-PRE-v2: A1（L0 全对 + 方向位）的 8 格矩阵 + P1a + P4。

严格按 DESIGN-E80-PRE-v2.md。

与 v1 的唯一结构变更：
  Direction 轴的两端都是 L0 存储：
    无向 = SynapseNet（现有 L0，无序对）
    有向 = DirectedL0（本文件内实现：事件内所有 i<j 有序对 + 方向位）
  P1a 的 "有向" 仍指 L1（v1 已放行口径），不切换到 A1。

只读纪律：不改任何已验收文件；`_adj` 仅在 Soft 的无向邻居枚举中【只读】。
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import deque
from pathlib import Path

from context_layer import ContextLayer
from experiments.checker import Checker
from order_layer import OrderLayer
from synapse_net import SynapseNet

REPS = 100
HOP = 0.9
CAP = 1.0
FLOOR = 1.0
TOL = 1e-9
EPS = 1e-12

HASH_FILES = ["synapse_net.py", "synapse_net_v2.py", "synapse_net_v3.py",
              "order_layer.py", "context_layer.py", "chunk_layer.py",
              "compose_layer.py", "experiments/exp34_working_memory.py"]
EXPECTED = {"synapse_net.py": "cf99a07a0e60fd4d",
            "synapse_net_v2.py": "ee6df589eb2f6983",
            "synapse_net_v3.py": "085be73a06f0694c",
            "order_layer.py": "419d54745a9eb795",
            "context_layer.py": "bd029d7bbdc345be",
            "chunk_layer.py": "46f5857be0fc7c7e",
            "compose_layer.py": "81e350497e9e9960",
            "experiments/exp34_working_memory.py": "e821f0df7ca165c3"}

PREDICTED = {
    ("max", "absent", "undirected"): (False, False, False, True),
    ("max", "present", "undirected"): (False, False, False, True),
    ("max", "absent", "directed"): (True, False, False, True),
    ("max", "present", "directed"): (True, False, False, True),
    ("soft", "absent", "undirected"): (False, True, False, True),
    ("soft", "present", "undirected"): (False, True, False, True),
    ("soft", "absent", "directed"): (True, True, False, True),
    ("soft", "present", "directed"): (True, True, False, True),
}

# 9 条"已知性质复现"的 check id（报告与 JSON 都要带这个标签）
KNOWN_REPLICATION = {"C12", "C13", "C14", "C17", "C18", "C19", "C20", "C21", "C22"}


def _sha16(p: str) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def all_hashes() -> dict:
    return {f: _sha16(f) for f in HASH_FILES}


# ---------------------------------------------------------------------------
# A1：L0 的事件内全对 + 方向位（只在实验文件内）
# ---------------------------------------------------------------------------
class DirectedL0:
    """事件内所有 i<j 的有序对计数；节点簿记与 L0 同。"""

    def __init__(self, floor: float = FLOOR):
        self.nodes: dict[str, dict] = {}
        self.ordered_count: dict[tuple[str, str], int] = {}
        self._out: dict[str, set[str]] = {}
        self._in: dict[str, set[str]] = {}
        self._clock = 0.0
        self.floor = float(floor)

    def learn(self, event: list[str], t: float | None = None) -> None:
        if t is None:
            self._clock += 1.0
            t = self._clock
        else:
            t = float(t)
            if t > self._clock:
                self._clock = t

        # 与 L0 完全一致：去重保序
        labels = list(dict.fromkeys(event))
        for label in labels:
            node = self.nodes.get(label)
            if node is None:
                self.nodes[label] = {"first_seen": t, "last_seen": t, "appear_count": 1}
                self._out[label] = set()
                self._in[label] = set()
            else:
                node["last_seen"] = t
                node["appear_count"] += 1

        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                self.ordered_count[(a, b)] = self.ordered_count.get((a, b), 0) + 1
                self._out[a].add(b)
                self._in[b].add(a)

    def neighbors(self, u: str) -> set[str]:
        return self._out.get(u, set()) | self._in.get(u, set())

    def count(self, a: str, b: str) -> int:
        return self.ordered_count.get((a, b), 0)

    def raw(self, u: str, v: str) -> float:
        # 方案 A：所有 raw 都加 floor（含 count > 0）
        return self.ordered_count.get((u, v), 0) + self.floor

    def strength(self, u: str, v: str) -> float:
        best = 0.0
        for w in self.neighbors(u):
            best = max(best, self.raw(u, w))
        if best <= 0.0:
            return 0.0
        if v not in self.neighbors(u):
            return 0.0
        return self.raw(u, v) / best

    def activate(self, start: str | list[str], hop_decay: float = HOP) -> dict:
        seeds = [start] if isinstance(start, str) else list(start)
        if not seeds:
            return {}
        for s in seeds:
            if s not in self.nodes:
                raise KeyError(f"node not in network: {s!r} (learn() it first)")
        acts = {s: 1.0 for s in seeds}
        queue = deque(seeds)
        queued = set(seeds)
        while queue:
            u = queue.popleft()
            queued.discard(u)
            au = acts[u]
            for v in self.neighbors(u):
                arrival = au * self.strength(u, v) * hop_decay
                if arrival > acts.get(v, -math.inf) + EPS:
                    acts[v] = arrival
                    if v not in queued:
                        queued.add(v)
                        queue.append(v)
        return acts

    def node_count(self) -> int:
        return len(self.nodes)

    def edge_count(self) -> int:
        return len(self.ordered_count)


def build(direction: str, events: list[list[str]]):
    if direction == "undirected":
        net = SynapseNet()
        for ev in events:
            for _ in range(REPS):
                net.learn(ev)
        return net
    if direction == "directed":
        net = DirectedL0()
        for ev in events:
            for _ in range(REPS):
                net.learn(ev)
        return net
    raise ValueError(direction)


def state_sig(direction: str, obj) -> tuple:
    if direction == "undirected":
        return tuple(sorted((k, v["count"]) for k, v in obj.connections.items()))
    return tuple(sorted(obj.ordered_count.items()))


def _neighbors(direction: str, obj, u: str):
    if direction == "undirected":
        # 只读：`_adj` 仅用于枚举邻居，不做任何写操作（E28 同源耦合）
        return sorted(obj._adj.get(u, ()))
    return sorted(obj.neighbors(u))


def max_activate(direction: str, obj, seed: str) -> dict:
    return obj.activate(seed)


def soft_activate(direction: str, obj, seed: str, cap: float = CAP) -> dict:
    # 闭包检查（与 L0/L1 的 activate 一致）：未学种子必须硬拒绝，
    # 否则 Role=无 的 B05 阴性对照会静默通过（B21 家族的"不报错"）。
    if seed not in obj.nodes:
        raise KeyError(f"node not in network: {seed!r} (learn() it first)")
    acts = {seed: 1.0}
    fired: set[str] = set()
    queue = deque([seed])
    queued = {seed}
    while queue:
        u = queue.popleft()
        queued.discard(u)
        if u in fired:
            continue
        fired.add(u)
        for v in _neighbors(direction, obj, u):
            if v in fired:
                continue
            arrival = acts[u] * obj.strength(u, v) * HOP
            if arrival > TOL:
                acts[v] = min(cap, acts.get(v, 0.0) + arrival)
                if v not in queued:
                    queued.add(v)
                    queue.append(v)
    return acts


def activate(agg: str, direction: str, obj, seed: str) -> dict:
    return max_activate(direction, obj, seed) if agg == "max" else soft_activate(direction, obj, seed)


# ---------------------------------------------------------------------------
# 8 格矩阵
# ---------------------------------------------------------------------------
def cell_profile(agg: str, role: str, direction: str) -> dict:
    s_ab = build(direction, [["a", "b"]])
    s_ba = build(direction, [["b", "a"]])
    t1 = state_sig(direction, s_ab) != state_sig(direction, s_ba)

    single = build(direction, [["A", "B"], ["A", "C"]])
    dual = build(direction, [["A", "B"], ["B", "C"], ["A", "C"]])
    v_single = activate(agg, direction, single, "A").get("C", 0.0)
    v_dual = activate(agg, direction, dual, "A").get("C", 0.0)
    t2 = abs(v_single - v_dual) > TOL

    if role == "absent":
        role_obj = build(direction, [["dog", "cat"]])
        try:
            activate(agg, direction, role_obj, "M_AGENT")
            t3_reason = "marker unlearned but query did not raise"
        except KeyError:
            t3_reason = "marker not in vocabulary (Role=无) — B05 negative control"
        v_dog = v_cat = float("nan")
        t3 = False
    else:
        role_obj = build(direction, [
            ["dog", "M_AGENT", "cat", "M_PATIENT"],
            ["cat", "M_AGENT", "dog", "M_PATIENT"],
        ])
        acts = activate(agg, direction, role_obj, "M_AGENT")
        v_dog = acts.get("dog", 0.0)
        v_cat = acts.get("cat", 0.0)
        t3 = abs(v_dog - v_cat) > TOL
        t3_reason = "single marker seed"

    far = build(direction, [["a", "f", "b"]])
    if direction == "undirected":
        cnt = far.connection_count("a", "b")
    else:
        cnt = far.count("a", "b")
    t4 = cnt > 0

    return {
        "t1_order": bool(t1),
        "t2_multipath": bool(t2),
        "t3_role_single_marker": bool(t3),
        "t4_direct_bind": bool(t4),
        "detail": {
            "t1_states_equal": not t1,
            "t2_v_single": round(v_single, 9),
            "t2_v_dual": round(v_dual, 9),
            "t3_v_dog": None if math.isnan(v_dog) else round(v_dog, 9),
            "t3_v_cat": None if math.isnan(v_cat) else round(v_cat, 9),
            "t3_reason": t3_reason,
            "t4_direct_count": cnt,
        },
    }


# ---------------------------------------------------------------------------
# P1a（沿用 v1：P1a 的"有向" = L1，不是 A1）
# ---------------------------------------------------------------------------
def instrumented_max(direction: str, obj, seed: str) -> dict:
    acts = {seed: 1.0}
    wave = {seed: 0}
    queue = deque([seed])
    queued = {seed}
    trajectory = []
    while queue:
        u = queue.popleft()
        queued.discard(u)
        for v in _neighbors(direction, obj, u):
            arrival = acts[u] * obj.strength(u, v) * HOP
            if arrival > acts.get(v, -math.inf) + 1e-12:
                acts[v] = arrival
                if v not in wave:
                    wave[v] = wave[u] + 1
                trajectory.append({"wave": wave[v], "from": u, "to": v,
                                   "arrival": round(arrival, 9)})
                if v not in queued:
                    queued.add(v)
                    queue.append(v)
    return {"acts": acts, "wave": wave, "trajectory": trajectory}


def consistent_orders(wave: dict) -> list:
    nodes = sorted(wave)
    out = []
    for perm in itertools.permutations(nodes):
        ws = [wave[n] for n in perm]
        if all(ws[i] <= ws[i + 1] for i in range(len(ws) - 1)):
            out.append(list(perm))
    return out


def run_p1a() -> dict:
    chain = [f"x{i}" for i in range(6)]
    und_events = [[chain[i], chain[i + 1]] for i in range(5)]
    und_fwd = build("undirected", und_events)
    und_rev = build("undirected", [list(reversed(e)) for e in und_events])

    l1_fwd = OrderLayer()
    l1_rev = OrderLayer()
    for _ in range(REPS):
        l1_fwd.learn(chain)
        l1_rev.learn(list(reversed(chain)))

    rf = instrumented_max("directed", l1_fwd, "x0")
    rr = instrumented_max("directed", l1_rev, "x0")
    uf = instrumented_max("undirected", und_fwd, "x0")
    ur = instrumented_max("undirected", und_rev, "x0")

    chain_order_from_wave = sorted(uf["wave"], key=lambda n: (uf["wave"][n], n))
    fork = build("undirected", [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]])
    fk = instrumented_max("undirected", fork, "a")

    rank_fwd = sorted(rf["acts"], key=lambda n: (-rf["acts"][n], n))
    wave_order_fwd = sorted(rf["acts"], key=lambda n: (rf["wave"][n], n))
    mismatches = sum(1 for a, b in zip(rank_fwd, wave_order_fwd) if a != b)

    return {
        "chain": chain,
        "p1a1_order_from_wave": chain_order_from_wave,
        "p1a1_matches_true": chain_order_from_wave == chain,
        "p1a2_fork_wave": fk["wave"],
        "p1a2_consistent_orders": consistent_orders(fk["wave"]),
        "p1a2_consistent_order_count": len(consistent_orders(fk["wave"])),
        "p1a3_wave_vector_forward": rf["wave"],
        "p1a3_wave_vector_reversed": rr["wave"],
        "p1a3_wave_cannot_tell_direction": rf["wave"] == rr["wave"],
        "p1a4_undirected_amplitudes_same": uf["acts"] == ur["acts"],
        "p1a4_directed_amplitudes_same": rf["acts"] == rr["acts"],
        "p1a4_directed_forward_x1_x2": [round(rf["acts"].get("x1", 0.0), 9),
                                       round(rf["acts"].get("x2", 0.0), 9)],
        "p1a4_directed_reversed_x1_x2": [round(rr["acts"].get("x1", 0.0), 9),
                                         round(rr["acts"].get("x2", 0.0), 9)],
        "p1a5_rank_vs_wave_mismatches": mismatches,
        "trajectory_events": len(rf["trajectory"]),
        "storage": "P1a undirected = L0; P1a directed = L1 (not A1)",
    }


# ---------------------------------------------------------------------------
# P4（沿用 v1）
# ---------------------------------------------------------------------------
def run_p4() -> dict:
    e1 = ["a", "R1", "b"]
    e2 = ["a", "R2", "b"]
    e3 = ["b", "R1", "a"]
    e4 = ["a", "x", "R1", "b"]

    l0_e1 = build("undirected", [e1])
    l0_e2 = build("undirected", [e2])
    l0_e3 = build("undirected", [e3])
    l0_e4 = build("undirected", [e4])

    l1_e1 = OrderLayer()
    l1_e3 = OrderLayer()
    for _ in range(REPS):
        l1_e1.learn(e1)
        l1_e3.learn(e3)

    l2 = {}
    for key, ev in (("e1", e1), ("e3", e3), ("e4", e4)):
        layer = ContextLayer()
        for _ in range(REPS):
            layer.learn(ev)
        l2[key] = layer

    return {
        "p4_1_l0_ab_count_e1": l0_e1.connection_count("a", "b"),
        "p4_1_l0_ab_count_e2": l0_e2.connection_count("a", "b"),
        "p4_2_l1_a_to_R": l1_e1.count("a", "R1"),
        "p4_2_l1_R_to_b": l1_e1.count("R1", "b"),
        "p4_2_l1_a_to_b": l1_e1.count("a", "b"),
        "p4_2_l1_activate_ab": round(l1_e1.activate("a").get("b", 0.0), 9),
        "p4_3_l0_reversal_same_state": state_sig("undirected", l0_e1) == state_sig("undirected", l0_e3),
        "p4_3_l1_reversal_same_counts": l1_e1.directed_count == l1_e3.directed_count,
        "p4_4_l2_aRb": l2["e1"].count("a", "R1", "b"),
        "p4_4_l2_bRa": l2["e1"].count("b", "R1", "a"),
        "p4_5_l0_ab_with_filler": l0_e4.connection_count("a", "b"),
        "p4_5_l2_aRb_with_filler": l2["e4"].count("a", "R1", "b"),
        "p4_5_l2_axR": l2["e4"].count("a", "x", "R1"),
        "storage": "P4 L0 = SynapseNet; L1 = OrderLayer; L2 = ContextLayer",
    }


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def run() -> dict:
    c = Checker()
    h_before = all_hashes()

    cells = {}
    for agg in ("max", "soft"):
        for role in ("absent", "present"):
            for direction in ("undirected", "directed"):
                key = f"{agg}|{role}|{direction}"
                cells[key] = cell_profile(agg, role, direction)

    # v2-C01..C08
    for idx, ((agg, role, direction), pred) in enumerate(PREDICTED.items(), start=1):
        got = cells[f"{agg}|{role}|{direction}"]
        vec = (got["t1_order"], got["t2_multipath"],
               got["t3_role_single_marker"], got["t4_direct_bind"])
        c.check(f"v2-C{idx:02d} M1: {agg} × {role} × {direction}",
                vec == pred, f"预期 {pred} / 实测 {vec}；detail={got['detail']}")

    # v2-C09 M2
    role_pairs = [("max", "undirected"), ("max", "directed"),
                  ("soft", "undirected"), ("soft", "directed")]
    m2_ok = all(
        tuple(cells[f"{agg}|absent|{d}"][k] for k in
              ("t1_order", "t2_multipath", "t3_role_single_marker", "t4_direct_bind"))
        == tuple(cells[f"{agg}|present|{d}"][k] for k in
                 ("t1_order", "t2_multipath", "t3_role_single_marker", "t4_direct_bind"))
        for agg, d in role_pairs)
    c.check("v2-C09 M2: Role 两取值四位逐项相等（仅单标记操作范围）", m2_ok,
            f"{len(role_pairs)} 对（agg × direction）逐项相等 = {m2_ok}")

    # v2-C10 M3：只翻转 T1；T4 两端均 True
    m3_ok = True
    m3_detail = []
    for agg in ("max", "soft"):
        for role in ("absent", "present"):
            u = cells[f"{agg}|{role}|undirected"]
            d = cells[f"{agg}|{role}|directed"]
            ok = (u["t1_order"] is False and d["t1_order"] is True
                  and u["t4_direct_bind"] is True and d["t4_direct_bind"] is True)
            m3_ok = m3_ok and ok
            m3_detail.append(f"{agg}/{role}: {ok}")
    c.check("v2-C10 M3: Direction 只翻转 T1；T4 两端均 True", m3_ok, "；".join(m3_detail))

    # v2-C11 M4
    m4_ok = True
    m4_detail = []
    for role in ("absent", "present"):
        for direction in ("undirected", "directed"):
            mx = cells[f"max|{role}|{direction}"]
            sf = cells[f"soft|{role}|{direction}"]
            ok = (mx["t2_multipath"] is False and sf["t2_multipath"] is True)
            m4_ok = m4_ok and ok
            m4_detail.append(f"{role}/{direction}: {ok}")
    c.check("v2-C11 M4: Aggregation 翻转 T2（Max F → Soft T）", m4_ok, "；".join(m4_detail))

    # P1a
    p1a = run_p1a()
    c.check("v2-C12 【已知性质复现】P1a-1 链顺序 == 真实顺序",
            p1a["p1a1_matches_true"], f"{p1a['p1a1_order_from_wave']}")
    c.check("v2-C13 【已知性质复现】P1a-2 叉的一致顺序数 == 2",
            p1a["p1a2_consistent_order_count"] == 2,
            f"wave={p1a['p1a2_fork_wave']}；orders={p1a['p1a2_consistent_orders']}")
    c.check("v2-C14 【已知性质复现】P1a-3 wave 正/反相同（方向盲）",
            p1a["p1a3_wave_cannot_tell_direction"],
            f"正向={p1a['p1a3_wave_vector_forward']}；反向={p1a['p1a3_wave_vector_reversed']}")
    c.check("v2-C15 P1a-4a 无向振幅正/反相同",
            p1a["p1a4_undirected_amplitudes_same"], "无向边集对排列不变")
    c.check("v2-C16 P1a-4b L1 振幅正/反不同",
            not p1a["p1a4_directed_amplitudes_same"],
            f"正向 x1/x2={p1a['p1a4_directed_forward_x1_x2']}；"
            f"反向 x1/x2={p1a['p1a4_directed_reversed_x1_x2']}")
    c.check("v2-C17 【已知性质复现】P1a-5 末态重建 wave 错配 == 0",
            p1a["p1a5_rank_vs_wave_mismatches"] == 0,
            f"错配={p1a['p1a5_rank_vs_wave_mismatches']}；轨迹事件={p1a['trajectory_events']}")

    # P4
    p4 = run_p4()
    c.check("v2-C18 【已知性质复现】P4-1 L0 不标关系（E1/E2 的 a–b 计数相同）",
            p4["p4_1_l0_ab_count_e1"] == p4["p4_1_l0_ab_count_e2"] == REPS,
            f"E1={p4['p4_1_l0_ab_count_e1']}、E2={p4['p4_1_l0_ab_count_e2']}")
    c.check("v2-C19 【已知性质复现】P4-2 L1 中介结构 100/100/0",
            (p4["p4_2_l1_a_to_R"], p4["p4_2_l1_R_to_b"], p4["p4_2_l1_a_to_b"])
            == (REPS, REPS, 0),
            f"{p4['p4_2_l1_a_to_R']}/{p4['p4_2_l1_R_to_b']}/{p4['p4_2_l1_a_to_b']}；"
            f"a 激活到 b={p4['p4_2_l1_activate_ab']}")
    c.check("v2-C20 【已知性质复现】P4-3 L0 同状态 / L1 不同计数",
            p4["p4_3_l0_reversal_same_state"] is True
            and p4["p4_3_l1_reversal_same_counts"] is False,
            f"L0 同状态={p4['p4_3_l0_reversal_same_state']}；"
            f"L1 同计数={p4['p4_3_l1_reversal_same_counts']}")
    c.check("v2-C21 【已知性质复现】P4-4 L2 有序三元组 100/0",
            (p4["p4_4_l2_aRb"], p4["p4_4_l2_bRa"]) == (REPS, 0),
            f"{p4['p4_4_l2_aRb']}/{p4['p4_4_l2_bRa']}")
    c.check("v2-C22 【已知性质复现】P4-5 填词：L0 100 / L2 0",
            (p4["p4_5_l0_ab_with_filler"], p4["p4_5_l2_aRb_with_filler"]) == (REPS, 0),
            f"L0 a–b={p4['p4_5_l0_ab_with_filler']}；"
            f"L2 a,R,b={p4['p4_5_l2_aRb_with_filler']}（a,x,R={p4['p4_5_l2_axR']}）")

    # 只读
    h_after = all_hashes()
    c.check("v2-C23 R0: 八文件哈希前后一致且等于登记值",
            h_before == h_after and all(h_after[f] == v for f, v in EXPECTED.items()),
            f"before==after={h_before == h_after}；"
            + "；".join(f"{f}={h_after[f]}" for f in HASH_FILES))

    four_layer = {
        "capability": {
            "matrix": {k: {kk: v[kk] for kk in
                           ("t1_order", "t2_multipath", "t3_role_single_marker", "t4_direct_bind")}
                       for k, v in cells.items()},
            "p1a": {k: p1a[k] for k in
                    ("p1a1_matches_true", "p1a2_consistent_order_count",
                     "p1a3_wave_cannot_tell_direction", "p1a4_undirected_amplitudes_same",
                     "p1a4_directed_amplitudes_same", "p1a5_rank_vs_wave_mismatches")},
            "p4": {k: p4[k] for k in
                   ("p4_1_l0_ab_count_e1", "p4_1_l0_ab_count_e2", "p4_2_l1_a_to_R",
                    "p4_2_l1_R_to_b", "p4_2_l1_a_to_b", "p4_3_l0_reversal_same_state",
                    "p4_3_l1_reversal_same_counts", "p4_4_l2_aRb", "p4_4_l2_bRa",
                    "p4_5_l0_ab_with_filler", "p4_5_l2_aRb_with_filler")},
        },
        "representation": {
            "L0": "无序对计数；事件内任意排列 → 同一状态",
            "A1": "事件内所有 i<j 有序对计数 + floor=1.0 的反向弱可达（不是反向边存在）",
            "L1": "相邻有向对计数；事件顺序有意义；非相邻对不记录",
            "L2": "相邻有序三元组 (a,b)->c；要求 a,b,c 相邻",
            "role_markers": "普通节点；单标记查询不产生消歧能力",
        },
        "attribution": {
            "order": "T1 由 Direction 轴（无向 → A1 的方向位）翻转；T4 在 A1 下不再区分",
            "multipath": "T2 由 Aggregation 轴（Max → Soft）翻转",
            "role": "仅单标记测试；双槽位未测，E80 核心假设未决",
            "triple": "显式中介节点 + 方向（L1 路径）或 L2 有序三元组；不是边标签",
        },
        "minimality": {
            "order": "在 L0 的同一事件窗口上加 1 个方向位（A1），不换层",
            "multipath": "0 个额外存储（只换读取规则）",
            "role": "未验证（双槽位未测）",
            "triple": "1 个中介节点 + 方向，或 L2 的三元组键",
        },
        "boundaries": {
            "t4": "A1 下 8 格全 True，失去区分能力；不占 E80 结论",
            "t3_order_dependence": "T3=False 依赖预注册的字典序升序遍历（B03 型）；"
                                   "换序可能打破 dog==cat，那是遍历顺序造成的，不是单标记语义",
            "soft_cap": "cap=1.0 是 E28 人为上限；未封顶原始和 1.71（E28 T5）",
            "adj_private": "Soft 无向读取端只读依赖 L0 的 _adj（E28 同源既有耦合）",
            "role_scope": "T3 只测单标记；subject/object 双槽位未实现、未预注册",
        },
    }

    return {
        "id": "exp80_pre_v2",
        "title": "E80-PRE-v2: A1 方向位的 8 格矩阵 + P1a + P4",
        "passed": c.passed,
        "checks": c.checks,
        "data": {
            "params": {"REPS": REPS, "HOP": HOP, "CAP": CAP, "FLOOR": FLOOR, "TOL": TOL},
            "cells": cells,
            "p1a": p1a,
            "p4": p4,
            "storage_map": {
                "matrix_undirected": "SynapseNet (L0)",
                "matrix_directed": "DirectedL0 (A1, 实验文件内)",
                "p1a_undirected": "SynapseNet (L0)",
                "p1a_directed": "OrderLayer (L1)",
                "p4": "L0 / L1 / L2",
            },
            "known_replication_checks": sorted(KNOWN_REPLICATION),
            "four_layer_report": four_layer,
            "readonly": {"hashes_before": h_before, "hashes_after": h_after,
                         "expected": EXPECTED},
        },
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    print(json.dumps(run(), ensure_ascii=False, indent=2))
