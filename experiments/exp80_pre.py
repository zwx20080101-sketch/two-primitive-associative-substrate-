"""E80-PRE: L0 基底的 8 格能力矩阵 + 轨迹顺序 + 三元组承载。

严格按 DESIGN-E80-PRE.md；**不改任何已验收文件**。

三块：
  A. 8 格矩阵：Aggregation(Max/Soft) × Role(无/有) × Direction(无向/有向)
     每格测 T1 顺序影子 / T2 多路证据 / T3 角色单独消歧 / T4 事件内直接绑定
  B. P1a：单步扩散的中间态轨迹——波次给"距离分层"，还是给"方向"？
  C. P4：L0/L1/L2 能否原生承载 (a, R, b) 三元组？

四层报告：Capability / Representation / Attribution / Minimality。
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
TOL = 1e-9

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

# 预注册的矩阵预测（DESIGN §3.1 M1）
PREDICTED = {
    ("max", "absent", "undirected"): (False, False, False, True),
    ("max", "present", "undirected"): (False, False, False, True),
    ("max", "absent", "directed"): (True, False, False, False),
    ("max", "present", "directed"): (True, False, False, False),
    ("soft", "absent", "undirected"): (False, True, False, True),
    ("soft", "present", "undirected"): (False, True, False, True),
    ("soft", "absent", "directed"): (True, True, False, False),
    ("soft", "present", "directed"): (True, True, False, False),
}


def _sha16(p: str) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def all_hashes() -> dict:
    return {f: _sha16(f) for f in HASH_FILES}


# ---------------------------------------------------------------------------
# 语料构造
# ---------------------------------------------------------------------------
def build(direction: str, events: list[list[str]]):
    """按方向构造存储：无向 = L0，有向 = L1。"""
    if direction == "undirected":
        net = SynapseNet()
        for ev in events:
            for _ in range(REPS):
                net.learn(ev)
        return net
    l1 = OrderLayer()
    for ev in events:
        for _ in range(REPS):
            l1.learn(ev)
    return l1


def state_sig(direction: str, obj) -> tuple:
    if direction == "undirected":
        return tuple(sorted((k, v["count"]) for k, v in obj.connections.items()))
    return tuple(sorted(obj.directed_count.items()))


# ---------------------------------------------------------------------------
# 两种聚合（Max = 自带 activate；Soft = E28 语义）
# ---------------------------------------------------------------------------
def _neighbors(direction: str, obj, u: str):
    if direction == "undirected":
        return sorted(obj._adj.get(u, ()))
    return sorted(obj.neighbors(u))


def max_activate(direction: str, obj, seed: str) -> dict:
    return obj.activate(seed)


def soft_activate(direction: str, obj, seed: str, cap: float = CAP) -> dict:
    """E28 的 sum 规则：单次发射 + 出队冻结 + 累加 + 封顶。"""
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
    # T1: a→b vs b→a 的存储状态是否不同
    s_ab = build(direction, [["a", "b"]])
    s_ba = build(direction, [["b", "a"]])
    t1 = state_sig(direction, s_ab) != state_sig(direction, s_ba)

    # T2: 单路 vs 双路（读数差）
    single = build(direction, [["A", "B"], ["A", "C"]])
    dual = build(direction, [["A", "B"], ["B", "C"], ["A", "C"]])
    v_single = activate(agg, direction, single, "A").get("C", 0.0)
    v_dual = activate(agg, direction, dual, "A").get("C", 0.0)
    t2 = abs(v_single - v_dual) > TOL

    # T3: 角色标记【单独】作种子能否消歧
    if role == "absent":
        role_obj = build(direction, [["dog", "cat"]])
        try:
            activate(agg, direction, role_obj, "M_AGENT")
            v_dog = v_cat = float("nan")
            t3_reason = "marker unlearned but query did not raise"
        except KeyError:
            v_dog = v_cat = float("nan")
            t3_reason = "marker not in vocabulary (Role=无)"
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

    # T4: 隔着填词时是否直接绑定 a–b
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
# P1a：单步扩散的中间态轨迹
# ---------------------------------------------------------------------------
def instrumented_max(direction: str, obj, seed: str) -> dict:
    """复刻 max 扩散，并记录每次松弛的 (wave, from, to, arrival)。"""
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
    fwd_events = [chain]
    rev_events = [list(reversed(chain))]

    und_fwd = build("undirected", und_events)
    und_rev = build("undirected", [list(reversed(e)) for e in und_events])
    dir_fwd = build("directed", fwd_events)
    dir_rev = build("directed", rev_events)

    rf = instrumented_max("directed", dir_fwd, "x0")
    rr = instrumented_max("directed", dir_rev, "x0")
    uf = instrumented_max("undirected", und_fwd, "x0")
    ur = instrumented_max("undirected", und_rev, "x0")

    chain_order_from_wave = sorted(uf["wave"], key=lambda n: (uf["wave"][n], n))

    fork = build("undirected", [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]])
    fk = instrumented_max("undirected", fork, "a")
    orders = consistent_orders(fk["wave"])

    wave_same = rf["wave"] == rr["wave"]
    und_amp_same = uf["acts"] == ur["acts"]
    dir_amp_same = rf["acts"] == rr["acts"]

    rank_fwd = sorted(rf["acts"], key=lambda n: (-rf["acts"][n], n))
    wave_order_fwd = sorted(rf["acts"], key=lambda n: (rf["wave"][n], n))
    mismatches = sum(1 for a, b in zip(rank_fwd, wave_order_fwd) if a != b)

    return {
        "chain": chain,
        "p1a1_order_from_wave": chain_order_from_wave,
        "p1a1_matches_true": chain_order_from_wave == chain,
        "p1a2_fork_wave": fk["wave"],
        "p1a2_consistent_orders": orders,
        "p1a2_consistent_order_count": len(orders),
        "p1a3_wave_vector_forward": rf["wave"],
        "p1a3_wave_vector_reversed": rr["wave"],
        "p1a3_wave_cannot_tell_direction": wave_same,
        "p1a4_undirected_amplitudes_same": und_amp_same,
        "p1a4_directed_amplitudes_same": dir_amp_same,
        "p1a4_directed_forward_x1_x2": [round(rf["acts"].get("x1", 0.0), 9),
                                       round(rf["acts"].get("x2", 0.0), 9)],
        "p1a4_directed_reversed_x1_x2": [round(rr["acts"].get("x1", 0.0), 9),
                                         round(rr["acts"].get("x2", 0.0), 9)],
        "p1a5_rank_vs_wave_mismatches": mismatches,
        "trajectory_events": len(rf["trajectory"]),
        "trajectory_head": rf["trajectory"][:6],
    }


# ---------------------------------------------------------------------------
# P4：(a, R, b) 三元组
# ---------------------------------------------------------------------------
def run_p4() -> dict:
    e1 = ["a", "R1", "b"]
    e2 = ["a", "R2", "b"]
    e3 = ["b", "R1", "a"]
    e4 = ["a", "x", "R", "b"]

    l0_e1 = build("undirected", [e1])
    l0_e2 = build("undirected", [e2])
    l0_e3 = build("undirected", [e3])
    l0_e4 = build("undirected", [e4])

    l1_e1 = build("directed", [e1])
    l1_e3 = build("directed", [e3])

    l2_e1 = ContextLayer()
    for _ in range(REPS):
        l2_e1.learn(e1)
    l2_e3 = ContextLayer()
    for _ in range(REPS):
        l2_e3.learn(e3)
    l2_e4 = ContextLayer()
    for _ in range(REPS):
        l2_e4.learn(e4)

    return {
        "p4_1_l0_ab_count_e1": l0_e1.connection_count("a", "b"),
        "p4_1_l0_ab_count_e2": l0_e2.connection_count("a", "b"),
        "p4_2_l1_a_to_R": l1_e1.count("a", "R1"),
        "p4_2_l1_R_to_b": l1_e1.count("R1", "b"),
        "p4_2_l1_a_to_b": l1_e1.count("a", "b"),
        "p4_2_l1_activate_ab": round(l1_e1.activate("a").get("b", 0.0), 9),
        "p4_3_l0_reversal_same_state": state_sig("undirected", l0_e1) == state_sig("undirected", l0_e3),
        "p4_3_l1_reversal_same_counts": l1_e1.directed_count == l1_e3.directed_count,
        "p4_4_l2_aRb": l2_e1.count("a", "R1", "b"),
        "p4_4_l2_bRa": l2_e1.count("b", "R1", "a"),
        "p4_5_l0_ab_with_filler": l0_e4.connection_count("a", "b"),
        "p4_5_l2_aRb_with_filler": l2_e4.count("a", "R", "b"),
        "p4_5_l2_axR": l2_e4.count("a", "x", "R"),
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

    # M1：逐格核对预测
    for (agg, role, direction), pred in PREDICTED.items():
        got = cells[f"{agg}|{role}|{direction}"]
        vec = (got["t1_order"], got["t2_multipath"],
               got["t3_role_single_marker"], got["t4_direct_bind"])
        c.check(f"M1 矩阵预测: {agg} × {role} × {direction}",
                vec == pred, f"预期 {pred} / 实测 {vec}")

    # M2：Role 轴零贡献
    role_pairs = [("max", "undirected"), ("max", "directed"),
                  ("soft", "undirected"), ("soft", "directed")]
    m2_ok = all(
        tuple(cells[f"{agg}|absent|{d}"][k] for k in
              ("t1_order", "t2_multipath", "t3_role_single_marker", "t4_direct_bind"))
        == tuple(cells[f"{agg}|present|{d}"][k] for k in
                 ("t1_order", "t2_multipath", "t3_role_single_marker", "t4_direct_bind"))
        for agg, d in role_pairs)
    c.check("M2 Role 轴不改变任何能力列（角色标记不是存储维度）", m2_ok,
            f"{len(role_pairs)} 对（agg × direction）的四位列逐项相等 = {m2_ok}")

    # M3：Direction 轴翻转 T1 / T4
    m3_ok = True
    m3_detail = []
    for agg in ("max", "soft"):
        for role in ("absent", "present"):
            u = cells[f"{agg}|{role}|undirected"]
            d = cells[f"{agg}|{role}|directed"]
            ok = (u["t1_order"] is False and d["t1_order"] is True
                  and u["t4_direct_bind"] is True and d["t4_direct_bind"] is False)
            m3_ok = m3_ok and ok
            m3_detail.append(f"{agg}/{role}: {ok}")
    c.check("M3 Direction 轴翻转 T1（F→T）与 T4（T→F）", m3_ok, "；".join(m3_detail))

    # M4：Aggregation 轴翻转 T2
    m4_ok = True
    m4_detail = []
    for role in ("absent", "present"):
        for direction in ("undirected", "directed"):
            mx = cells[f"max|{role}|{direction}"]
            sf = cells[f"soft|{role}|{direction}"]
            ok = (mx["t2_multipath"] is False and sf["t2_multipath"] is True)
            m4_ok = m4_ok and ok
            m4_detail.append(f"{role}/{direction}: {ok}")
    c.check("M4 Aggregation 轴翻转 T2（Max F → Soft T）", m4_ok, "；".join(m4_detail))

    # P1a
    p1a = run_p1a()
    c.check("P1a-1 链：由波次得到的顺序 == 真实顺序", p1a["p1a1_matches_true"],
            f"{p1a['p1a1_order_from_wave']}")
    c.check("P1a-2 叉：与波次相容的线性顺序数 == 2（并列波次可互换）",
            p1a["p1a2_consistent_order_count"] == 2,
            f"wave={p1a['p1a2_fork_wave']}；orders={p1a['p1a2_consistent_orders']}")
    c.check("P1a-3 只看 wave 向量：正向与反向不可区分",
            p1a["p1a3_wave_cannot_tell_direction"],
            f"正向={p1a['p1a3_wave_vector_forward']}；反向={p1a['p1a3_wave_vector_reversed']}")
    c.check("P1a-4a 无向：正向/反向振幅完全相同（方向不可辨）",
            p1a["p1a4_undirected_amplitudes_same"], "无向边集对排列不变")
    c.check("P1a-4b 有向：正向/反向振幅不同（方向可辨）",
            not p1a["p1a4_directed_amplitudes_same"],
            f"正向 x1/x2={p1a['p1a4_directed_forward_x1_x2']}；"
            f"反向 x1/x2={p1a['p1a4_directed_reversed_x1_x2']}")
    c.check("P1a-5 末态按值排名可重建波次（Max，错配 = 0）",
            p1a["p1a5_rank_vs_wave_mismatches"] == 0,
            f"错配数={p1a['p1a5_rank_vs_wave_mismatches']}；轨迹松弛事件={p1a['trajectory_events']}")

    # P4
    p4 = run_p4()
    c.check("P4-1 L0 不把关系标注在 a–b 边上（E1/E2 的 a–b 计数相同）",
            p4["p4_1_l0_ab_count_e1"] == p4["p4_1_l0_ab_count_e2"] == REPS,
            f"E1={p4['p4_1_l0_ab_count_e1']}、E2={p4['p4_1_l0_ab_count_e2']}")
    c.check("P4-2 L1 以中介节点承载关系：a→R=100、R→b=100、a→b=0",
            (p4["p4_2_l1_a_to_R"], p4["p4_2_l1_R_to_b"], p4["p4_2_l1_a_to_b"])
            == (REPS, REPS, 0),
            f"{p4['p4_2_l1_a_to_R']}/{p4['p4_2_l1_R_to_b']}/{p4['p4_2_l1_a_to_b']}；"
            f"a 激活到 b={p4['p4_2_l1_activate_ab']}")
    c.check("P4-3 正反三元组：L0 不可区分、L1 可区分",
            p4["p4_3_l0_reversal_same_state"] is True
            and p4["p4_3_l1_reversal_same_counts"] is False,
            f"L0 同状态={p4['p4_3_l0_reversal_same_state']}；"
            f"L1 同计数={p4['p4_3_l1_reversal_same_counts']}")
    c.check("P4-4 L2 原生存储有序三元组：count(a,R,b)=100、count(b,R,a)=0",
            (p4["p4_4_l2_aRb"], p4["p4_4_l2_bRa"]) == (REPS, 0),
            f"{p4['p4_4_l2_aRb']}/{p4['p4_4_l2_bRa']}")
    c.check("P4-5 填词：L0 仍绑定 a–b=100，L2 的三元组断裂为 0",
            (p4["p4_5_l0_ab_with_filler"], p4["p4_5_l2_aRb_with_filler"]) == (REPS, 0),
            f"L0 a–b={p4['p4_5_l0_ab_with_filler']}；"
            f"L2 a,R,b={p4['p4_5_l2_aRb_with_filler']}（a,x,R={p4['p4_5_l2_axR']}）")

    # 只读
    h_after = all_hashes()
    c.check("R0 只读：八文件哈希前后一致且等于登记值",
            h_before == h_after and all(h_after[f] == v for f, v in EXPECTED.items()),
            f"before==after={h_before == h_after}；"
            + "；".join(f"{f}={h_after[f]}" for f in ("synapse_net.py", "order_layer.py",
                                                      "context_layer.py")))

    # 四层报告（由实测数据生成，结构见 DESIGN §4）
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
            "L0": "无序对计数 {('u','v'): N}；同一事件内任意排列 → 同一状态（无方向、无关系标签）",
            "L1": "相邻有向对计数 {(u,v): n(u→v)}；事件顺序有意义；非相邻对不记录",
            "L2": "相邻有序三元组 {(a,b): {c: n}}；精确的相邻 token 顺序；(a,R,b) 可存但要求 a,R,b 相邻",
            "role_markers": "普通节点；本身无角色语义（T3 在 8 格全部为 False）",
        },
        "attribution": {
            "order": "L1 的方向计数（与 Max/Soft 无关）",
            "multipath": "Soft 读取端（与方向/角色无关）",
            "role": "输入词表提供标记；消歧需要前缀/三元组读取端（L2），单标记不够",
            "triple": "显式中介节点 + 方向（L1 路径）或 L2 有序三元组；不是边标签",
        },
        "minimality": {
            "order": "1 个额外计数轴（方向）",
            "multipath": "0 个额外存储（只换读取规则）",
            "role": "1 个标记 token + 一个双 token 前缀读取端（L2）",
            "triple": "1 个中介节点 + 方向，或 L2 的三元组键；无原生'边标签'",
        },
    }

    return {
        "id": "exp80_pre",
        "title": "E80-PRE L0 基底：8 格能力矩阵 + 轨迹顺序 + 三元组承载",
        "passed": c.passed,
        "checks": c.checks,
        "data": {
            "params": {"REPS": REPS, "HOP": HOP, "CAP": CAP, "TOL": TOL},
            "cells": cells,
            "p1a": p1a,
            "p4": p4,
            "four_layer_report": four_layer,
            "readonly": {"hashes_before": h_before, "hashes_after": h_after,
                         "expected": EXPECTED},
        },
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    print(json.dumps(run(), ensure_ascii=False, indent=2))
