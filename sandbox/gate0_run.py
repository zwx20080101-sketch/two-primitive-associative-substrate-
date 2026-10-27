"""Gate 0.0 run: pure self-reference, 500 ticks, W=5.

No writes during the run: each tick is topK_16(activate(seed_prev)) only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.gate0 import HOP_DECAY, TAU_L4, build_chain
from sandbox.l0_handle import L0Handle
from sandbox.startup_guard import verify_vendor

TICKS = 500
K = 16
W = 5

SEEDS = {
    "G1": {"N0": 1.0},
    "G2": {"N32": 1.0},
    "G3": {"N0": 1.0, "N63": 1.0},
}


def topk(acts: dict, all_nodes: list[str], k: int = K) -> list[tuple[str, float]]:
    """Top-k by (-value, id); missing nodes are zero and ordered by id."""
    rows = [(n, float(acts.get(n, 0.0))) for n in all_nodes]
    rows.sort(key=lambda kv: (-kv[1], kv[0]))
    return rows[:k]


def entropy(acts: dict, tau: float = TAU_L4):
    vals = [v for v in acts.values() if v > tau]
    if len(vals) < 2:
        return None
    total = sum(vals)
    if total <= 0:
        return None
    h = 0.0
    for v in vals:
        p = v / total
        h -= p * math.log2(p)
    return h


def metrics(acts: dict, all_nodes: list[str], prev_top: list | None) -> dict:
    support = [n for n in all_nodes if acts.get(n, 0.0) > TAU_L4]
    top = topk(acts, all_nodes)
    overlap = None
    if prev_top is not None:
        prev = {n for n, _ in prev_top}
        cur = {n for n, _ in top}
        overlap = len(prev & cur) / K
    return {
        "support_size": len(support),
        "support": support,
        "entropy": entropy(acts),
        "overlap": overlap,
        "max_act": max(acts.values()) if acts else 0.0,
        "topk": [n for n, _ in top],
        "topk_values": {n: round(v, 12) for n, v in top},
    }


def violations(m: dict) -> list[str]:
    out = []
    if m["support_size"] < 2:
        out.append("|S|<2")
    if m["support_size"] > 16:
        out.append("|S|>16")
    if m["entropy"] is not None:
        if m["entropy"] < 0.5:
            out.append("H<0.5")
        if m["entropy"] > 4.0:
            out.append("H>4.0")
    if m["overlap"] is not None:
        if m["overlap"] < 0.2:
            out.append("overlap<0.2")
        if m["overlap"] > 0.9:
            out.append("overlap>0.9")
    if m["max_act"] < 1e-6:
        out.append("max_act<1e-6")
    return out


def crash_form(violation_rows: list[list[str]]) -> str:
    flat = {v for row in violation_rows for v in row}
    if flat & {"|S|<2", "H<0.5", "max_act<1e-6"}:
        return "死寂"
    if flat & {"|S|>16", "H>4.0"}:
        return "爆炸"
    if "overlap<0.2" in flat:
        return "乱跳"
    if "overlap>0.9" in flat:
        return "复读"
    return "稳定"


def run_group(handle: L0Handle, seed: dict, all_nodes: list[str]) -> dict:
    rows = []
    prev_top = None
    acts = handle.activate(seed, hop_decay=HOP_DECAY)
    out_of_bounds_flags = []

    for t in range(TICKS):
        m = metrics(acts, all_nodes, prev_top)
        v = violations(m)
        rows.append({"tick": t, **m, "violations": v})
        out_of_bounds_flags.append(bool(v))

        # W=5 consecutive out-of-bounds -> crash
        if len(out_of_bounds_flags) >= W and all(out_of_bounds_flags[-W:]):
            first = t - W + 1
            window = rows[first:t + 1]
            return {
                "status": "crash",
                "first_oob_tick": first,
                "crash_form": crash_form([r["violations"] for r in window]),
                "violations_window": [r["violations"] for r in window],
                "rows": rows,
            }

        prev_top = topk(acts, all_nodes)
        seed_next = {n: val for n, val in prev_top}
        acts = handle.activate(seed_next, hop_decay=HOP_DECAY)

    return {
        "status": "stable",
        "first_oob_tick": None,
        "crash_form": "稳定",
        "violations_window": [],
        "rows": rows,
    }


def same_form_pairs(results: dict) -> dict:
    eligible = [g for g in ("G1", "G2", "G3")
                if not (g == "G2" and results[g]["rows"][0]["support_size"] > 16)]
    pairs = []
    for i in range(len(eligible)):
        for j in range(i + 1, len(eligible)):
            a, b = eligible[i], eligible[j]
            ra, rb = results[a], results[b]
            if ra["crash_form"] != rb["crash_form"]:
                continue
            if ra["first_oob_tick"] is None or rb["first_oob_tick"] is None:
                continue
            t1, t2 = ra["first_oob_tick"], rb["first_oob_tick"]
            mean = (t1 + t2) / 2
            ok = abs(t1 - t2) <= 0.5 * mean
            pairs.append({
                "pair": [a, b],
                "form": ra["crash_form"],
                "t1": t1,
                "t2": t2,
                "mean": mean,
                "pass": ok,
            })
    return {
        "eligible": eligible,
        "pairs": pairs,
        "pass": any(p["pass"] for p in pairs),
    }


def main() -> dict:
    verify_vendor()
    handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
    build_chain(handle)
    snapshot = handle.state_snapshot()
    all_nodes = sorted(snapshot["nodes"])

    results = {}
    for name, seed in SEEDS.items():
        r = run_group(handle, seed, all_nodes)
        results[name] = r

    summary = {
        name: {
            "status": r["status"],
            "first_oob_tick": r["first_oob_tick"],
            "crash_form": r["crash_form"],
            "violations_window": r["violations_window"],
            "tick0": {k: r["rows"][0][k] for k in
                      ("support_size", "entropy", "overlap", "max_act")},
            "tick1": {k: r["rows"][1][k] for k in
                      ("support_size", "entropy", "overlap", "max_act")},
        }
        for name, r in results.items()
    }

    payload = {
        "baseline_hash_gate00": l0_state_hash(snapshot),
        "params": {"TICKS": TICKS, "K": K, "W": W, "TAU_L4": TAU_L4,
                   "hop_decay": HOP_DECAY, "lambda": 0.0, "g": 0.0},
        "seeds": SEEDS,
        "summary": summary,
        "same_form": same_form_pairs(results),
        "series": {name: r["rows"] for name, r in results.items()},
    }

    out = Path(__file__).resolve().parent / "results" / "gate0_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    p = main()
    print(json.dumps({k: p[k] for k in
                      ("baseline_hash_gate00", "params", "seeds", "summary", "same_form")},
                     ensure_ascii=False, indent=2))
