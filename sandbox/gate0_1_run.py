"""Gate 0.1: intervention run (full vs noise-off), 500 ticks each.

Full intervention = noise seeds + low-pass + truncation + support/exploration.
Ablation = same minus noise seeds.
The run does NOT stop at crash: it records the first W=5 window and continues.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.gate0 import HOP_DECAY, build_chain
from sandbox.gate0_run import SEEDS, TICKS, W, crash_form, metrics, topk, violations
from sandbox.l0_handle import L0Handle
from sandbox.startup_guard import verify_vendor

NOISE_N = 2
NOISE_EPS = 0.1
NOISE_SEED = 20261026
ALPHA = 0.7
MODES = ("full", "no_noise")


def run_mode(handle: L0Handle, seed0: dict, all_nodes: list[str],
             mode: str, group_index: int) -> dict:
    rng = random.Random(NOISE_SEED + group_index)
    rows = []
    flags = []
    first_oob = None
    first_window = None
    prev_top = None
    prev_top_vals = None
    prev_support = None
    unchanged = 0

    acts = handle.activate(seed0, hop_decay=HOP_DECAY)
    for t in range(TICKS):
        m = metrics(acts, all_nodes, prev_top)
        v = violations(m)
        rows.append({"tick": t, **m, "violations": v})
        flags.append(bool(v))

        if first_oob is None and len(flags) >= W and all(flags[-W:]):
            first_oob = t - W + 1
            first_window = [r["violations"] for r in rows[first_oob:t + 1]]

        # next seed = topK_16(activation)
        top = topk(acts, all_nodes)
        seed_next = {n: val for n, val in top}

        # low-pass (both modes); no effect on an exact fixed point
        if prev_top_vals is not None:
            for n, val in list(seed_next.items()):
                seed_next[n] = ALPHA * val + (1.0 - ALPHA) * prev_top_vals.get(n, val)

        # truncation / cap (both modes)
        seed_next = {n: min(1.0, val) for n, val in seed_next.items()}

        # noise seeds: full only, from t=1 onward
        if mode == "full" and t >= 1:
            exclude = set(seed_next)
            candidates = [n for n in all_nodes if n not in exclude]
            for n in rng.sample(candidates, min(NOISE_N, len(candidates))):
                seed_next[n] = NOISE_EPS

        # support monitoring + exploration: full only, unchanged 5 ticks, no violation
        if prev_support == m["support_size"]:
            unchanged += 1
        else:
            unchanged = 0
        if mode == "full" and unchanged >= 5 and not v:
            exclude = set(seed_next)
            candidates = [n for n in all_nodes if n not in exclude]
            for n in rng.sample(candidates, min(2, len(candidates))):
                seed_next[n] = NOISE_EPS

        prev_top = top
        prev_top_vals = {n: val for n, val in top}
        prev_support = m["support_size"]
        acts = handle.activate(seed_next, hop_decay=HOP_DECAY)

    form = crash_form(first_window) if first_window else "稳定"
    return {
        "mode": mode,
        "first_oob_tick": first_oob,
        "crash_form": form,
        "violations_window": first_window or [],
        "rows": rows,
    }


def main() -> dict:
    verify_vendor()
    handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
    build_chain(handle)
    snapshot = handle.state_snapshot()
    all_nodes = sorted(snapshot["nodes"])

    results = {}
    for gi, (name, seed) in enumerate(SEEDS.items()):
        for mode in MODES:
            results[f"{name}|{mode}"] = run_mode(handle, seed, all_nodes, mode, gi)

    summary = {}
    comparison = {}
    for name in SEEDS:
        full = results[f"{name}|full"]
        abl = results[f"{name}|no_noise"]
        summary[f"{name}|full"] = {
            "first_oob_tick": full["first_oob_tick"],
            "crash_form": full["crash_form"],
            "violations_window": full["violations_window"],
        }
        summary[f"{name}|no_noise"] = {
            "first_oob_tick": abl["first_oob_tick"],
            "crash_form": abl["crash_form"],
            "violations_window": abl["violations_window"],
        }
        comparison[name] = {
            "full": [full["first_oob_tick"], full["crash_form"]],
            "no_noise": [abl["first_oob_tick"], abl["crash_form"]],
            "different": (full["first_oob_tick"], full["crash_form"])
                         != (abl["first_oob_tick"], abl["crash_form"]),
        }

    payload = {
        "baseline_hash_gate00": l0_state_hash(snapshot),
        "params": {
            "TICKS": TICKS,
            "K": 16,
            "W": W,
            "TAU_L4": 0.5,
            "hop_decay": HOP_DECAY,
            "lambda": 0.0,
            "g": 0.0,
            "NOISE_N": NOISE_N,
            "NOISE_EPS": NOISE_EPS,
            "NOISE_SEED": NOISE_SEED,
            "ALPHA": ALPHA,
            "modes": list(MODES),
        },
        "seeds": SEEDS,
        "summary": summary,
        "comparison": comparison,
        "series": {k: v["rows"] for k, v in results.items()},
    }

    out = Path(__file__).resolve().parent / "results" / "gate0_1_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    p = main()
    print(json.dumps({k: p[k] for k in
                      ("baseline_hash_gate00", "params", "seeds", "summary", "comparison")},
                     ensure_ascii=False, indent=2))
