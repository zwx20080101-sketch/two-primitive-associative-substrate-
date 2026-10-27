"""Gate 0.0: build the 64-node chain, compute baseline and config hashes."""

from __future__ import annotations

from sandbox.canonical import l0_config_hash, l0_state_hash
from sandbox.l0_handle import L0Handle
from sandbox.startup_guard import verify_vendor

NODES = 64
HOP_DECAY = 0.9
TAU_L4 = 0.5


def build_chain(handle: L0Handle, n: int = NODES) -> None:
    """63 learns, t = -63..-1; the clock stays at 0.0."""
    for i in range(n - 1):
        t = -((n - 1) - i)
        handle.learn([f"N{i}", f"N{i+1}"], t=t)


def support_set(acts: dict, tau: float = TAU_L4) -> list[str]:
    return sorted(k for k, v in acts.items() if v > tau)


def edge_strengths(snapshot: dict) -> dict:
    adj: dict[str, list[int]] = {}
    for (a, b), rec in snapshot["connections"].items():
        adj.setdefault(a, []).append(rec["count"])
        adj.setdefault(b, []).append(rec["count"])
    out = {}
    for (a, b), rec in snapshot["connections"].items():
        out[(a, b)] = rec["count"] / max(adj[a])
    return out


def build_gate0() -> dict:
    code_full = verify_vendor()
    handle = L0Handle(time_decay_lambda=0.0, inhibition=0.0)
    build_chain(handle)

    snapshot = handle.state_snapshot()
    baseline = l0_state_hash(snapshot)
    acts = handle.activate("N0", hop_decay=HOP_DECAY)
    config = l0_config_hash(
        handle.get_inhibition(), HOP_DECAY, 0.0, code_hash=code_full[:16]
    )

    return {
        "code_hash_full": code_full,
        "clock": handle.get_clock(),
        "node_count": len(snapshot["nodes"]),
        "edge_count": len(snapshot["connections"]),
        "baseline_hash": baseline,
        "config_hash": config,
        "support": support_set(acts),
        "support_size": len(support_set(acts)),
        "acts_n0_n7": {f"N{i}": acts.get(f"N{i}") for i in range(8)},
    }
