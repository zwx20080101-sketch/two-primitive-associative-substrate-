"""Canonical state/config hashing for the sandbox contract (v1.1).

Implements A.6/A.7 of sandbox/contract/v1.1-CONTRACT.md.
No L0 imports: this module only canonicalizes snapshots and parameters.
"""

from __future__ import annotations

import hashlib
import json
import math


def _q(x: float) -> float:
    """Canonical float: round to 1e-6, normalize -0.0, reject non-finite."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("non-finite parameter")
    x = round(x, 6)
    return 0.0 if x == 0 else x


def canonical_state(snapshot: dict) -> dict:
    """Convert state_snapshot() into a JSON-safe canonical structure.

    connections keys are tuples; they must become sorted lists.
    nodes keep all fields, sorted by key, with floats rounded.
    """
    return {
        "clock": _q(snapshot["clock"]),
        "nodes": {
            k: {
                kk: (_q(vv) if isinstance(vv, float) else vv)
                for kk, vv in sorted(v.items())
            }
            for k, v in sorted(snapshot["nodes"].items())
        },
        "connections": [
            [a, b, int(rec["count"]), _q(rec["last_seen"])]
            for (a, b), rec in sorted(snapshot["connections"].items())
        ],
    }


def canonical_json(obj: dict) -> str:
    """Canonical JSON: sorted keys, compact separators, UTF-8 friendly."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def l0_state_hash(snapshot: dict) -> str:
    """Full sha256 of canonical_state(snapshot)."""
    payload = canonical_json(canonical_state(snapshot))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def l0_config_hash(
    inhibition: float,
    hop_decay: float,
    lambda_: float = 0.0,
    code_hash: str = "085be73a06f0694c",
) -> str:
    """Full sha256 of the canonical config payload."""
    payload = {
        "code": f"synapse_net_v3.py@{code_hash}",
        "hop_decay": _q(hop_decay),
        "inhibition": _q(inhibition),
        "lambda": _q(lambda_),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
