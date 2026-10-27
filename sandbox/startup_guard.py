"""Startup guard: the vendored v3 file must match the pinned full sha256."""

from __future__ import annotations

import hashlib
from pathlib import Path

from sandbox.l0_handle import HaltError

CODE_HASH_FULL = "085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f"
VENDOR_PATH = Path(__file__).resolve().parent / "vendor" / "synapse_net_v3.py"


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_vendor(path: str | Path | None = None,
                  expected: str = CODE_HASH_FULL) -> str:
    p = Path(path) if path is not None else VENDOR_PATH
    actual = file_sha256(p)
    if actual != expected:
        raise HaltError(
            "CODE_HASH_MISMATCH",
            f"expected={expected} actual={actual}",
        )
    return actual
