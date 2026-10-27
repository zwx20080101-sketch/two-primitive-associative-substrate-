"""L0Handle: the only sandbox-side gateway to the vendored v3 substrate.

Owns the single V3 instance and does not expose a bare reference to it.
Only L4 may change inhibition, via set_inhibition(owner="L4", g=...).
"""

from __future__ import annotations

import math

from sandbox.vendor.synapse_net_v3 import SynapseNet


class HaltError(RuntimeError):
    """HALT with a machine-readable reason code."""

    def __init__(self, code: str, message: str = ""):
        self.code = code
        super().__init__(f"{code}: {message}" if message else code)


class L0Handle:
    """Gateway around one V3 instance.

    The V3 instance is constructed here, not injected from outside:
    if callers held the bare net they could bypass set_inhibition.
    """

    def __init__(self, time_decay_lambda: float = 0.0,
                 inhibition: float = 0.0):
        if float(inhibition) != 0.0:
            raise ValueError(
                "Gate 0.0 constructs with inhibition=0.0; "
                "use set_inhibition('L4', g) afterwards"
            )
        self.__net = SynapseNet(
            time_decay_lambda=float(time_decay_lambda),
            inhibition=0.0,
        )

    # ---------------------------- L0 API ----------------------------
    def learn(self, event: list[str], t: float | None = None) -> None:
        self.__net.learn(event, t=t)

    def activate(self, start, hop_decay: float = 0.9) -> dict:
        return self.__net.activate(start, hop_decay=hop_decay)

    def state_snapshot(self) -> dict:
        return self.__net.state_snapshot()

    def get_clock(self) -> float:
        """Read-only access for the scheduler assertion l0_tick > clock."""
        return self.__net._clock

    def get_inhibition(self) -> float:
        """Read-only access for audit/tests; not a write path."""
        return self.__net.inhibition

    # --------------------- L4-only mutation -------------------------
    def set_inhibition(self, owner: str, g: float) -> float:
        if owner != "L4":
            raise HaltError("ILLEGAL_INHIBITION_WRITE", f"owner={owner!r}")
        g = float(g)
        if not math.isfinite(g):
            raise ValueError("non-finite parameter")
        g = round(g, 6)
        if g == 0:
            g = 0.0
        self.__net.inhibition = g
        return g
