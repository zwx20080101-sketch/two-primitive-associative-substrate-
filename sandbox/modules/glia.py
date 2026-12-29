"""Glia: bounded automatic parameters plus decaying workspace bias."""

import math

from sandbox.event_bus import BrainHalt, Event
from sandbox.modules.base import BrainModule


class Glia(BrainModule):
    module_id = "Glia"
    processing_delay = 0.5
    subscriptions = frozenset({
        "spine.activation",
        "spine.overload_signal",
        "workspace.modulation_request",
    })
    BOUNDS = {
        "rate_t": (0.1, 0.8),
        "weight_scale": (0.5, 2.0),
    }

    def __init__(
        self,
        emit_spine_activity: bool = True,
        fixed_parameters: dict | None = None,
    ):
        super().__init__()
        self.emit_spine_activity = bool(emit_spine_activity)
        self.fixed_parameters = (
            dict(fixed_parameters) if fixed_parameters is not None else None
        )
        automatic = {
            "rate_t": 0.5,
            "weight_scale": 1.0,
            "prune_ratio": 0.0,
        }
        if self.fixed_parameters is not None:
            for name, value in self.fixed_parameters.items():
                if name not in self.BOUNDS:
                    raise BrainHalt("GLIA_PARAMETER_OUT_OF_RANGE", name)
                automatic[name] = self._clamp(name, float(value))
        self.auto_parameters = {
            **automatic,
        }
        self.workspace_bias = {
            "rate_t": 0.0,
            "weight_scale": 0.0,
            "prune_ratio": 0.0,
        }
        self.parameters = dict(self.auto_parameters)
        self._bias_started_at: float | None = None
        self._bias_expires_at: float | None = None
        self._bias_decay_tau = 2.0
        self.parameter_history: list[dict] = []

    def _clamp(self, name: str, value: float) -> float:
        if name not in self.BOUNDS:
            raise BrainHalt("GLIA_PARAMETER_OUT_OF_RANGE", name)
        low, high = self.BOUNDS[name]
        return min(high, max(low, value))

    def validate_parameter(self, name: str, value: float) -> float:
        if name not in self.BOUNDS:
            raise BrainHalt("GLIA_PARAMETER_OUT_OF_RANGE", name)
        low, high = self.BOUNDS[name]
        if value < low - 1e-12 or value > high + 1e-12:
            raise BrainHalt(
                "GLIA_PARAMETER_OUT_OF_RANGE",
                f"{name}={value}",
            )
        return min(high, max(low, value))

    def _bias_at(self, timestamp: float) -> dict[str, float]:
        if self._bias_expires_at is None:
            return dict(self.workspace_bias)
        if timestamp <= self._bias_expires_at:
            return dict(self.workspace_bias)
        elapsed = timestamp - self._bias_expires_at
        factor = math.exp(-elapsed / self._bias_decay_tau)
        return {
            name: value * factor
            for name, value in self.workspace_bias.items()
        }

    def _advance_state(self, timestamp: float) -> None:
        self.workspace_bias = self._bias_at(timestamp)
        self.parameters = {
            name: self._clamp(
                name,
                self.auto_parameters[name] + self.workspace_bias[name],
            )
            if name in self.BOUNDS
            else self.auto_parameters[name]
            for name in self.auto_parameters
        }

    def _record_parameter_state(self, tick, timestamp: float) -> None:
        self.parameter_history.append({
            "tick": tick,
            "timestamp": timestamp,
            "parameters": dict(self.parameters),
            "auto_parameters": dict(self.auto_parameters),
            "workspace_bias": dict(self.workspace_bias),
            "bias_expires_at": self._bias_expires_at,
            "decay_tau": self._bias_decay_tau,
        })

    def _apply_workspace_request(self, event: Event) -> None:
        target = event.payload.get("target_params", [])
        if "prune_ratio" in target:
            raise BrainHalt("WORKSPACE_PRUNE_FORBIDDEN")
        timestamp = float(event.timestamp)
        self._advance_state(timestamp)

        duration = float(event.payload.get("duration", 5.0))
        decay_tau = float(event.payload.get("decay_tau", 2.0))
        if not math.isfinite(duration) or duration <= 0:
            raise BrainHalt("GLIA_PARAMETER_OUT_OF_RANGE", "duration")
        if not math.isfinite(decay_tau) or decay_tau <= 0:
            raise BrainHalt("GLIA_PARAMETER_OUT_OF_RANGE", "decay_tau")

        deltas = event.payload.get("delta", {})
        next_bias = dict(self.workspace_bias)
        for name in target:
            if name not in self.BOUNDS:
                raise BrainHalt("GLIA_PARAMETER_OUT_OF_RANGE", name)
            delta = float(deltas.get(name, 0.0))
            if not math.isfinite(delta):
                raise BrainHalt("GLIA_PARAMETER_OUT_OF_RANGE", name)
            next_bias[name] = delta

        self.workspace_bias = next_bias
        self._bias_started_at = timestamp
        self._bias_expires_at = timestamp + duration
        self._bias_decay_tau = decay_tau
        self._advance_state(timestamp)

    def handle_event(self, event: Event) -> None:
        if event.topic == "workspace.modulation_request":
            if self.fixed_parameters is not None:
                self._record_parameter_state(
                    event.payload.get("tick"),
                    float(event.timestamp),
                )
                return
            self._apply_workspace_request(event)
            self.emit(
                "glia.modulation",
                {
                    "tick": event.payload.get("tick"),
                    "parameters": dict(self.parameters),
                    "auto_parameters": dict(self.auto_parameters),
                    "workspace_bias": dict(self.workspace_bias),
                    "bias_expires_at": self._bias_expires_at,
                    "duration": event.payload.get("duration", 5.0),
                    "decay_tau": self._bias_decay_tau,
                    "reason": "WORKSPACE_REQUEST",
                    "timestamp": event.timestamp,
                },
                caused_by=event,
            )
        elif event.topic == "spine.overload_signal":
            self._advance_state(float(event.timestamp))
            self.emit(
                "glia.modulation",
                {
                    "tick": event.payload.get("tick"),
                    "parameters": dict(self.parameters),
                    "auto_parameters": dict(self.auto_parameters),
                    "workspace_bias": dict(self.workspace_bias),
                    "bias_expires_at": self._bias_expires_at,
                    "decay_tau": self._bias_decay_tau,
                    "reason": "OVERLOAD",
                    "timestamp": event.timestamp,
                },
                caused_by=event,
            )
        else:
            self._advance_state(float(event.timestamp))
            if self.emit_spine_activity:
                self.emit(
                    "glia.modulation",
                    {
                        "tick": event.payload.get("tick"),
                        "parameters": dict(self.parameters),
                        "auto_parameters": dict(self.auto_parameters),
                        "workspace_bias": dict(self.workspace_bias),
                        "bias_expires_at": self._bias_expires_at,
                        "decay_tau": self._bias_decay_tau,
                        "reason": "SPINE_ACTIVITY",
                        "timestamp": event.timestamp,
                    },
                    caused_by=event,
                )
        self._record_parameter_state(
            event.payload.get("tick"),
            float(event.timestamp),
        )

