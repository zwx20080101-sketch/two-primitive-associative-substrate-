"""Workspace skeleton: interpret macro signals, never generate sensations."""

from __future__ import annotations

from sandbox.event_bus import BrainHalt, Event
from sandbox.modules.base import BrainModule
from sandbox.operators.surprise import predictive, retrieval


class Workspace(BrainModule):
    module_id = "Workspace"
    processing_delay = 0.01
    MODULATION_REFRACTORY = 1.0
    subscriptions = frozenset({
        "retina.output",
        "proprio.output",
        "hippocampus.context",
        "glia.modulation",
    })

    def __init__(
        self,
        surprise_operator: str = "predictive",
        send_modulation_requests: bool = True,
    ):
        super().__init__()
        if surprise_operator not in {"predictive", "retrieval"}:
            raise ValueError(surprise_operator)
        self.surprise_operator = surprise_operator
        self.send_modulation_requests = bool(send_modulation_requests)
        self.actual_cache: dict[int, set[str]] = {}
        self.proprio_cache: dict[int, dict] = {}
        self.logs: list[dict] = []
        self.warnings: CounterLike = CounterLike()
        self.surprise_streak = 0
        self.fused_until_tick = -1
        self.dt_samples: list[float] = []
        self.situation_counts: CounterLike = CounterLike()
        self.last_modulation_time = 0.0
        self.modulation_request_count = 0
        self.modulation_suppressed_count = 0

    def handle_event(self, event: Event) -> None:
        tick = event.payload.get("tick")
        if event.topic == "retina.output":
            self.actual_cache[tick] = set(event.payload.get("edges", ()))
            return
        if event.topic == "proprio.output":
            self.proprio_cache[tick] = dict(event.payload)
            return
        if event.topic == "glia.modulation":
            return
        if event.topic != "hippocampus.context":
            raise BrainHalt("WORKSPACE_INPUT_VIOLATION", event.topic)

        actual = set(event.payload.get("actual_edges", ()))
        if self.surprise_operator == "predictive":
            reference_timestamp = event.payload.get("predicted_timestamp")
            result = predictive(
                actual,
                set(event.payload.get("predicted_edges", ())),
            )
        else:
            retrieved = event.payload.get("retrieved_edges")
            reference_timestamp = event.payload.get("retrieved_timestamp")
            result = retrieval(
                actual,
                set(retrieved) if retrieved is not None else None,
            )

        stale = False
        dt = None
        if reference_timestamp is not None:
            actual_timestamp = float(
                event.payload.get("actual_timestamp", event.timestamp)
            )
            dt = abs(actual_timestamp - float(reference_timestamp))
            self.dt_samples.append(dt)
            if dt > 0.2 + 1e-12:
                stale = True
                self.warnings.increment("STALE_PREDICTION")

        if stale:
            situation = "ROUTINE"
            broadcast = False
            result = type(result)(
                surprise_value=0.0,
                diff=set(),
                focus_node=None,
                reason="STALE_PREDICTION",
            )
            self.surprise_streak = 0
        elif tick <= self.fused_until_tick:
            situation = "FUSED"
            broadcast = False
        elif result.surprise_value > 0.5:
            situation = "SURPRISED"
            broadcast = True
            self.surprise_streak += 1
            if self.surprise_streak >= 20:
                self.fused_until_tick = tick + 10
                self.surprise_streak = 0
                self.warnings.increment("WORKSPACE_FUSED_WARNING")
        else:
            situation = "ROUTINE"
            broadcast = False
            self.surprise_streak = 0

        evidence_nodes = (
            sorted(result.diff)
            if result.diff else sorted(actual)[:2]
        )
        evidence = [
            (node, 1.0)
            for node in evidence_nodes
        ]
        self.validate_evidence(situation, evidence)
        self.situation_counts.increment(situation)

        narrative = {
            "ROUTINE": "observed regular input",
            "SURPRISED": "observed an unexpected input",
            "FUSED": "workspace is fused",
            "IDLE": "idle",
        }[situation]
        modulation_requested = False
        modulation_suppressed = False
        if situation == "SURPRISED" and self.send_modulation_requests:
            if (
                event.timestamp - self.last_modulation_time
                >= self.MODULATION_REFRACTORY - 1e-12
            ):
                modulation_requested = True
                self.last_modulation_time = event.timestamp
                self.modulation_request_count += 1
            else:
                modulation_suppressed = True
                self.modulation_suppressed_count += 1
        log = {
            "tick": tick,
            "timestamp": event.timestamp,
            "situation": situation,
            "evidence": evidence,
            "focus_node": result.focus_node,
            "reason": result.reason,
            "surprise_value": result.surprise_value,
            "narrative": narrative,
            "confidence": 1.0 - result.surprise_value,
            "broadcast": broadcast,
            "dt": dt,
            "stale_prediction": stale,
            "modulation_requested": modulation_requested,
            "modulation_suppressed": modulation_suppressed,
        }
        self.logs.append(log)
        self.emit("workspace.log", log, caused_by=event)
        if modulation_requested:
            self.emit(
                "workspace.modulation_request",
                {
                    "tick": tick,
                    "target_params": ["rate_t", "weight_scale"],
                    "delta": {
                        "rate_t": -0.1,
                        "weight_scale": 1.2,
                    },
                    "duration": 5.0,
                    "decay_tau": 2.0,
                    "reason": "SURPRISED",
                },
                caused_by=event,
            )

    def validate_evidence(
        self,
        situation: str,
        evidence: list[tuple[str, float]],
    ) -> list[str]:
        warnings = []
        if not evidence:
            self.warnings.increment("EMPTY_EVIDENCE")
            warnings.append("EMPTY_EVIDENCE")
        if situation == "SURPRISED" and not any(
            node.startswith("v:") for node, _ in evidence
        ):
            self.warnings.increment("INTERPRETATION_DRIFT")
            warnings.append("INTERPRETATION_DRIFT")
        return warnings

    def check_structured_drift(self, log: dict) -> bool:
        return "INTERPRETATION_DRIFT" in self.validate_evidence(
            log["situation"],
            log["evidence"],
        )


class CounterLike:
    def __init__(self):
        self._counts: dict[str, int] = {}

    def increment(self, key: str) -> None:
        self._counts[key] = self._counts.get(key, 0) + 1

    def as_dict(self) -> dict[str, int]:
        return dict(self._counts)

