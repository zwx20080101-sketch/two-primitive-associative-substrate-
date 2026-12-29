"""Common event-only module shell."""

from __future__ import annotations

from abc import ABC, abstractmethod

from sandbox.event_bus import BrainHalt, Event, EventBus
from sandbox.l0_handle import L0Handle


class BrainModule(ABC):
    module_id = ""
    processing_delay = 0.0
    subscriptions: frozenset[str] = frozenset()

    def __init__(self):
        self.bus: EventBus | None = None
        self.l0_handle = L0Handle()
        self.last_received_timestamp = -1.0
        self.last_emitted_timestamp = 0.0

    def bind(self, bus: EventBus) -> None:
        self.bus = bus
        bus.subscribe(self.module_id, set(self.subscriptions))

    def receive(self, event: Event) -> None:
        if self.bus is None:
            raise BrainHalt("MODULE_NOT_BOUND", self.module_id)
        if event.topic not in self.subscriptions:
            raise BrainHalt(
                "SUBSCRIPTION_VIOLATION",
                f"{self.module_id} received {event.topic}",
            )
        if event.timestamp < self.last_received_timestamp:
            raise BrainHalt(
                "TEMPORAL_VIOLATION",
                f"{self.module_id} clock moved backward",
            )
        self.last_received_timestamp = event.timestamp
        self.handle_event(event)

    def emit(
        self,
        topic: str,
        payload: dict,
        *,
        delay: float | None = None,
        priority=None,
        target_module: str | None = None,
        caused_by: Event | None = None,
    ) -> Event:
        if self.bus is None:
            raise BrainHalt("MODULE_NOT_BOUND", self.module_id)
        kwargs = {
            "delay": self.processing_delay if delay is None else delay,
            "target_module": target_module,
            "caused_by": caused_by,
        }
        if priority is not None:
            kwargs["priority"] = priority
        event = self.bus.emit(
            self.module_id,
            topic,
            payload,
            **kwargs,
        )
        self.last_emitted_timestamp = event.timestamp
        return event

    @abstractmethod
    def handle_event(self, event: Event) -> None:
        raise NotImplementedError


class EventRecorder:
    """Test/auditing helper for emitted topics."""

    def __init__(self):
        self.emitted: list[tuple[str, dict]] = []

    def record(self, topic: str, payload: dict) -> None:
        self.emitted.append((topic, dict(payload)))

