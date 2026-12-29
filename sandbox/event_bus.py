"""Deterministic discrete-event bus for the S1 multi-brain skeleton."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class BrainHalt(RuntimeError):
    def __init__(self, code: str, message: str = ""):
        self.code = code
        super().__init__(f"{code}: {message}" if message else code)


class Priority(IntEnum):
    HIGH = 0
    NORMAL = 1
    LOW = 2


@dataclass(frozen=True)
class Event:
    timestamp: float
    priority: Priority
    source_module: str
    target_module: str | None
    topic: str
    payload: dict[str, Any] = field(default_factory=dict)
    event_seq: int = 0


@dataclass(frozen=True)
class TraceRecord:
    timestamp: float
    priority: int
    source_module: str
    target_module: str | None
    topic: str
    payload_summary: str
    event_seq: int


class EventBus:
    """Deterministic event scheduler with logical-time-only delays."""

    ALLOWED_DIRECT_LINES = {
        ("Hippocampus", "Spine", "hippocampus.danger_signal"),
        ("Retina", "Spine", "retina.flash_signal"),
        ("Spine", "Glia", "spine.overload_signal"),
        ("Spine", "World", "spine.action_command"),
        ("World", "Spine", "world.hunger_request"),
    }
    MAX_MODULES = {
        "Retina",
        "Spine",
        "Glia",
        "Hippocampus",
        "Workspace",
        "World",
        "ShadowAgent",
    }

    def __init__(
        self,
        max_simulation_time: float = 1000.0,
        max_events: int = 100_000,
        max_queue_backlog: int = 1000,
    ):
        self.max_simulation_time = float(max_simulation_time)
        self.max_events = int(max_events)
        self.max_queue_backlog_limit = int(max_queue_backlog)
        self.current_simulation_time = 0.0
        self._queue: list[tuple[float, int, str, int, Event]] = []
        self._event_seq = 0
        self._modules: dict[str, Any] = {}
        self._subscriptions: dict[str, set[str]] = {}
        self._local_clocks: dict[str, float] = {}
        self._last_received: dict[str, float] = {}
        self.world_ticks_seeded = 0
        self.world_ticks_processed = 0
        self.done_counts: dict[str, int] = {}
        self.topic_counts: dict[str, int] = {}
        self.max_queue_backlog = 0
        self.empty_queue_exits = 0
        self.no_progress_cycles = 0
        self.fallback_trigger_count = 0
        self.dispatched_count = 0
        self.trace: list[TraceRecord] = []

    @property
    def event_count(self) -> int:
        return self._event_seq

    def register(self, module: Any) -> None:
        module_id = module.module_id
        if module_id not in self.MAX_MODULES:
            raise BrainHalt(
                "MODULE_BOUNDARY_VIOLATION",
                f"unregistered module {module_id!r}",
            )
        if module_id in self._modules:
            raise BrainHalt("DUPLICATE_MODULE", module_id)
        self._modules[module_id] = module
        self._subscriptions[module_id] = set()
        self._local_clocks[module_id] = 0.0
        self._last_received[module_id] = -1.0
        self.done_counts[module_id] = 0
        module.bind(self)

    def subscribe(self, module_id: str, topics: set[str]) -> None:
        if module_id not in self._modules:
            raise BrainHalt("UNKNOWN_MODULE", module_id)
        self._subscriptions[module_id].update(topics)

    def local_clock(self, module_id: str) -> float:
        return self._local_clocks[module_id]

    def _push(self, event: Event) -> None:
        sort_target = event.target_module or ""
        heapq.heappush(
            self._queue,
            (
                event.timestamp,
                int(event.priority),
                sort_target,
                event.event_seq,
                event,
            ),
        )
        if len(self._queue) > self.max_queue_backlog_limit:
            raise BrainHalt(
                "MAX_EVENT_BACKLOG",
                f"{len(self._queue)} > {self.max_queue_backlog_limit}",
            )
        self.max_queue_backlog = max(self.max_queue_backlog, len(self._queue))

    def emit(
        self,
        source_module: str,
        topic: str,
        payload: dict[str, Any],
        *,
        delay: float | None = None,
        priority: Priority = Priority.NORMAL,
        target_module: str | None = None,
        caused_by: Event | None = None,
    ) -> Event:
        if source_module not in self._modules:
            raise BrainHalt("UNKNOWN_MODULE", source_module)
        if target_module is not None:
            direct = (source_module, target_module, topic)
            if direct not in self.ALLOWED_DIRECT_LINES:
                raise BrainHalt(
                    "DIRECT_LINE_VIOLATION",
                    f"{direct!r}",
                )
            if target_module not in self._subscriptions:
                raise BrainHalt("UNKNOWN_MODULE", target_module)
            if topic not in self._subscriptions[target_module]:
                raise BrainHalt(
                    "SUBSCRIPTION_VIOLATION",
                    f"{target_module} not subscribed to {topic}",
                )
        effective_delay = (
            self._modules[source_module].processing_delay
            if delay is None else float(delay)
        )
        timestamp = max(
            self._local_clocks[source_module],
            self.current_simulation_time,
        ) + effective_delay
        if caused_by is not None and timestamp < caused_by.timestamp:
            raise BrainHalt(
                "CAUSAL_VIOLATION",
                f"{timestamp} < {caused_by.timestamp}",
            )
        self._local_clocks[source_module] = max(
            self._local_clocks[source_module],
            timestamp,
        )
        self._event_seq += 1
        event = Event(
            timestamp=timestamp,
            priority=priority,
            source_module=source_module,
            target_module=target_module,
            topic=topic,
            payload=dict(payload),
            event_seq=self._event_seq,
        )
        self._push(event)
        return event

    def inject_world_tick(self, payload: dict[str, Any]) -> Event:
        self._event_seq += 1
        timestamp = max(
            self.world_ticks_seeded * 0.05,
            self.current_simulation_time,
        ) + 0.05
        event = Event(
            timestamp=timestamp,
            priority=Priority.NORMAL,
            source_module="World",
            target_module=None,
            topic="world.tick",
            payload=dict(payload),
            event_seq=self._event_seq,
        )
        self.world_ticks_seeded += 1
        self._push(event)
        return event

    def _subscribers(self, event: Event) -> list[str]:
        if event.target_module is not None:
            return [event.target_module]
        return sorted(
            module_id
            for module_id, topics in self._subscriptions.items()
            if event.topic in topics
        )

    def _record_trace(self, event: Event) -> None:
        self.trace.append(TraceRecord(
            timestamp=event.timestamp,
            priority=int(event.priority),
            source_module=event.source_module,
            target_module=event.target_module,
            topic=event.topic,
            payload_summary=str(sorted(event.payload.keys())),
            event_seq=event.event_seq,
        ))

    def dispatch_one(self) -> Event:
        if not self._queue:
            self.empty_queue_exits += 1
            raise BrainHalt("DEADLOCK_DETECTED", "event queue empty")
        event = heapq.heappop(self._queue)[-1]
        if event.timestamp > self.max_simulation_time:
            self.fallback_trigger_count += 1
            raise BrainHalt(
                "DEADLOCK_DETECTED",
                f"logical time {event.timestamp} > {self.max_simulation_time}",
            )
        self.dispatched_count += 1
        if self.dispatched_count > self.max_events:
            self.fallback_trigger_count += 1
            raise BrainHalt("DEADLOCK_DETECTED", "event explosion")
        if event.timestamp < self.current_simulation_time:
            raise BrainHalt("TEMPORAL_VIOLATION", "queue order moved backward")
        self.current_simulation_time = event.timestamp
        self._record_trace(event)
        self.topic_counts[event.topic] = (
            self.topic_counts.get(event.topic, 0) + 1
        )
        if event.topic == "world.tick":
            self.world_ticks_processed += 1
        subscribers = self._subscribers(event)
        if not subscribers:
            return event
        for module_id in subscribers:
            if event.timestamp < self._last_received[module_id]:
                raise BrainHalt(
                    "TEMPORAL_VIOLATION",
                    f"{module_id} received {event.timestamp} after "
                    f"{self._last_received[module_id]}",
                )
            self._last_received[module_id] = event.timestamp
            self.done_counts[module_id] += 1
            self._modules[module_id].receive(event)
        return event

    def run_until_idle(
        self,
        target_world_ticks: int,
        max_simulation_time: float | None = None,
    ) -> dict:
        if max_simulation_time is not None:
            self.max_simulation_time = float(max_simulation_time)
        if not self._queue and self.world_ticks_seeded == 0:
            self.empty_queue_exits += 1
            raise BrainHalt(
                "DEADLOCK_DETECTED",
                "no initial world.tick injection",
            )
        while self._queue:
            before = (self._event_seq, len(self._queue))
            self.dispatch_one()
            after = (self._event_seq, len(self._queue))
            if after == before:
                self.no_progress_cycles += 1
            if (
                self.world_ticks_processed >= target_world_ticks
                and not self._queue
            ):
                break
        if self.world_ticks_processed < target_world_ticks:
            self.empty_queue_exits += 1
            raise BrainHalt(
                "DEADLOCK_DETECTED",
                f"processed {self.world_ticks_processed}/"
                f"{target_world_ticks} world ticks",
            )
        return self.metrics()

    def metrics(self) -> dict:
        return {
            "events": self.event_count,
            "world_ticks_seeded": self.world_ticks_seeded,
            "world_ticks_processed": self.world_ticks_processed,
            "done_counts": dict(self.done_counts),
            "topic_counts": dict(sorted(self.topic_counts.items())),
            "max_queue_backlog": self.max_queue_backlog,
            "empty_queue_exits": self.empty_queue_exits,
            "no_progress_cycles": self.no_progress_cycles,
            "fallback_trigger_count": self.fallback_trigger_count,
            "current_simulation_time": self.current_simulation_time,
        }

