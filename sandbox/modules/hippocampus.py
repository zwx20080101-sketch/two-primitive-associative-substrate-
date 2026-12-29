"""Hippocampus: exact-position ContextRecord history and simple retrieval."""

from dataclasses import dataclass
from sandbox.event_bus import Event
from sandbox.modules.base import BrainModule


@dataclass(frozen=True)
class ContextRecord:
    timestamp: float
    tick: int
    position: tuple[int, int] | None
    action: str | None
    edges: tuple[str, ...]


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


class Hippocampus(BrainModule):
    module_id = "Hippocampus"
    processing_delay = 0.1
    BASE_RETRIEVAL_SIMILARITY_THRESHOLD = 0.5
    subscriptions = frozenset({"spine.activation"})

    def __init__(
        self,
        chemical_operators: bool = False,
        input_source: str | None = None,
        use_rate_threshold: bool | None = None,
        collision_danger_enabled: bool = False,
    ):
        super().__init__()
        self.chemical_operators = bool(chemical_operators)
        self.input_source = input_source or (
            "spine_topk" if self.chemical_operators else "retina"
        )
        if self.input_source not in {"retina", "spine_topk"}:
            raise ValueError(self.input_source)
        self.use_rate_threshold = (
            self.chemical_operators
            if use_rate_threshold is None
            else bool(use_rate_threshold)
        )
        self.collision_danger_enabled = bool(collision_danger_enabled)
        self.last_visual_danger_tick = -999
        self.visual_danger_refractory_ticks = 5
        self.records: list[ContextRecord] = []
        self.retrieval_history: list[dict] = []
        self.danger_emissions: list[dict] = []

    @classmethod
    def retrieval_threshold(cls, rate_t: float) -> float:
        """Jaccard similarity threshold: lower rate_t means a looser match."""
        delta = 0.5 - float(rate_t)
        return cls.BASE_RETRIEVAL_SIMILARITY_THRESHOLD - delta * 0.5

    def handle_event(self, event: Event) -> None:
        if event.payload.get("reason"):
            return
        source_edges = (
            event.payload.get("modulated_edges", ())
            if self.input_source == "spine_topk"
            else event.payload.get("actual_edges", ())
        )
        actual = tuple(sorted(source_edges))
        actual_timestamp = float(
            event.payload.get("observation_time", event.timestamp)
        )
        position_raw = event.payload.get("position")
        position = tuple(position_raw) if position_raw is not None else None
        previous_record = self.records[-1] if self.records else None
        predicted = previous_record.edges if previous_record else actual
        predicted_timestamp = (
            previous_record.timestamp if previous_record else event.timestamp
        )
        candidates = [
            record for record in self.records
            if record.position == position
        ]
        rate_t = float(event.payload.get("glia_rate_t", 0.5))
        threshold = (
            self.retrieval_threshold(rate_t)
            if self.use_rate_threshold
            else None
        )
        best_similarity = None
        if candidates:
            scored = [
                (_jaccard(set(actual), set(record.edges)), record)
                for record in candidates
            ]
            best_similarity, best_record = max(
                scored,
                key=lambda item: (
                    item[0],
                    item[1].timestamp,
                    -len(item[1].edges),
                ),
            )
            if threshold is None or best_similarity >= threshold:
                retrieved = best_record.edges
                retrieved_timestamp = best_record.timestamp
            else:
                retrieved = None
                retrieved_timestamp = None
        else:
            retrieved = None
            retrieved_timestamp = None
        tick = event.payload.get("tick")
        record = ContextRecord(
            timestamp=actual_timestamp,
            tick=int(tick),
            position=position,
            action=event.payload.get("action"),
            edges=actual,
        )
        self.records.append(record)
        self.retrieval_history.append({
            "tick": tick,
            "rate_t": rate_t,
            "threshold": threshold,
            "best_similarity": best_similarity,
            "accepted": retrieved is not None,
            "collision": bool(event.payload.get("collision")),
            "danger_emitted": False,
            "danger_reason": None,
        })
        visual_distance = (
            1.0 if best_similarity is None else 1.0 - best_similarity
        )
        danger = None
        danger_reason = None
        if (
            visual_distance > (threshold if threshold is not None else 0.5)
            and int(tick) - self.last_visual_danger_tick >= (
                self.visual_danger_refractory_ticks
            )
        ):
            danger = (
                actual[0]
                if actual
                else "v:V_EDGE_VIRTUAL_DANGER"
            )
            danger_reason = "VISUAL_DIFFERENCE"
            self.last_visual_danger_tick = int(tick)
        if danger is not None:
            danger_position = (
                previous_record.position
                if previous_record is not None
                else position
            )
            danger_event = self.emit_danger(
                danger,
                tick,
                event,
                record=previous_record or record,
                reason=danger_reason,
                danger_position=danger_position,
                best_similarity=best_similarity,
                visual_distance=visual_distance,
                threshold=threshold,
                actual_edges=actual,
            )
            self.danger_emissions.append({
                **danger_event.payload,
                "emitted_timestamp": danger_event.timestamp,
            })
            self.retrieval_history[-1]["danger_emitted"] = True
            self.retrieval_history[-1]["danger_reason"] = danger_reason
        self.emit(
            "hippocampus.surprise",
            {
                "tick": tick,
                "timestamp": event.timestamp,
                "best_similarity": best_similarity,
                "visual_distance": visual_distance,
                "retrieval_threshold": threshold,
                "collision": bool(event.payload.get("collision")),
            },
            delay=0.0,
            caused_by=event,
        )
        self.emit(
            "hippocampus.context",
            {
                "tick": tick,
                "actual_edges": list(actual),
                "predicted_edges": list(predicted),
                "predicted_timestamp": predicted_timestamp,
                "retrieved_edges": (
                    list(retrieved) if retrieved is not None else None
                ),
                "retrieved_timestamp": retrieved_timestamp,
                "retrieval_threshold": threshold,
                "retrieval_similarity": best_similarity,
                "glia_rate_t": rate_t,
                "position": position_raw,
                "actual_timestamp": actual_timestamp,
                "timestamp": event.timestamp,
            },
            caused_by=event,
        )

    def emit_danger(
        self,
        dangerous_node: str,
        tick: int,
        caused_by: Event,
        *,
        record: ContextRecord,
        reason: str | None,
        danger_position: tuple[int, int] | None,
        best_similarity: float | None,
        visual_distance: float,
        threshold: float | None,
        actual_edges: tuple[str, ...],
    ) -> Event:
        # This coordinate is the Agent position stored in the historical
        # ContextRecord, not the location of a physical external hazard.
        coordinate = (
            list(danger_position)
            if danger_position is not None
            else [0, 0]
        )
        return self.emit(
            "hippocampus.danger_signal",
            {
                "tick": tick,
                "danger_node": dangerous_node,
                "coordinate": coordinate,
                "coordinate_source": "ContextRecord.position",
                "context_tick": record.tick,
                "trigger_reason": reason,
                "best_similarity": best_similarity,
                "visual_distance": visual_distance,
                "retrieval_threshold": threshold,
                "retinal_edges": list(actual_edges),
                "confidence": 1.0,
                "suggested_action": "FREEZE",
            },
            priority=0,
            target_module="Spine",
            caused_by=caused_by,
        )

