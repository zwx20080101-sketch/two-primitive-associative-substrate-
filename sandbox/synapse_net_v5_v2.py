"""v5-v2: honest inverse retrieval from ContextRecord history."""

from __future__ import annotations

from dataclasses import dataclass

from sandbox.synapse_net_v5 import SynapseNetV5, V4Error

ASSEMBLY_THRESHOLD_V2 = 3


@dataclass(frozen=True)
class RetrievalResult:
    retrieved_action: str | None
    jaccard: float
    candidate_records: int
    tie_break_triggered: bool
    selected_anchor: str | None
    selected_context_key: str | None


class SynapseNetV5V2(SynapseNetV5):
    def __init__(self):
        super().__init__(threshold_assembly=ASSEMBLY_THRESHOLD_V2)

    def _context_visual_nodes(self) -> set[str]:
        return set(self.visual_nodes)

    def _expanded_visuals(self, context: frozenset[str]) -> set[str]:
        visuals = {
            node for node in context
            if node in self.visual_nodes
        }
        for node in context:
            assembly = self.assemblies.get(node)
            if assembly is not None:
                visuals.update(assembly.members)
        return visuals

    def retrieve_action(
        self,
        p_node: str,
        actual_visual: set[str],
        current_tick: int,
    ) -> RetrievalResult:
        if p_node not in self.proprio_nodes:
            raise V4Error("BAD_RETRIEVAL_P", p_node)
        if not actual_visual:
            raise ValueError("actual_visual must not be empty")

        candidates = []
        for anchor, records in self.by_anchor.items():
            for record in records.values():
                if record.last_seen >= current_tick:
                    continue
                if p_node not in record.context:
                    continue
                actions = [
                    node
                    for node in record.context
                    if node in self.action_nodes
                ]
                if len(actions) != 1:
                    continue
                record_visuals = self._expanded_visuals(record.context)
                if not record_visuals:
                    continue
                union = actual_visual | record_visuals
                similarity = (
                    len(actual_visual & record_visuals) / len(union)
                    if union else 1.0
                )
                candidates.append({
                    "action": actions[0],
                    "jaccard": similarity,
                    "last_seen": record.last_seen,
                    "count": record.count,
                    "anchor": anchor,
                    "context_key": record.context_key,
                })

        if not candidates:
            return RetrievalResult(
                retrieved_action=None,
                jaccard=0.0,
                candidate_records=0,
                tie_break_triggered=False,
                selected_anchor=None,
                selected_context_key=None,
            )

        best_jaccard = max(candidate["jaccard"] for candidate in candidates)
        best = [
            candidate
            for candidate in candidates
            if candidate["jaccard"] == best_jaccard
        ]
        selected = min(
            best,
            key=lambda candidate: (
                -candidate["last_seen"],
                -candidate["count"],
                candidate["anchor"],
                candidate["context_key"],
            ),
        )
        return RetrievalResult(
            retrieved_action=selected["action"],
            jaccard=round(best_jaccard, 12),
            candidate_records=len(candidates),
            tie_break_triggered=len(best) > 1,
            selected_anchor=selected["anchor"],
            selected_context_key=selected["context_key"],
        )

