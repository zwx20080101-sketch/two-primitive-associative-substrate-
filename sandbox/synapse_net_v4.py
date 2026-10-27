"""L0-EXT v4 input gating plus sparse context records.

This sandbox file never modifies or replaces the vendored v3 substrate.
L0-base delegates its binary graph and max activation to v3.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from sandbox.l1_world import ACTIONS, all_nodes
from sandbox.vendor.synapse_net_v3 import SynapseNet as SynapseNetV3

MIN_EVENT = 3
MAX_EVENT = 12
K_GATE = 12
MIN_CONTEXT = 1
MAX_CONTEXT_RECORDS = 12_000
CONTEXT_SEPARATOR = "\x1f"

COORD_VISUAL_RE = re.compile(
    r"^v:V_(AGENT|TRAIL|CELL_ON|CELL_OFF)_(\d+)_(\d+)$"
)


class V4Error(RuntimeError):
    def __init__(self, code: str, message: str = ""):
        self.code = code
        super().__init__(f"{code}: {message}" if message else code)


@dataclass(frozen=True)
class ContextRecord:
    anchor: str
    context: frozenset[str]
    context_key: str
    count: int
    last_seen: float


@dataclass(frozen=True)
class GateResult:
    tick: int
    raw_count: int
    g1_nodes: tuple[str, ...]
    g2_nodes: tuple[str, ...]
    skipped: bool
    g1_removed: int
    g2_suppressed: int
    tiebreak_triggered: bool
    tiebreak_suppressed: int
    candidate_pairs: int
    rf_allowed_pairs: int
    rf_rejected_pairs: int
    rf_asymmetric_rejected_pairs: int
    crossmodal_rejected_pairs: int
    context_created: int
    context_repeated: int
    context_skipped_small: int
    context_sizes: tuple[int, ...]


@dataclass(frozen=True)
class ContextQueryResult:
    context_nodes: tuple[str, ...]
    matched_record_count: int
    scores: dict[str, int]
    expected: tuple[str, ...]
    empty_candidate: bool


def _node_modality(node: str) -> str:
    if node.startswith("v:"):
        return "visual"
    if node.startswith("a:"):
        return "action"
    if node.startswith("p:"):
        return "proprio"
    raise V4Error("UNKNOWN_NAMESPACE", node)


def _canonical_context(context: set[str]) -> str:
    return CONTEXT_SEPARATOR.join(sorted(context))


class SynapseNetV4:
    def __init__(
        self,
        min_event: int = MIN_EVENT,
        max_event: int = MAX_EVENT,
        k_gate: int = K_GATE,
        min_context: int = MIN_CONTEXT,
        max_context_records: int = MAX_CONTEXT_RECORDS,
    ):
        original = all_nodes()
        self.visual_nodes = tuple(sorted(
            f"v:{node}"
            for node in original
            if node.startswith("V_")
        ))
        self.action_nodes = tuple(sorted(
            f"a:{action}"
            for action in ACTIONS
        ))
        self.proprio_nodes = tuple(sorted(
            f"p:{node}"
            for node in original
            if node.startswith("P_") and node != "P_EXT_1"
        ))
        self.vocabulary = frozenset(
            (*self.visual_nodes, *self.action_nodes, *self.proprio_nodes)
        )
        if len(self.visual_nodes) != 402:
            raise V4Error("BAD_VISUAL_DICTIONARY", str(len(self.visual_nodes)))
        if len(self.action_nodes) != 5:
            raise V4Error("BAD_ACTION_DICTIONARY", str(len(self.action_nodes)))
        if len(self.proprio_nodes) != 114:
            raise V4Error("BAD_PROPRIO_DICTIONARY", str(len(self.proprio_nodes)))

        self.min_event = int(min_event)
        self.max_event = int(max_event)
        self.k_gate = int(k_gate)
        self.min_context = int(min_context)
        self.max_context_records = int(max_context_records)
        if self.k_gate > self.max_event:
            raise ValueError("k_gate cannot exceed max_event")

        self.base = SynapseNetV3(time_decay_lambda=0.0, inhibition=0.0)
        for node in sorted(self.vocabulary):
            self.base.learn([node], t=0)

        self.receptive_fields = self._build_receptive_fields()
        self.by_anchor: dict[str, dict[str, ContextRecord]] = {}
        self.by_context_key: dict[str, ContextRecord] = {}
        self.context_record_count = 0
        self.context_created_total = 0
        self.context_repeated_total = 0
        self.context_skipped_small_total = 0
        self.gate_ticks = 0
        self.skip_ticks = 0
        self.g1_removed_total = 0
        self.g2_suppressed_total = 0
        self.tiebreak_ticks = 0
        self.tiebreak_suppressed_total = 0
        self.candidate_pairs_total = 0
        self.rf_allowed_pairs_total = 0
        self.rf_rejected_pairs_total = 0
        self.rf_asymmetric_rejected_total = 0
        self.crossmodal_rejected_pairs_total = 0
        self.last_write_tick = 0

    def _build_receptive_fields(self) -> dict[str, frozenset[str]]:
        coordinate_visual: dict[str, tuple[int, int]] = {}
        for node in self.visual_nodes:
            match = COORD_VISUAL_RE.match(node)
            if match:
                coordinate_visual[node] = (
                    int(match.group(2)),
                    int(match.group(3)),
                )
        action = set(self.action_nodes)
        proprio = set(self.proprio_nodes)
        fields: dict[str, frozenset[str]] = {}
        for node in self.visual_nodes:
            position = coordinate_visual.get(node)
            if position is not None:
                x, y = position
                fields[node] = frozenset(
                    other
                    for other, (nx, ny) in coordinate_visual.items()
                    if abs(nx - x) <= 1 and abs(ny - y) <= 1
                )
            else:
                fields[node] = frozenset((node,))
        for node in self.action_nodes:
            fields[node] = frozenset(action)
        for node in self.proprio_nodes:
            fields[node] = frozenset(proprio)
        return fields

    def rf_size(self, node: str) -> int:
        if node not in self.receptive_fields:
            raise V4Error("UNKNOWN_NODE", node)
        return len(self.receptive_fields[node])

    def mutually_in_rf(self, left: str, right: str) -> bool:
        return (
            right in self.receptive_fields[left]
            and left in self.receptive_fields[right]
        )

    def classify_rf_pair(self, left: str, right: str) -> str:
        left_sees_right = right in self.receptive_fields[left]
        right_sees_left = left in self.receptive_fields[right]
        if left_sees_right and right_sees_left:
            return "ALLOW"
        if left_sees_right != right_sees_left:
            return "ASYMMETRIC_REJECT"
        return "RF_REJECT"

    def _validate_event(self, nodes: list[str]) -> None:
        for node in nodes:
            if node not in self.vocabulary:
                raise V4Error("NON_CLOSED_NODE", node)

    def _gate1(
        self,
        nodes: list[str],
        activations: dict[str, float],
    ) -> tuple[list[str], bool, int]:
        if len(nodes) < self.min_event:
            return [], True, len(nodes)
        ranked = sorted(
            nodes,
            key=lambda node: (
                -float(activations.get(node, 0.0)),
                node,
            ),
        )
        if len(ranked) > self.k_gate:
            return ranked[:self.k_gate], False, len(ranked) - self.k_gate
        return ranked, False, 0

    def _gate2(
        self,
        nodes: list[str],
        activations: dict[str, float],
    ) -> tuple[list[str], int, bool, int]:
        kept = []
        tiebreak_tick = False
        tiebreak_suppressed = 0
        for node in nodes:
            suppressed = False
            for other in nodes:
                if other == node:
                    continue
                if not self.mutually_in_rf(node, other):
                    continue
                node_value = float(activations.get(node, 0.0))
                other_value = float(activations.get(other, 0.0))
                if other_value > node_value:
                    suppressed = True
                    break
                if other_value == node_value:
                    tiebreak_tick = True
                    if other < node:
                        suppressed = True
                        tiebreak_suppressed += 1
                        break
            if not suppressed:
                kept.append(node)
        return kept, len(nodes) - len(kept), tiebreak_tick, tiebreak_suppressed

    def learn_event(
        self,
        nodes: list[str],
        activations: dict[str, float],
        tick: int,
        context_anchors: tuple[str, str] | None = None,
    ) -> GateResult:
        tick = int(tick)
        if tick <= self.last_write_tick:
            raise V4Error("NON_MONOTONE_TICK", f"{tick}")
        self._validate_event(nodes)
        self.gate_ticks += 1
        g1, skipped, g1_removed = self._gate1(nodes, activations)
        if skipped:
            self.skip_ticks += 1
            self.g1_removed_total += g1_removed
            self.last_write_tick = tick
            return GateResult(
                tick=tick,
                raw_count=len(nodes),
                g1_nodes=(),
                g2_nodes=(),
                skipped=True,
                g1_removed=g1_removed,
                g2_suppressed=0,
                tiebreak_triggered=False,
                tiebreak_suppressed=0,
                candidate_pairs=0,
                rf_allowed_pairs=0,
                rf_rejected_pairs=0,
                rf_asymmetric_rejected_pairs=0,
                crossmodal_rejected_pairs=0,
                context_created=0,
                context_repeated=0,
                context_skipped_small=0,
                context_sizes=(),
            )

        g2, g2_suppressed, tiebreak_triggered, tiebreak_suppressed = (
            self._gate2(g1, activations)
        )
        self.g1_removed_total += g1_removed
        self.g2_suppressed_total += g2_suppressed
        if tiebreak_triggered:
            self.tiebreak_ticks += 1
        self.tiebreak_suppressed_total += tiebreak_suppressed

        allowed_pairs = []
        rf_rejected = 0
        asymmetric_rejected = 0
        crossmodal_rejected = 0
        candidate_pairs = list(combinations(g2, 2))
        for left, right in candidate_pairs:
            status = self.classify_rf_pair(left, right)
            if status == "ALLOW":
                allowed_pairs.append((left, right))
            elif status == "ASYMMETRIC_REJECT":
                asymmetric_rejected += 1
            else:
                rf_rejected += 1
                if _node_modality(left) != _node_modality(right):
                    crossmodal_rejected += 1
        self.candidate_pairs_total += len(candidate_pairs)
        self.rf_allowed_pairs_total += len(allowed_pairs)
        self.rf_rejected_pairs_total += rf_rejected
        self.rf_asymmetric_rejected_total += asymmetric_rejected
        self.crossmodal_rejected_pairs_total += crossmodal_rejected
        for pair in allowed_pairs:
            self.base.learn(list(pair), t=tick)

        if context_anchors is None:
            p_anchors = [
                node for node in g1
                if node.startswith("p:P_POS_")
            ]
            a_anchors = [
                node for node in g1
                if node.startswith("a:")
            ]
            if len(p_anchors) != 1 or len(a_anchors) != 1:
                raise V4Error(
                    "AMBIGUOUS_CONTEXT_ANCHORS",
                    f"tick={tick} p={p_anchors!r} a={a_anchors!r}",
                )
            p_anchor, a_anchor = p_anchors[0], a_anchors[0]
        else:
            p_anchor, a_anchor = context_anchors
        if p_anchor not in self.proprio_nodes:
            raise V4Error("BAD_CONTEXT_P", p_anchor)
        if a_anchor not in self.action_nodes:
            raise V4Error("BAD_CONTEXT_ACTION", a_anchor)

        context_created = 0
        context_repeated = 0
        context_skipped_small = 0
        context_sizes = []
        active = set(g2) | {p_anchor, a_anchor}
        for anchor in sorted(active):
            context = active - {anchor}
            if len(context) < self.min_context:
                context_skipped_small += 1
                continue
            context_sizes.append(len(context))
            key = _canonical_context(context)
            existing = self.by_anchor.get(anchor, {}).get(key)
            if existing is None:
                if self.context_record_count >= self.max_context_records:
                    raise V4Error(
                        "CONTEXT_CAP_HIT",
                        f"tick={tick} cap={self.max_context_records}",
                    )
                record = ContextRecord(
                    anchor=anchor,
                    context=frozenset(context),
                    context_key=key,
                    count=1,
                    last_seen=tick,
                )
                self.by_anchor.setdefault(anchor, {})[key] = record
                self.by_context_key[f"{anchor}{CONTEXT_SEPARATOR}{key}"] = record
                self.context_record_count += 1
                context_created += 1
            else:
                updated = ContextRecord(
                    anchor=existing.anchor,
                    context=existing.context,
                    context_key=existing.context_key,
                    count=existing.count + 1,
                    last_seen=tick,
                )
                self.by_anchor[anchor][key] = updated
                self.by_context_key[
                    f"{anchor}{CONTEXT_SEPARATOR}{key}"
                ] = updated
                context_repeated += 1

        self.context_created_total += context_created
        self.context_repeated_total += context_repeated
        self.context_skipped_small_total += context_skipped_small
        self.last_write_tick = tick
        return GateResult(
            tick=tick,
            raw_count=len(nodes),
            g1_nodes=tuple(g1),
            g2_nodes=tuple(g2),
            skipped=False,
            g1_removed=g1_removed,
            g2_suppressed=g2_suppressed,
            tiebreak_triggered=tiebreak_triggered,
            tiebreak_suppressed=tiebreak_suppressed,
            candidate_pairs=len(candidate_pairs),
            rf_allowed_pairs=len(allowed_pairs),
            rf_rejected_pairs=rf_rejected,
            rf_asymmetric_rejected_pairs=asymmetric_rejected,
            crossmodal_rejected_pairs=crossmodal_rejected,
            context_created=context_created,
            context_repeated=context_repeated,
            context_skipped_small=context_skipped_small,
            context_sizes=tuple(context_sizes),
        )

    def query_context(
        self,
        p_node: str,
        action_node: str,
        count: int,
    ) -> ContextQueryResult:
        if p_node not in self.proprio_nodes:
            raise V4Error("BAD_CONTEXT_P", p_node)
        if action_node not in self.action_nodes:
            raise V4Error("BAD_CONTEXT_ACTION", action_node)
        if count <= 0:
            raise ValueError("count must be positive")
        query = frozenset((p_node, action_node))
        scores: Counter[str] = Counter()
        matched_records = 0
        for anchor in self.visual_nodes:
            for record in self.by_anchor.get(anchor, {}).values():
                if query <= record.context:
                    scores[anchor] += record.count
                    matched_records += 1
        ranked = sorted(
            (node for node, score in scores.items() if score > 0),
            key=lambda node: (-scores[node], node),
        )
        expected = (
            tuple(ranked[:count])
            if len(ranked) >= count
            else ()
        )
        return ContextQueryResult(
            context_nodes=tuple(sorted(query)),
            matched_record_count=matched_records,
            scores=dict(scores),
            expected=expected,
            empty_candidate=not expected,
        )

    def base_edge_count(self) -> int:
        return self.base.edge_count()

    def base_node_count(self) -> int:
        return self.base.node_count()

    def base_activate(self, start: dict[str, float]) -> dict[str, float]:
        return self.base.activate(start)

    def cross_modal_base_edge_count(self) -> int:
        count = 0
        for left, right in self.base.state_snapshot()["connections"]:
            if _node_modality(left) != _node_modality(right):
                count += 1
        return count

    def context_key_repeat_rate(self) -> float:
        total = self.context_created_total + self.context_repeated_total
        return (
            self.context_repeated_total / total
            if total else 0.0
        )

