"""L0-EXT v5: adaptive gating and sparse visual assemblies."""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import dataclass
from itertools import combinations

from sandbox.synapse_net_v4 import (
    CONTEXT_SEPARATOR,
    ContextQueryResult,
    ContextRecord,
    SynapseNetV4,
    V4Error,
    _canonical_context,
)

COORD_VISUAL_RE = re.compile(
    r"^v:V_(AGENT|TRAIL|CELL_ON|CELL_OFF)_(\d+)_(\d+)$"
)

BASE_RATE = 0.6
MIN_RATE = 0.2
MAX_RATE = 0.7
BETA = 2.0
H_MAX = math.log2(12)
ALPHA = 0.1
MAX_RATE_DELTA = 0.05

W_TICK = 100
THRESHOLD_ASSEMBLY = 5
MIN_ASSEMBLY_SIZE = 2
MAX_ASSEMBLY_SIZE = 8
MAX_ASSEMBLY_COUNT = 500
MAX_BASE_EDGES = 50_000


@dataclass(frozen=True)
class AssemblyRecord:
    assembly_id: str
    members: frozenset[str]
    count: int
    last_seen: float


@dataclass(frozen=True)
class GateResultV5:
    tick: int
    raw_count: int
    g1_nodes: tuple[str, ...]
    g2_nodes: tuple[str, ...]
    entropy_raw: float
    entropy_smooth: float
    rate_raw: float
    rate_final: float
    slope_saturated: bool
    skipped: bool
    g1_removed: int
    g2_suppressed: int
    candidate_pairs: int
    rf_allowed_pairs: int
    rf_rejected_pairs: int
    rf_asymmetric_rejected_pairs: int
    crossmodal_rejected_pairs: int
    context_created: int
    context_repeated: int
    context_skipped_small: int
    context_sizes: tuple[int, ...]
    assembly_nodes_in_context: tuple[str, ...]


class SynapseNetV5(SynapseNetV4):
    def __init__(
        self,
        min_event: int = 3,
        max_event: int = 12,
        k_gate: int = 12,
        min_context: int = 1,
        max_context_records: int = 12_000,
        threshold_assembly: int = THRESHOLD_ASSEMBLY,
        max_assembly_count: int = MAX_ASSEMBLY_COUNT,
        max_base_edges: int = MAX_BASE_EDGES,
    ):
        super().__init__(
            min_event=min_event,
            max_event=max_event,
            k_gate=k_gate,
            min_context=min_context,
            max_context_records=max_context_records,
        )
        self.threshold_assembly = int(threshold_assembly)
        self.max_assembly_count = int(max_assembly_count)
        self.max_base_edges = int(max_base_edges)
        self.h_smooth: float | None = None
        self.previous_rate: float | None = None
        self.rate_ticks = 0
        self.rate_saturation_ticks = 0
        self.rate_history: list[dict] = []
        self.assemblies: dict[str, AssemblyRecord] = {}
        self.assembly_by_members: dict[frozenset[str], str] = {}
        self.assembly_cap_hit = False
        self.base_edge_cap_hit = False
        self.assembly_discoveries = 0

    def _entropy(self, nodes: list[str],
                 activations: dict[str, float]) -> float:
        values = [
            max(0.0, float(activations.get(node, 0.0)))
            for node in nodes
        ]
        total = sum(values)
        if total <= 0:
            return 0.0
        entropy = 0.0
        for value in values:
            if value > 0:
                probability = value / total
                entropy -= probability * math.log2(probability)
        return entropy

    def _adaptive_rate(
        self,
        nodes: list[str],
        activations: dict[str, float],
    ) -> tuple[float, float, float, float, bool]:
        entropy = self._entropy(nodes, activations)
        if not nodes and self.h_smooth is not None:
            smooth = self.h_smooth
        elif self.h_smooth is None:
            smooth = entropy
        else:
            smooth = ALPHA * entropy + (1.0 - ALPHA) * self.h_smooth
        g = 1.0 - math.exp(-BETA * smooth / H_MAX)
        raw = max(MIN_RATE, min(MAX_RATE, BASE_RATE * g))
        if self.previous_rate is None:
            final = raw
        else:
            final = max(
                self.previous_rate - MAX_RATE_DELTA,
                min(self.previous_rate + MAX_RATE_DELTA, raw),
            )
            final = max(MIN_RATE, min(MAX_RATE, final))
        saturated = abs(final - raw) > 1e-12
        self.h_smooth = smooth
        self.previous_rate = final
        self.rate_ticks += 1
        if saturated:
            self.rate_saturation_ticks += 1
        row = {
            "tick": None,
            "entropy_raw": round(entropy, 12),
            "entropy_smooth": round(smooth, 12),
            "rate_raw": round(raw, 12),
            "rate_final": round(final, 12),
            "slope_saturated": saturated,
        }
        self.rate_history.append(row)
        return entropy, smooth, raw, final, saturated

    def _gate2_adaptive(
        self,
        nodes: list[str],
        activations: dict[str, float],
        rate: float,
    ) -> tuple[list[str], int]:
        if not nodes:
            return [], 0
        remove_n = min(
            len(nodes),
            int(math.floor(rate * len(nodes) + 0.5)),
        )
        keep_n = len(nodes) - remove_n
        ranked = sorted(
            nodes,
            key=lambda node: (
                -float(activations.get(node, 0.0)),
                node,
            ),
        )
        return ranked[:keep_n], remove_n

    def _base_has_capacity_for(self, pair: tuple[str, str]) -> bool:
        key = (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0])
        if key in self.base.connections:
            return True
        if self.base.edge_count() >= self.max_base_edges:
            self.base_edge_cap_hit = True
            return False
        return True

    def _assembly_manhattan_valid(
        self,
        members: set[str],
    ) -> bool:
        positions = []
        for member in members:
            match = COORD_VISUAL_RE.match(member)
            if not match:
                return False
            positions.append((int(match.group(2)), int(match.group(3))))
        return all(
            abs(left[0] - right[0]) + abs(left[1] - right[1]) <= 3
            for left, right in combinations(positions, 2)
        )

    def discover_assemblies(self, tick: int) -> list[str]:
        connections = self.base.state_snapshot()["connections"]
        threshold_edges = {
            edge: rec["count"]
            for edge, rec in connections.items()
            if rec["count"] >= self.threshold_assembly
            and COORD_VISUAL_RE.match(edge[0])
            and COORD_VISUAL_RE.match(edge[1])
        }
        adjacency: dict[str, set[str]] = {}
        for left, right in threshold_edges:
            adjacency.setdefault(left, set()).add(right)
            adjacency.setdefault(right, set()).add(left)

        components = []
        seen = set()
        for start in sorted(adjacency):
            if start in seen:
                continue
            queue = deque([start])
            seen.add(start)
            component = set()
            while queue:
                node = queue.popleft()
                component.add(node)
                for neighbor in adjacency[node]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            components.append(component)

        created = []
        self.assembly_discoveries += 1
        for component in sorted(components, key=lambda value: sorted(value)):
            if not MIN_ASSEMBLY_SIZE <= len(component) <= MAX_ASSEMBLY_SIZE:
                continue
            if not self._assembly_manhattan_valid(component):
                continue
            key = frozenset(component)
            if key in self.assembly_by_members:
                continue
            if len(self.assemblies) >= self.max_assembly_count:
                self.assembly_cap_hit = True
                break
            assembly_id = f"m:A_{len(self.assemblies) + 1}"
            edge_counts = [
                count
                for (left, right), count in threshold_edges.items()
                if left in component and right in component
            ]
            record = AssemblyRecord(
                assembly_id=assembly_id,
                members=key,
                count=min(edge_counts),
                last_seen=float(tick),
            )
            self.assemblies[assembly_id] = record
            self.assembly_by_members[key] = assembly_id
            created.append(assembly_id)
        return created

    def assembly_match_weight(
        self,
        assembly_id: str,
        context_query: set[str],
    ) -> float:
        assembly = self.assemblies.get(assembly_id)
        if assembly is None:
            raise V4Error("UNKNOWN_ASSEMBLY", assembly_id)
        members = assembly.members
        if members <= context_query:
            return 1.0
        if members & context_query:
            return 0.5
        return 0.0

    def learn_event(
        self,
        nodes: list[str],
        activations: dict[str, float],
        tick: int,
        context_anchors: tuple[str, str] | None = None,
    ) -> GateResultV5:
        tick = int(tick)
        if tick <= self.last_write_tick:
            raise V4Error("NON_MONOTONE_TICK", str(tick))
        self._validate_event(nodes)
        self.gate_ticks += 1
        h_raw, h_smooth, rate_raw, rate_final, slope_saturated = (
            self._adaptive_rate(nodes, activations)
        )
        self.rate_history[-1]["tick"] = tick
        g1, skipped, g1_removed = self._gate1(nodes, activations)
        if skipped:
            self.skip_ticks += 1
            self.g1_removed_total += g1_removed
            self.last_write_tick = tick
            return GateResultV5(
                tick=tick,
                raw_count=len(nodes),
                g1_nodes=(),
                g2_nodes=(),
                entropy_raw=h_raw,
                entropy_smooth=h_smooth,
                rate_raw=rate_raw,
                rate_final=rate_final,
                slope_saturated=slope_saturated,
                skipped=True,
                g1_removed=g1_removed,
                g2_suppressed=0,
                candidate_pairs=0,
                rf_allowed_pairs=0,
                rf_rejected_pairs=0,
                rf_asymmetric_rejected_pairs=0,
                crossmodal_rejected_pairs=0,
                context_created=0,
                context_repeated=0,
                context_skipped_small=0,
                context_sizes=(),
                assembly_nodes_in_context=(),
            )

        g2, g2_suppressed = self._gate2_adaptive(
            g1,
            activations,
            rate_final,
        )
        self.g1_removed_total += g1_removed
        self.g2_suppressed_total += g2_suppressed

        allowed_pairs = []
        rf_rejected = 0
        asymmetric_rejected = 0
        crossmodal_rejected = 0
        candidate_pairs = list(combinations(g2, 2))
        for left, right in candidate_pairs:
            status = self.classify_rf_pair(left, right)
            if status == "ALLOW":
                if self._base_has_capacity_for((left, right)):
                    allowed_pairs.append((left, right))
            elif status == "ASYMMETRIC_REJECT":
                asymmetric_rejected += 1
            else:
                rf_rejected += 1
                if left[:2] != right[:2]:
                    crossmodal_rejected += 1
        self.candidate_pairs_total += len(candidate_pairs)
        self.rf_allowed_pairs_total += len(allowed_pairs)
        self.rf_rejected_pairs_total += rf_rejected
        self.rf_asymmetric_rejected_total += asymmetric_rejected
        self.crossmodal_rejected_pairs_total += crossmodal_rejected
        for pair in allowed_pairs:
            self.base.learn(list(pair), t=tick)

        if tick % W_TICK == 0:
            self.discover_assemblies(tick)

        if context_anchors is None:
            p_anchors = [node for node in g1 if node.startswith("p:P_POS_")]
            a_anchors = [node for node in g1 if node.startswith("a:")]
            if len(p_anchors) != 1 or len(a_anchors) != 1:
                raise V4Error(
                    "AMBIGUOUS_CONTEXT_ANCHORS",
                    f"tick={tick}",
                )
            p_anchor, a_anchor = p_anchors[0], a_anchors[0]
        else:
            p_anchor, a_anchor = context_anchors
        if p_anchor not in self.proprio_nodes:
            raise V4Error("BAD_CONTEXT_P", p_anchor)
        if a_anchor not in self.action_nodes:
            raise V4Error("BAD_CONTEXT_ACTION", a_anchor)

        context_event = set(g2) | {p_anchor, a_anchor}
        assembly_nodes = sorted(
            assembly_id
            for assembly_id, assembly in self.assemblies.items()
            if assembly.members <= set(g1)
        )
        context_event.update(assembly_nodes)

        created = 0
        repeated = 0
        skipped_small = 0
        context_sizes = []
        for anchor in sorted(context_event):
            context = context_event - {anchor}
            if len(context) < self.min_context:
                skipped_small += 1
                continue
            context_sizes.append(len(context))
            key = _canonical_context(context)
            existing = self.by_anchor.get(anchor, {}).get(key)
            if existing is None:
                if self.context_record_count >= self.max_context_records:
                    raise V4Error(
                        "CONTEXT_CAP_HIT",
                        f"tick={tick}",
                    )
                record = ContextRecord(
                    anchor=anchor,
                    context=frozenset(context),
                    context_key=key,
                    count=1,
                    last_seen=tick,
                )
                self.by_anchor.setdefault(anchor, {})[key] = record
                self.by_context_key[
                    f"{anchor}{CONTEXT_SEPARATOR}{key}"
                ] = record
                self.context_record_count += 1
                created += 1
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
                repeated += 1

        self.context_created_total += created
        self.context_repeated_total += repeated
        self.context_skipped_small_total += skipped_small
        self.last_write_tick = tick
        return GateResultV5(
            tick=tick,
            raw_count=len(nodes),
            g1_nodes=tuple(g1),
            g2_nodes=tuple(g2),
            entropy_raw=h_raw,
            entropy_smooth=h_smooth,
            rate_raw=rate_raw,
            rate_final=rate_final,
            slope_saturated=slope_saturated,
            skipped=False,
            g1_removed=g1_removed,
            g2_suppressed=g2_suppressed,
            candidate_pairs=len(candidate_pairs),
            rf_allowed_pairs=len(allowed_pairs),
            rf_rejected_pairs=rf_rejected,
            rf_asymmetric_rejected_pairs=asymmetric_rejected,
            crossmodal_rejected_pairs=crossmodal_rejected,
            context_created=created,
            context_repeated=repeated,
            context_skipped_small=skipped_small,
            context_sizes=tuple(context_sizes),
            assembly_nodes_in_context=tuple(assembly_nodes),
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
        scores: dict[str, float] = {}
        matched_records = 0
        anchors = sorted(
            set(self.visual_nodes) | set(self.assemblies)
        )
        for anchor in anchors:
            for record in self.by_anchor.get(anchor, {}).values():
                if not query <= record.context:
                    continue
                matched_records += 1
                if anchor in self.assemblies:
                    weight = self.assembly_match_weight(
                        anchor,
                        set(query),
                    )
                    contribution = record.count * weight
                    scores[anchor] = max(
                        scores.get(anchor, 0.0),
                        contribution,
                    )
                else:
                    scores[anchor] = (
                        scores.get(anchor, 0.0)
                        + record.count
                    )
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

    def assembly_manhattan_violations(self) -> int:
        return sum(
            not self._assembly_manhattan_valid(set(record.members))
            for record in self.assemblies.values()
        )

    def same_modality_base_edge_count(self) -> int:
        return (
            self.base.edge_count()
            - self.cross_modal_base_edge_count()
        )

