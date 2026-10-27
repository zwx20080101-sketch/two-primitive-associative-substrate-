"""Read-side normalized operators for Gate 3′ Q3C-v2.

Only L0 connection snapshots are read.  This module neither imports nor
calls L0.activate and never mutates its inputs.
"""

from __future__ import annotations

import math
from collections import Counter


FORMULAS = ("tfidf_add", "tfidf_mul", "pmi_approx")


def _in_window(record: dict, tick: int, window: int | None) -> bool:
    return window is None or float(record["last_seen"]) >= float(tick - window)


def active_statistics(
    connections: dict[tuple[str, str], dict],
    tick: int,
    window: int | None,
) -> tuple[
    list[tuple[tuple[str, str], int]],
    dict[str, int],
    int,
]:
    """Return active edges, weighted degree per node, and active edge count."""
    active_edges = []
    weighted_degree: Counter[str] = Counter()
    for (left, right), record in connections.items():
        if not _in_window(record, tick, window):
            continue
        count = int(record["count"])
        active_edges.append(((left, right), count))
        weighted_degree[left] += count
        weighted_degree[right] += count
    return active_edges, dict(weighted_degree), len(active_edges)


def source_visual_counts(
    active_edges: list[tuple[tuple[str, str], int]],
    source: str,
    visual_nodes: set[str],
) -> dict[str, int]:
    """Count active edges from source to visual nodes."""
    counts: Counter[str] = Counter()
    for (left, right), count in active_edges:
        if left == source and right in visual_nodes:
            counts[right] += count
        elif right == source and left in visual_nodes:
            counts[left] += count
    return dict(counts)


def expected_for_formula(
    formula: str,
    visual_nodes: list[str],
    p_counts: dict[str, int],
    a_counts: dict[str, int],
    weighted_degree: dict[str, int],
    n_edges: int,
    count: int,
) -> tuple[set[str], dict[str, float], bool]:
    """Return positive-score top-N expected set, all scores, and empty flag."""
    if formula not in FORMULAS:
        raise ValueError(f"unknown formula: {formula}")
    scores: dict[str, float] = {}
    for node in visual_nodes:
        cp = p_counts.get(node, 0)
        ca = a_counts.get(node, 0)
        degree = weighted_degree.get(node, 0)
        if formula == "tfidf_add":
            if cp == 0 and ca == 0:
                score = 0.0
            else:
                idf = math.log((n_edges + 1) / (degree + 1))
                score = (cp + ca) * idf
        elif formula == "tfidf_mul":
            if cp == 0 or ca == 0:
                score = 0.0
            else:
                idf = math.log((n_edges + 1) / (degree + 1))
                score = cp * ca * idf * idf
        else:
            score = (
                cp * ca / (degree + 1)
                if cp > 0 and ca > 0
                else 0.0
            )
        if score > 0:
            scores[node] = score

    ranked = sorted(scores, key=lambda node: (-scores[node], node))
    expected = set(ranked[:count])
    return expected, scores, not expected


def jaccard(left: set[str], right: set[str]) -> float:
    """Extended Jaccard with J(empty,empty)=1."""
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union)

