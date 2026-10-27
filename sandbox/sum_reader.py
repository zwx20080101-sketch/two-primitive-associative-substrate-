"""Read-side SUM operator for Gate 3′ Q3C.

This module only reads an L0 connections snapshot.  It never imports or
calls L0.activate and never mutates the snapshot.
"""

from __future__ import annotations


def _edge_key(left: str, right: str) -> tuple[str, str]:
    return (left, right) if left < right else (right, left)


def _edge_in_window(record: dict, tick: int,
                    window: int | None) -> bool:
    if window is None:
        return True
    return float(record["last_seen"]) >= float(tick - window)


def sum_expected(
    connections: dict[tuple[str, str], dict],
    visual_nodes: list[str] | set[str],
    p_node: str,
    action_node: str,
    tick: int,
    window: int | None,
    count: int,
) -> tuple[set[str], dict[str, int]]:
    """Return SUM-selected top-count visual nodes and all SUM scores."""
    scores = {node: 0 for node in visual_nodes}
    source_nodes = {p_node, action_node}

    for (left, right), record in connections.items():
        if not _edge_in_window(record, tick, window):
            continue
        source = None
        visual = None
        if left in source_nodes and right in scores:
            source, visual = left, right
        elif right in source_nodes and left in scores:
            source, visual = right, left
        if source is None:
            continue
        scores[visual] += int(record["count"])

    ranked = sorted(scores, key=lambda node: (-scores[node], node))
    return set(ranked[:count]), scores


def edge_in_window(connections: dict[tuple[str, str], dict],
                   left: str, right: str, tick: int,
                   window: int | None) -> bool:
    """Audit helper: report whether one edge exists and is in-window."""
    record = connections.get(_edge_key(left, right))
    return record is not None and _edge_in_window(record, tick, window)
