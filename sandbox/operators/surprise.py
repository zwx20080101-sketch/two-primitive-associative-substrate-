"""Formula-only A/B Surprise operators for the S1 skeleton."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SurpriseResult:
    surprise_value: float
    diff: set[str]
    focus_node: str | None
    reason: str


def _focus(nodes: set[str]) -> str | None:
    return min(nodes) if nodes else None


def predictive(actual: set[str], predicted: set[str]) -> SurpriseResult:
    diff = actual ^ predicted
    denominator = max(len(actual), len(predicted), 1)
    return SurpriseResult(
        surprise_value=min(1.0, len(diff) / denominator),
        diff=diff,
        focus_node=_focus(diff),
        reason="PREDICTIVE_CODING",
    )


def retrieval(actual: set[str],
              retrieved: set[str] | None) -> SurpriseResult:
    if retrieved is None:
        return SurpriseResult(
            surprise_value=1.0,
            diff=set(actual),
            focus_node=_focus(set(actual)),
            reason="NO_RETRIEVAL",
        )
    union = actual | retrieved
    similarity = len(actual & retrieved) / len(union) if union else 1.0
    diff = actual ^ retrieved
    return SurpriseResult(
        surprise_value=1.0 - similarity,
        diff=diff,
        focus_node=_focus(diff),
        reason="RETRIEVAL_COMPARISON",
    )

