"""S3 operator-filled multi-brain run with calibrated Retina threshold."""

from __future__ import annotations

import json
from pathlib import Path

from sandbox.s2_operator_run import run_group

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
OUTPUT = ROOT / "results" / "s3_operators.json"
EDGE_THRESHOLD = 1.0


def _s3_payloads() -> list[dict]:
    data = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    records = data["records"]
    trail: set[tuple[int, int]] = set()
    payloads = []
    for tick, record in enumerate(records):
        pos = tuple(record["pos"])
        trail.add(pos)
        if tick < 601:
            continue
        grid = [[0.0 for _ in range(10)] for _ in range(10)]
        for x, y in trail:
            grid[x][y] = 0.5
        grid[pos[0]][pos[1]] = 1.0
        payloads.append({
            "tick": record["tick"],
            "grid": grid,
            "position": list(pos),
            "action": record["action"],
            "flash": "V_COLLISION" in record["visual"],
            "proprio": {
                "nodes": [f"p:{node}" for node in record["proprio"]],
                "summary": {
                    "pos": list(pos),
                    "result": record["result"],
                    "collision": "V_COLLISION" in record["visual"],
                },
            },
        })
    return payloads


def run() -> dict:
    payloads = _s3_payloads()
    return {
        "stage": "S3",
        "world_ticks": len(payloads),
        "edge_threshold": EDGE_THRESHOLD,
        "groups": {
            "A_predictive": run_group(
                "predictive",
                payloads,
                edge_threshold=EDGE_THRESHOLD,
            ),
            "B1_retrieval": run_group(
                "retrieval",
                payloads,
                edge_threshold=EDGE_THRESHOLD,
            ),
        },
    }


def main() -> None:
    result = run()
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

