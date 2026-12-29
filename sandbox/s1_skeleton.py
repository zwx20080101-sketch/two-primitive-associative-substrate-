"""S1 multi-brain skeleton: infrastructure-only A/B run."""

from __future__ import annotations

import gc
import json
import tracemalloc
from pathlib import Path

from sandbox.module_registry_v2 import ModuleRegistryV2

ROOT = Path(__file__).resolve().parent
GATE2_RECORD = ROOT / "results" / "gate2_run.json"
OUTPUT = ROOT / "results" / "s1_skeleton.json"


def _s1_payloads() -> list[dict]:
    data = json.loads(GATE2_RECORD.read_text(encoding="utf-8"))
    records = data["records"][1:201]
    payloads = []
    for record in records:
        edges = [f"v:{node}" for node in record["visual"]]
        proprio_nodes = [f"p:{node}" for node in record["proprio"]]
        payloads.append({
            "tick": record["tick"],
            "actual_edges": edges,
            "position": record["pos"],
            "action": record["action"],
            "proprio": {
                "nodes": proprio_nodes,
                "summary": {
                    "pos": record["pos"],
                    "result": record["result"],
                    "collision": "V_COLLISION" in record["visual"],
                },
            },
            "flash": "V_COLLISION" in record["visual"],
        })
    return payloads


def run_group(operator: str, payloads: list[dict]) -> dict:
    gc.collect()
    tracemalloc.start()
    registry = ModuleRegistryV2(surprise_operator=operator)
    metrics = registry.run_s1(payloads)
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "operator": operator,
        "bus": metrics,
        "warnings": registry.workspace.warnings.as_dict(),
        "workspace_log_count": len(registry.workspace.logs),
        "memory_current_bytes": current,
        "memory_peak_bytes": peak,
        "memory_peak_mib": round(peak / (1024 * 1024), 6),
    }


def run() -> dict:
    payloads = _s1_payloads()
    return {
        "world_ticks": len(payloads),
        "groups": {
            "A_predictive": run_group("predictive", payloads),
            "B1_retrieval": run_group("retrieval", payloads),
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

