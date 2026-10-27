"""Exactly 15 V5 behavior and corpus tests."""

from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

from sandbox.s3_prime import (
    CorpusGenerationError,
    corpus_metrics,
    generate_s3_prime,
)
from sandbox.synapse_net_v5 import (
    AssemblyRecord,
    MAX_RATE_DELTA,
    SynapseNetV5,
)

ROOT = Path(__file__).resolve().parents[1]


def _corpus_fixture(ticks: int = 300) -> list[dict]:
    actions = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")
    visual_types = (
        "V_AGENT",
        "V_TRAIL",
        "V_CELL_ON",
        "V_CELL_OFF",
    )
    records = []
    for index in range(ticks):
        position = (index % 50 % 10, (index % 50) // 10)
        visual_type = visual_types[index % 4]
        records.append({
            "tick": index + 1,
            "action": actions[index % 5],
            "pos": list(position),
            "visual": [f"{visual_type}_{position[0]}_{position[1]}"],
            "proprio": [f"P_POS_{position[0]}_{position[1]}"],
            "window_nodes": [],
        })
    return records


class SynapseNetV5Tests(unittest.TestCase):
    def test_rate_entropy_calculation(self):
        net = SynapseNetV5()
        entropy = net._entropy(
            ["a", "b", "c"],
            {"a": 1.0, "b": 1.0, "c": 1.0},
        )
        self.assertAlmostEqual(entropy, math.log2(3), places=12)

    def test_rate_smoothing(self):
        net = SynapseNetV5()
        first_nodes = ["v:V_CELL_ON_0_0", "v:V_CELL_ON_0_1"]
        second_nodes = [
            "v:V_CELL_ON_0_0",
            "v:V_CELL_ON_0_1",
            "v:V_CELL_ON_0_2",
        ]
        _, smooth1, _, _, _ = net._adaptive_rate(
            first_nodes,
            {node: 1.0 for node in first_nodes},
        )
        h2 = math.log2(3)
        _, smooth2, _, _, _ = net._adaptive_rate(
            second_nodes,
            {node: 1.0 for node in second_nodes},
        )
        self.assertAlmostEqual(
            smooth2,
            0.1 * h2 + 0.9 * smooth1,
            places=12,
        )

    def test_rate_mapping(self):
        net = SynapseNetV5()
        nodes = ["v:V_CELL_ON_0_0", "v:V_CELL_ON_0_1"]
        _h, h_smooth, raw, final, _ = net._adaptive_rate(
            nodes,
            {node: 1.0 for node in nodes},
        )
        expected = 0.6 * (1 - math.exp(-2.0 * h_smooth / math.log2(12)))
        expected = max(0.2, min(0.7, expected))
        self.assertAlmostEqual(raw, expected, places=12)
        self.assertEqual(final, raw)

    def test_rate_slope_limit(self):
        net = SynapseNetV5()
        low = ["v:V_CELL_ON_0_0", "v:V_CELL_ON_0_1"]
        net.h_smooth = 0.0
        net.previous_rate = 0.70
        _, _, _, second, saturated = net._adaptive_rate(
            low,
            {node: 1.0 for node in low},
        )
        self.assertAlmostEqual(second, 0.65, places=12)
        self.assertLessEqual(abs(second - 0.70), MAX_RATE_DELTA + 1e-12)
        self.assertTrue(saturated)

    def test_assembly_manhattan_limit(self):
        net = SynapseNetV5()
        near = {"v:V_AGENT_0_0", "v:V_AGENT_0_1"}
        far = {"v:V_AGENT_0_0", "v:V_AGENT_5_5"}
        self.assertTrue(net._assembly_manhattan_valid(near))
        self.assertFalse(net._assembly_manhattan_valid(far))

    def test_assembly_partial_match_weight(self):
        net = SynapseNetV5()
        assembly = AssemblyRecord(
            "m:A_1",
            frozenset({"v:V_AGENT_0_0", "v:V_AGENT_0_1"}),
            5,
            1,
        )
        net.assemblies["m:A_1"] = assembly
        self.assertEqual(
            net.assembly_match_weight(
                "m:A_1",
                {"v:V_AGENT_0_0"},
            ),
            0.5,
        )
        self.assertEqual(
            net.assembly_match_weight(
                "m:A_1",
                {"v:V_AGENT_0_0", "v:V_AGENT_0_1"},
            ),
            1.0,
        )

    def test_assembly_members_subset(self):
        net = SynapseNetV5()
        assembly = AssemblyRecord(
            "m:A_1",
            frozenset({"v:V_AGENT_0_0", "v:V_AGENT_0_1"}),
            5,
            1,
        )
        net.assemblies["m:A_1"] = assembly
        self.assertEqual(
            net.assembly_match_weight(
                "m:A_1",
                {"v:V_AGENT_0_0", "v:V_AGENT_0_1", "a:UP"},
            ),
            1.0,
        )

    def test_context_with_assembly(self):
        net = SynapseNetV5()
        members = frozenset({"v:V_AGENT_0_0", "v:V_AGENT_0_1"})
        net.assemblies["m:A_1"] = AssemblyRecord(
            "m:A_1",
            members,
            5,
            1,
        )
        net.assembly_by_members[members] = "m:A_1"
        result = net.learn_event(
            [
                *sorted(members),
                "p:P_POS_0_0",
                "a:UP",
            ],
            {
                "v:V_AGENT_0_0": 1.0,
                "v:V_AGENT_0_1": 0.9,
                "p:P_POS_0_0": 0.8,
                "a:UP": 0.7,
            },
            tick=1,
            context_anchors=("p:P_POS_0_0", "a:UP"),
        )
        self.assertIn("m:A_1", result.assembly_nodes_in_context)
        self.assertIn("m:A_1", net.by_anchor)

    def test_s3_prime_entropy(self):
        metrics = corpus_metrics(_corpus_fixture())
        self.assertGreaterEqual(metrics["action_entropy"], 1.58)

    def test_s3_prime_coverage(self):
        metrics = corpus_metrics(_corpus_fixture())
        self.assertGreaterEqual(metrics["position_coverage"], 0.5)

    def test_s3_prime_event_types(self):
        metrics = corpus_metrics(_corpus_fixture())
        self.assertGreaterEqual(metrics["visual_event_types"], 4)

    def test_s3_prime_repeat_limit(self):
        metrics = corpus_metrics(_corpus_fixture())
        self.assertLessEqual(metrics["max_repeated_actions"], 10)

    def test_v3_unchanged(self):
        digest = hashlib.sha256(
            (ROOT / "vendor" / "synapse_net_v3.py").read_bytes()
        ).hexdigest()
        self.assertEqual(
            digest,
            "085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f",
        )

    def test_corpus_generation_retry(self):
        calls = []

        def factory(_rng, ticks):
            calls.append(ticks)
            return _corpus_fixture(ticks)

        with self.assertRaises(CorpusGenerationError):
            generate_s3_prime(
                max_attempts=5,
                record_factory=factory,
                validator=lambda _metrics: False,
            )
        self.assertEqual(len(calls), 5)

    def test_assembly_cap_hit(self):
        net = SynapseNetV5(max_assembly_count=1)
        first = ("v:V_AGENT_0_0", "v:V_AGENT_0_1")
        second = ("v:V_AGENT_5_5", "v:V_AGENT_5_6")
        for pair in (first, second):
            for _ in range(5):
                net.base.learn(list(pair), t=1)
        created = net.discover_assemblies(tick=100)
        self.assertEqual(len(created), 1)
        self.assertTrue(net.assembly_cap_hit)
        self.assertEqual(len(net.assemblies), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
