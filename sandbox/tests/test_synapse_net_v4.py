"""Exactly 13 V4 behavior tests required by V4-PRE v1.1."""

from __future__ import annotations

import time
import unittest

from sandbox.synapse_net_v4 import (
    SynapseNetV4,
    V4Error,
)


class SynapseNetV4Tests(unittest.TestCase):
    def test_gate1_min_max_event(self):
        net = SynapseNetV4()
        nodes = [
            f"v:V_CELL_ON_{i % 10}_{i // 10}"
            for i in range(13)
        ]
        activations = {
            node: float(len(nodes) - index)
            for index, node in enumerate(nodes)
        }
        result = net.learn_event(
            nodes,
            activations,
            tick=1,
            context_anchors=("p:P_POS_0_0", "a:UP"),
        )
        self.assertFalse(result.skipped)
        self.assertEqual(result.g1_removed, 1)
        self.assertEqual(len(result.g1_nodes), 12)

        skipped = net.learn_event(
            ["v:V_CELL_ON_1_1", "a:UP"],
            {"v:V_CELL_ON_1_1": 1.0, "a:UP": 1.0},
            tick=2,
        )
        self.assertTrue(skipped.skipped)
        self.assertEqual(skipped.g1_nodes, ())

    def test_gate2_lateral_inhibition(self):
        net = SynapseNetV4()
        result = net.learn_event(
            [
                "v:V_CELL_ON_0_0",
                "v:V_CELL_ON_0_1",
                "a:UP",
            ],
            {
                "v:V_CELL_ON_0_0": 1.0,
                "v:V_CELL_ON_0_1": 0.5,
                "a:UP": 1.0,
            },
            tick=1,
            context_anchors=("p:P_POS_0_0", "a:UP"),
        )
        self.assertIn("v:V_CELL_ON_0_0", result.g2_nodes)
        self.assertNotIn("v:V_CELL_ON_0_1", result.g2_nodes)
        self.assertEqual(result.g2_suppressed, 1)

    def test_gate2_lateral_inhibition_tiebreak(self):
        net = SynapseNetV4()
        result = net.learn_event(
            [
                "v:V_CELL_ON_0_0",
                "v:V_CELL_ON_0_1",
                "a:UP",
            ],
            {
                "v:V_CELL_ON_0_0": 1.0,
                "v:V_CELL_ON_0_1": 1.0,
                "a:UP": 1.0,
            },
            tick=1,
            context_anchors=("p:P_POS_0_0", "a:UP"),
        )
        self.assertTrue(result.tiebreak_triggered)
        self.assertIn("v:V_CELL_ON_0_0", result.g2_nodes)
        self.assertNotIn("v:V_CELL_ON_0_1", result.g2_nodes)

    def test_gate3_receptive_field_symmetry(self):
        net = SynapseNetV4()
        self.assertEqual(
            net.classify_rf_pair(
                "v:V_AGENT_0_0",
                "v:V_AGENT_0_1",
            ),
            "ALLOW",
        )
        self.assertEqual(
            net.classify_rf_pair(
                "v:V_AGENT_0_0",
                "v:V_CELL_OFF_0_0",
            ),
            "ALLOW",
        )
        self.assertEqual(
            net.classify_rf_pair(
                "v:V_AGENT_0_0",
                "a:UP",
            ),
            "RF_REJECT",
        )

    def test_gate3_corner_rf_size(self):
        self.assertEqual(
            SynapseNetV4().rf_size("v:V_AGENT_0_0"),
            16,
        )

    def test_gate3_edge_rf_size(self):
        self.assertEqual(
            SynapseNetV4().rf_size("v:V_AGENT_0_5"),
            24,
        )

    def test_gate3_internal_rf_size(self):
        self.assertEqual(
            SynapseNetV4().rf_size("v:V_AGENT_5_5"),
            36,
        )

    def test_rf_asymmetric_reject_zero(self):
        net = SynapseNetV4()
        self.assertEqual(
            net.classify_rf_pair(
                "v:V_AGENT_0_0",
                "v:V_CELL_OFF_0_0",
            ),
            "ALLOW",
        )
        self.assertEqual(
            net.classify_rf_pair(
                "a:UP",
                "p:P_POS_0_0",
            ),
            "RF_REJECT",
        )
        self.assertEqual(net.rf_asymmetric_rejected_total, 0)

    def test_context_record_write(self):
        net = SynapseNetV4()
        result = net.learn_event(
            [
                "p:P_POS_0_0",
                "p:P_RES_MOVED",
                "a:UP",
                "v:V_AGENT_0_0",
                "v:V_AGENT_5_5",
            ],
            {
                "p:P_POS_0_0": 0.5,
                "p:P_RES_MOVED": 1.0,
                "a:UP": 0.9,
                "v:V_AGENT_0_0": 0.8,
                "v:V_AGENT_5_5": 0.7,
            },
            tick=1,
        )
        self.assertNotIn("p:P_POS_0_0", result.g2_nodes)
        self.assertEqual(result.context_created, 5)
        self.assertTrue(all(size == 4 for size in result.context_sizes))
        contexts = [
            record.context
            for records in net.by_anchor.values()
            for record in records.values()
        ]
        self.assertTrue(any("p:P_POS_0_0" in context for context in contexts))

    def test_context_record_query(self):
        net = SynapseNetV4()
        net.learn_event(
            [
                "p:P_POS_0_0",
                "p:P_RES_MOVED",
                "a:UP",
                "v:V_AGENT_0_0",
                "v:V_AGENT_5_5",
            ],
            {
                "p:P_POS_0_0": 0.5,
                "p:P_RES_MOVED": 1.0,
                "a:UP": 0.9,
                "v:V_AGENT_0_0": 0.8,
                "v:V_AGENT_5_5": 0.7,
            },
            tick=1,
        )
        result = net.query_context("p:P_POS_0_0", "a:UP", count=2)
        self.assertTrue(result.matched_record_count >= 2)
        self.assertEqual(
            set(result.expected),
            {"v:V_AGENT_0_0", "v:V_AGENT_5_5"},
        )
        self.assertFalse(result.empty_candidate)

    def test_context_record_memory_cap(self):
        net = SynapseNetV4(max_context_records=2)
        with self.assertRaises(V4Error) as caught:
            net.learn_event(
                [
                    "p:P_POS_0_0",
                    "p:P_RES_MOVED",
                    "a:UP",
                    "v:V_AGENT_0_0",
                    "v:V_AGENT_5_5",
                ],
                {
                    "p:P_POS_0_0": 0.5,
                    "p:P_RES_MOVED": 1.0,
                    "a:UP": 0.9,
                    "v:V_AGENT_0_0": 0.8,
                    "v:V_AGENT_5_5": 0.7,
                },
                tick=1,
            )
        self.assertEqual(caught.exception.code, "CONTEXT_CAP_HIT")

    def test_query_performance(self):
        net = SynapseNetV4()
        net.learn_event(
            [
                "p:P_POS_0_0",
                "p:P_RES_MOVED",
                "a:UP",
                "v:V_AGENT_0_0",
                "v:V_AGENT_5_5",
            ],
            {
                "p:P_POS_0_0": 0.5,
                "p:P_RES_MOVED": 1.0,
                "a:UP": 0.9,
                "v:V_AGENT_0_0": 0.8,
                "v:V_AGENT_5_5": 0.7,
            },
            tick=1,
        )
        start = time.perf_counter()
        for _ in range(1000):
            net.query_context("p:P_POS_0_0", "a:UP", count=2)
        average = (time.perf_counter() - start) / 1000
        self.assertLessEqual(average, 0.010)

    def test_gate1_skip_statistics(self):
        net = SynapseNetV4()
        net.learn_event(
            ["v:V_CELL_ON_0_0", "a:UP"],
            {"v:V_CELL_ON_0_0": 1.0, "a:UP": 1.0},
            tick=1,
        )
        net.learn_event(
            [
                "p:P_POS_0_0",
                "a:UP",
                "v:V_CELL_ON_0_0",
            ],
            {
                "p:P_POS_0_0": 1.0,
                "a:UP": 0.9,
                "v:V_CELL_ON_0_0": 0.8,
            },
            tick=2,
        )
        net.learn_event(
            ["v:V_CELL_ON_0_1", "v:V_CELL_ON_0_2"],
            {
                "v:V_CELL_ON_0_1": 1.0,
                "v:V_CELL_ON_0_2": 0.9,
            },
            tick=3,
        )
        self.assertEqual(net.gate_ticks, 3)
        self.assertEqual(net.skip_ticks, 2)

    def test_l0base_cross_modal_edges_zero(self):
        net = SynapseNetV4()
        net.learn_event(
            [
                "p:P_POS_0_0",
                "p:P_RES_MOVED",
                "a:UP",
                "a:DOWN",
                "v:V_AGENT_0_0",
                "v:V_CELL_OFF_0_0",
            ],
            {
                "p:P_POS_0_0": 0.5,
                "p:P_RES_MOVED": 1.0,
                "a:UP": 0.8,
                "a:DOWN": 0.7,
                "v:V_AGENT_0_0": 0.6,
                "v:V_CELL_OFF_0_0": 0.4,
            },
            tick=1,
            context_anchors=("p:P_POS_0_0", "a:UP"),
        )
        self.assertEqual(net.cross_modal_base_edge_count(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
