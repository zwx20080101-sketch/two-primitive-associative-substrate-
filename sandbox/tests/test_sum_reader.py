"""Gate 3′ Q3C SUM reader tests."""

from __future__ import annotations

import unittest

from sandbox.sum_reader import edge_in_window, sum_expected


class SumReaderTests(unittest.TestCase):
    def test_sum_uses_raw_counts_and_adds_sources(self):
        connections = {
            ("A_UP", "V_A"): {"count": 3, "last_seen": 10},
            ("P_POS_1_1", "V_A"): {"count": 2, "last_seen": 10},
            ("P_POS_1_1", "V_B"): {"count": 4, "last_seen": 10},
            ("A_UP", "V_C"): {"count": 1, "last_seen": 10},
        }
        expected, scores = sum_expected(
            connections=connections,
            visual_nodes=["V_A", "V_B", "V_C"],
            p_node="P_POS_1_1",
            action_node="A_UP",
            tick=10,
            window=100,
            count=2,
        )
        self.assertEqual(scores, {"V_A": 5, "V_B": 4, "V_C": 1})
        self.assertEqual(expected, {"V_A", "V_B"})

    def test_window_boundary_is_inclusive(self):
        connections = {
            ("P_POS_1_1", "V_A"): {"count": 2, "last_seen": 8},
        }
        self.assertTrue(
            edge_in_window(
                connections, "P_POS_1_1", "V_A", tick=10, window=2
            )
        )

    def test_old_edge_is_excluded(self):
        connections = {
            ("P_POS_1_1", "V_A"): {"count": 9, "last_seen": 7},
            ("P_POS_1_1", "V_B"): {"count": 1, "last_seen": 8},
        }
        expected, scores = sum_expected(
            connections=connections,
            visual_nodes=["V_A", "V_B"],
            p_node="P_POS_1_1",
            action_node="A_UP",
            tick=10,
            window=2,
            count=1,
        )
        self.assertEqual(scores, {"V_A": 0, "V_B": 1})
        self.assertEqual(expected, {"V_B"})

    def test_infinite_window_ignores_last_seen(self):
        connections = {
            ("P_POS_1_1", "V_A"): {"count": 9, "last_seen": -100},
        }
        expected, _scores = sum_expected(
            connections=connections,
            visual_nodes=["V_A", "V_B"],
            p_node="P_POS_1_1",
            action_node="A_UP",
            tick=10,
            window=None,
            count=1,
        )
        self.assertEqual(expected, {"V_A"})

    def test_zero_score_tie_breaks_by_node_id(self):
        expected, scores = sum_expected(
            connections={},
            visual_nodes=["V_Z", "V_A", "V_M"],
            p_node="P_POS_0_0",
            action_node="A_UP",
            tick=1,
            window=100,
            count=2,
        )
        self.assertEqual(scores, {"V_Z": 0, "V_A": 0, "V_M": 0})
        self.assertEqual(expected, {"V_A", "V_M"})

    def test_reader_does_not_mutate_connections(self):
        connections = {
            ("P_POS_1_1", "V_A"): {"count": 2, "last_seen": 10},
        }
        before = {
            key: dict(value)
            for key, value in connections.items()
        }
        sum_expected(
            connections=connections,
            visual_nodes=["V_A"],
            p_node="P_POS_1_1",
            action_node="A_UP",
            tick=10,
            window=100,
            count=1,
        )
        self.assertEqual(connections, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
