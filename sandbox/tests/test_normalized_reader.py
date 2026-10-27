"""Gate 3′ Q3C-v2 normalized reader tests."""

from __future__ import annotations

import math
import unittest

from sandbox.normalized_reader import (
    active_statistics,
    expected_for_formula,
    jaccard,
    source_visual_counts,
)


class NormalizedReaderTests(unittest.TestCase):
    def test_weighted_degree_uses_count_sum(self):
        connections = {
            ("P_POS_1_1", "V_A"): {"count": 2, "last_seen": 10},
            ("A_UP", "V_A"): {"count": 3, "last_seen": 10},
            ("A_UP", "V_B"): {"count": 4, "last_seen": 10},
            ("V_C", "V_D"): {"count": 5, "last_seen": 10},
        }
        edges, degree, n_edges = active_statistics(
            connections, tick=10, window=None
        )
        self.assertEqual(n_edges, 4)
        self.assertEqual(degree["V_A"], 5)
        self.assertEqual(degree["A_UP"], 7)
        self.assertEqual(
            source_visual_counts(edges, "A_UP", {"V_A", "V_B"}),
            {"V_A": 3, "V_B": 4},
        )

    def test_window_filters_before_idf_statistics(self):
        connections = {
            ("P_POS_1_1", "V_A"): {"count": 9, "last_seen": 7},
            ("P_POS_1_1", "V_B"): {"count": 1, "last_seen": 8},
        }
        edges, degree, n_edges = active_statistics(
            connections, tick=10, window=2
        )
        self.assertEqual(len(edges), 1)
        self.assertEqual(n_edges, 1)
        self.assertEqual(degree, {"P_POS_1_1": 1, "V_B": 1})

    def test_tfidf_mul_exact_formula(self):
        expected, scores, empty = expected_for_formula(
            formula="tfidf_mul",
            visual_nodes=["V_A"],
            p_counts={"V_A": 2},
            a_counts={"V_A": 3},
            weighted_degree={"V_A": 4},
            n_edges=5,
            count=1,
        )
        idf = math.log(6 / 5)
        self.assertEqual(scores["V_A"], 2 * 3 * idf * idf)
        self.assertEqual(expected, {"V_A"})
        self.assertFalse(empty)

    def test_pmi_approx_exact_formula(self):
        expected, scores, empty = expected_for_formula(
            formula="pmi_approx",
            visual_nodes=["V_A"],
            p_counts={"V_A": 2},
            a_counts={"V_A": 3},
            weighted_degree={"V_A": 4},
            n_edges=5,
            count=1,
        )
        self.assertEqual(scores["V_A"], 6 / 5)
        self.assertEqual(expected, {"V_A"})
        self.assertFalse(empty)

    def test_empty_positive_support_does_not_fill_zero_nodes(self):
        expected, scores, empty = expected_for_formula(
            formula="tfidf_mul",
            visual_nodes=["V_A", "V_B"],
            p_counts={"V_A": 2},
            a_counts={},
            weighted_degree={"V_A": 2, "V_B": 1},
            n_edges=1,
            count=2,
        )
        self.assertEqual(scores, {})
        self.assertEqual(expected, set())
        self.assertTrue(empty)

    def test_jaccard_extended_empty_convention(self):
        self.assertEqual(jaccard(set(), set()), 1.0)
        self.assertEqual(jaccard(set(), {"V_A"}), 0.0)
        self.assertEqual(jaccard({"V_A"}, {"V_A", "V_B"}), 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
