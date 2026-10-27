"""Step 1-2 unit tests: canonical_state + state/config golden vectors."""

from __future__ import annotations

import unittest

from sandbox.canonical import (
    canonical_json,
    canonical_state,
    l0_config_hash,
    l0_state_hash,
)

# A.7.3 canonical payloads (verbatim)
PAYLOAD_V1 = '{"clock":0.0,"connections":[],"nodes":{}}'
PAYLOAD_V2 = (
    '{"clock":0.0,"connections":[["N0","N1",1,0.0]],'
    '"nodes":{"N0":{"appear_count":1,"first_seen":0.0,"last_seen":0.0},'
    '"N1":{"appear_count":1,"first_seen":0.0,"last_seen":0.0}}}'
)
PAYLOAD_V3 = (
    '{"clock":2.0,"connections":[["N0","N1",1,1.0],["N1","N2",2,2.0]],'
    '"nodes":{"N0":{"appear_count":1,"first_seen":1.0,"last_seen":1.0},'
    '"N1":{"appear_count":2,"first_seen":1.0,"last_seen":2.0},'
    '"N2":{"appear_count":1,"first_seen":2.0,"last_seen":2.0}}}'
)
PAYLOAD_V4 = (
    '{"clock":0.0,"connections":[["N0","N1",1,-2.0],["N1","N2",1,-1.0]],'
    '"nodes":{"N0":{"appear_count":1,"first_seen":-2.0,"last_seen":-2.0},'
    '"N1":{"appear_count":2,"first_seen":-2.0,"last_seen":-1.0},'
    '"N2":{"appear_count":1,"first_seen":-1.0,"last_seen":-1.0}}}'
)

STATE_CASES = [
    ("V1", {"clock": 0.0, "nodes": {}, "connections": {}}, PAYLOAD_V1,
     "0ba0398e55e35e4e79d1d8ff992fc1763fcfb91c664876f95b2fd25508709d75"),
    ("V2", {
        "clock": 0.0,
        "nodes": {
            "N0": {"first_seen": 0.0, "last_seen": 0.0, "appear_count": 1},
            "N1": {"first_seen": 0.0, "last_seen": 0.0, "appear_count": 1},
        },
        "connections": {("N0", "N1"): {"count": 1, "last_seen": 0.0}},
    }, PAYLOAD_V2,
     "e1c145be0271b24680b13c19b7345ed47e91914eb4a163f42ab2b29ba89b371b"),
    ("V3", {
        "clock": 2.0,
        "nodes": {
            "N0": {"first_seen": 1.0, "last_seen": 1.0, "appear_count": 1},
            "N1": {"first_seen": 1.0, "last_seen": 2.0, "appear_count": 2},
            "N2": {"first_seen": 2.0, "last_seen": 2.0, "appear_count": 1},
        },
        "connections": {
            ("N0", "N1"): {"count": 1, "last_seen": 1.0},
            ("N1", "N2"): {"count": 2, "last_seen": 2.0},
        },
    }, PAYLOAD_V3,
     "369397dffae36aa8b0ab041e406041a782d62f99ff3700fcf2b25e090cda93ae"),
    ("V4", {
        "clock": 0.0,
        "nodes": {
            "N0": {"first_seen": -2.0, "last_seen": -2.0, "appear_count": 1},
            "N1": {"first_seen": -2.0, "last_seen": -1.0, "appear_count": 2},
            "N2": {"first_seen": -1.0, "last_seen": -1.0, "appear_count": 1},
        },
        "connections": {
            ("N0", "N1"): {"count": 1, "last_seen": -2.0},
            ("N1", "N2"): {"count": 1, "last_seen": -1.0},
        },
    }, PAYLOAD_V4,
     "a21b713c16986c15b4d36b02c2211d1ceef70ddcbbf91775c19b8be3d1553eb4"),
]

CONFIG_CASES = [
    ("C-g0", 0.0, "f4f85ccd8a2168fd3b3d773e362e15eb1fa58c2a466b081b231dd1b99f754190"),
    ("C-g0.1", 0.1, "a6cf81bdfb2a449350a5ce7ef993c6e2afddd0b802ca39a5dee3a054accce340"),
    ("C-g0.100001", 0.100001,
     "e8e84b4ce8daa9d79b50f0b9cd331c171befd914671bf033b264eb350f1d366e"),
]


class CanonicalStateTests(unittest.TestCase):
    def test_payload_and_hash_golden(self):
        for name, snap, payload, full in STATE_CASES:
            with self.subTest(name=name):
                self.assertEqual(canonical_json(canonical_state(snap)), payload)
                self.assertEqual(l0_state_hash(snap), full)

    def test_idempotent(self):
        for name, snap, _, _ in STATE_CASES:
            with self.subTest(name=name):
                a = canonical_json(canonical_state(snap))
                b = canonical_json(canonical_state(snap))
                self.assertEqual(a, b)

    def test_insertion_order_independent(self):
        # Same content, different insertion order for nodes and connections.
        snap = {
            "clock": 2.0,
            "nodes": {
                "N2": {"last_seen": 2.0, "appear_count": 1, "first_seen": 2.0},
                "N0": {"last_seen": 1.0, "first_seen": 1.0, "appear_count": 1},
                "N1": {"appear_count": 2, "last_seen": 2.0, "first_seen": 1.0},
            },
            "connections": {
                ("N1", "N2"): {"last_seen": 2.0, "count": 2},
                ("N0", "N1"): {"count": 1, "last_seen": 1.0},
            },
        }
        self.assertEqual(canonical_json(canonical_state(snap)), PAYLOAD_V3)

    def test_empty_connections_is_list(self):
        payload = canonical_json(canonical_state(STATE_CASES[0][1]))
        self.assertIn('"connections":[]', payload)
        self.assertNotIn('"connections":null', payload)
        self.assertNotIn('"connections":{}', payload)

    def test_node_key_order_is_canonical(self):
        payload = canonical_json(canonical_state(STATE_CASES[1][1]))
        self.assertIn(
            '"N0":{"appear_count":1,"first_seen":0.0,"last_seen":0.0}',
            payload,
        )


class ConfigHashTests(unittest.TestCase):
    def test_config_golden(self):
        for name, g, full in CONFIG_CASES:
            with self.subTest(name=name):
                self.assertEqual(l0_config_hash(g, 0.9, 0.0), full)

    def test_quantization(self):
        # 0.1000004 -> 0.1, same as C-g0.1
        self.assertEqual(
            l0_config_hash(0.1000004, 0.9, 0.0),
            CONFIG_CASES[1][2],
        )
        # 0.100001 stays distinct
        self.assertEqual(
            l0_config_hash(0.100001, 0.9, 0.0),
            CONFIG_CASES[2][2],
        )

    def test_reject_non_finite(self):
        import math
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    l0_config_hash(bad, 0.9, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
