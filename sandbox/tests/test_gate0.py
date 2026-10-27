"""Step 4 unit tests: startup guard + Gate 0.0 chain build."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sandbox.canonical import l0_state_hash
from sandbox.gate0 import build_chain, build_gate0, edge_strengths, support_set
from sandbox.l0_handle import HaltError, L0Handle
from sandbox.startup_guard import CODE_HASH_FULL, verify_vendor

# A.7 state golden full hashes (fixtures, not Gate 0.0 baseline)
V1 = "0ba0398e55e35e4e79d1d8ff992fc1763fcfb91c664876f95b2fd25508709d75"
V2 = "e1c145be0271b24680b13c19b7345ed47e91914eb4a163f42ab2b29ba89b371b"
V3 = "369397dffae36aa8b0ab041e406041a782d62f99ff3700fcf2b25e090cda93ae"
V4 = "a21b713c16986c15b4d36b02c2211d1ceef70ddcbbf91775c19b8be3d1553eb4"
CONFIG_G0 = "f4f85ccd8a2168fd3b3d773e362e15eb1fa58c2a466b081b231dd1b99f754190"


class StartupGuardTests(unittest.TestCase):
    def test_startup_guard_pass(self):
        self.assertEqual(verify_vendor(), CODE_HASH_FULL)

    def test_startup_guard_fail(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fake_v3.py"
            p.write_text("# not the vendored v3\n", encoding="utf-8")
            with self.assertRaises(HaltError) as cm:
                verify_vendor(p)
            self.assertEqual(cm.exception.code, "CODE_HASH_MISMATCH")


class Gate0BuildTests(unittest.TestCase):
    def test_build_clock_zero(self):
        h = L0Handle()
        build_chain(h)
        self.assertEqual(h.get_clock(), 0.0)

    def test_build_edges_count_one(self):
        h = L0Handle()
        build_chain(h)
        snap = h.state_snapshot()
        self.assertEqual(len(snap["nodes"]), 64)
        self.assertEqual(len(snap["connections"]), 63)
        self.assertTrue(all(r["count"] == 1 for r in snap["connections"].values()))
        strengths = edge_strengths(snap)
        self.assertTrue(all(abs(s - 1.0) < 1e-12 for s in strengths.values()))

    def test_activate_chain_decay(self):
        h = L0Handle()
        build_chain(h)
        acts = h.activate("N0")
        for k in range(0, 8):
            self.assertAlmostEqual(acts[f"N{k}"], 0.9 ** k, places=12)

    def test_support_set_size(self):
        h = L0Handle()
        build_chain(h)
        self.assertEqual(len(support_set(h.activate("N0"))), 7)

    def test_baseline_hash_generated(self):
        result = build_gate0()
        baseline = result["baseline_hash"]
        self.assertEqual(len(baseline), 64)
        self.assertNotIn(baseline, {V1, V2, V3, V4})

    def test_baseline_hash_stable(self):
        h = L0Handle()
        build_chain(h)
        a = l0_state_hash(h.state_snapshot())
        b = l0_state_hash(h.state_snapshot())
        self.assertEqual(a, b)

    def test_l0_config_hash_baseline(self):
        self.assertEqual(build_gate0()["config_hash"], CONFIG_G0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
