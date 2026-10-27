"""Step 3 unit tests: L0Handle ownership and L4-only inhibition writes."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from sandbox.canonical import l0_config_hash, l0_state_hash
from sandbox.l0_handle import HaltError, L0Handle


class L0HandleTests(unittest.TestCase):
    def test_set_inhibition_l4_ok(self):
        h = L0Handle()
        ret = h.set_inhibition("L4", 0.1)
        self.assertEqual(ret, 0.1)
        self.assertEqual(h.get_inhibition(), 0.1)

    def test_set_inhibition_non_l4_halt(self):
        h = L0Handle()
        with self.assertRaises(HaltError) as cm:
            h.set_inhibition("L3", 0.1)
        self.assertEqual(cm.exception.code, "ILLEGAL_INHIBITION_WRITE")
        self.assertEqual(h.get_inhibition(), 0.0)

    def test_set_inhibition_quantize(self):
        h = L0Handle()
        h.set_inhibition("L4", 0.1000004)
        self.assertEqual(h.get_inhibition(), 0.1)
        h.set_inhibition("L4", -0.0)
        self.assertEqual(h.get_inhibition(), 0.0)

    def test_set_inhibition_no_state_change(self):
        h = L0Handle()
        h.learn(["A", "B"], t=0)
        before = l0_state_hash(h.state_snapshot())
        h.set_inhibition("L4", 0.1)
        after = l0_state_hash(h.state_snapshot())
        self.assertEqual(before, after)
        self.assertNotEqual(
            l0_config_hash(0.0, 0.9),
            l0_config_hash(h.get_inhibition(), 0.9),
        )

    def test_bare_net_not_exposed(self):
        h = L0Handle()
        self.assertFalse(hasattr(h, "net"))
        self.assertFalse(hasattr(h, "_net"))

    def test_learn_activate_forwarding(self):
        h = L0Handle()
        h.learn(["A", "B"], t=0)
        acts = h.activate("A")
        self.assertEqual(acts["A"], 1.0)
        self.assertEqual(acts["B"], 0.9)

    def test_get_clock(self):
        h = L0Handle()
        h.learn(["A", "B"], t=5)
        self.assertEqual(h.get_clock(), 5.0)

    def test_non_finite_rejected(self):
        h = L0Handle()
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    h.set_inhibition("L4", bad)

    def test_no_illegal_inhibition_assignment(self):
        """Static rule: exactly one `.inhibition =` in non-vendor Python."""
        root = Path(__file__).resolve().parents[1]
        hits = []
        pattern = re.compile(r"\.inhibition\s*=")
        for path in sorted(root.rglob("*.py")):
            if "vendor" in path.parts or "tests" in path.parts:
                continue
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if pattern.search(line):
                    hits.append((path, lineno, line.strip()))
        self.assertEqual(len(hits), 1, hits)
        path, _, line = hits[0]
        self.assertEqual(path.name, "l0_handle.py")
        self.assertIn("self.__net.inhibition = g", line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
