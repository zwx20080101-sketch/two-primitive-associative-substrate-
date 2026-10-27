"""Gate 2 SpineFSM implementation tests (10 required checks)."""

from __future__ import annotations

import unittest

from sandbox.canonical import l0_state_hash
from sandbox.gate2_loop import Gate2Runner
from sandbox.l1_world import ACTIONS, all_nodes
from sandbox.spine_fsm import CYCLE, SpineFSM, action_from_r2


class SpineFSMTests(unittest.TestCase):
    def test_spine_fsm_s1_uniform(self):
        f = SpineFSM()
        counts = {a: 0 for a in ACTIONS}
        for t in range(1, 201):
            counts[f.next_action(t)["action"]] += 1
        self.assertTrue(all(c > 0 for c in counts.values()))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 20)

    def test_spine_fsm_s2_inertia(self):
        f = SpineFSM()
        recs = [f.next_action(t) for t in range(0, 601)]
        s2 = [r for r in recs if r["stage"] == "S2"]
        self.assertEqual(len(s2), 400)
        ratio = sum(1 for r in s2 if not r["r2_used"]) / 400
        self.assertGreaterEqual(ratio, 0.65)
        self.assertLessEqual(ratio, 0.75)

    def test_spine_fsm_s3_cycle(self):
        f = SpineFSM()
        recs = [f.next_action(t) for t in range(0, 1001)]
        s3 = [r for r in recs if r["stage"] == "S3"]
        self.assertEqual(len(s3), 400)
        cycle_ratio = sum(1 for r in s3 if not r["r2_used"]) / 400
        self.assertGreaterEqual(cycle_ratio, 0.85)
        self.assertLessEqual(cycle_ratio, 0.95)
        # Cycle branch produces exactly the pre-registered cycle.
        for r in s3:
            if not r["r2_used"]:
                t = r["tick"]
                self.assertEqual(r["action"], CYCLE[(t - 601) % 4])

    def test_prng_2_per_tick(self):
        f = SpineFSM()
        for t in range(0, 1001):
            before = f.draws
            f.next_action(t)
            self.assertEqual(f.draws - before, 0 if t == 0 else 2)
        self.assertEqual(f.draws, 2000)
        self.assertEqual(f.stats["INIT"]["ticks"], 1)
        self.assertEqual(f.stats["S1"]["ticks"], 200)
        self.assertEqual(f.stats["S2"]["ticks"], 400)
        self.assertEqual(f.stats["S3"]["ticks"], 400)

    def test_prng_mapping(self):
        ACT = ["UP", "DOWN", "LEFT", "RIGHT", "STAY"]
        self.assertEqual(action_from_r2(0.0), ACT[0])
        self.assertEqual(action_from_r2(0.1999), ACT[0])
        self.assertEqual(action_from_r2(0.2), ACT[1])
        self.assertEqual(action_from_r2(0.999999), ACT[4])

    def test_t0_init_no_prng(self):
        f = SpineFSM()
        r = f.next_action(0)
        self.assertEqual(r["action"], "STAY")
        self.assertEqual(r["stage"], "INIT")
        self.assertEqual(f.draws, 0)

    def test_s1_prng_waste(self):
        f = SpineFSM()
        for t in range(1, 201):
            f.next_action(t)
        self.assertEqual(f.draws, 400)
        self.assertEqual(f.stats["S1"]["waste"], 200)
        self.assertEqual(f.stats["S1"]["effective"], 200)


class Gate2RunnerTests(unittest.TestCase):
    def test_single_write_point(self):
        r = Gate2Runner()
        calls = []
        orig = r.handle.learn

        def wrapped(event, t=None):
            calls.append(t)
            return orig(event, t=t)

        r.handle.learn = wrapped
        for _ in range(5):
            rec = r.step()
            self.assertEqual(rec["writes"], 1)
            self.assertEqual(rec["write_owner"], "Heartbeat")
            self.assertEqual(rec["window_type"], "SELF")
        self.assertEqual(len(calls), 5)

    def test_gate2_baseline(self):
        r = Gate2Runner()
        snap = r.handle.state_snapshot()
        self.assertEqual(len(snap["nodes"]), len(all_nodes()))
        self.assertEqual(len(snap["connections"]), 0)
        self.assertEqual(r.baseline, l0_state_hash(snap))
        rec = r.step()
        self.assertGreater(rec["edge_count"], 0)

    def test_l0_tick_monotone(self):
        r = Gate2Runner()
        recs = [r.step() for _ in range(5)]
        self.assertEqual([x["l0_tick"] for x in recs], [1, 2, 3, 4, 5])
        self.assertEqual(r.handle.get_clock(), 5.0)

    def test_g2_summary_a_stay_edges(self):
        # Regression: first 1001-tick run raised KeyError: 'A_STAY'.
        r = Gate2Runner()
        result = r.run(5)
        self.assertIn("G2-M2_A_STAY_edges", result["summary"])
        self.assertIsInstance(result["summary"]["G2-M2_A_STAY_edges"], int)


if __name__ == "__main__":
    unittest.main(verbosity=2)
