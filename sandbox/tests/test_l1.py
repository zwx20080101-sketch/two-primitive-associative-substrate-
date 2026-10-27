"""Gate 1 L1 implementation tests (11 required checks)."""

from __future__ import annotations

import random
import unittest

from sandbox.canonical import l0_state_hash
from sandbox.l1_loop import L1Runner, PRNG_SEED, _count
from sandbox.l1_world import (
    ACTIONS,
    V_COLLISION,
    World,
    a_node,
    all_nodes,
    p_coll,
    p_last_a,
    p_pos,
    p_res,
    p_stable,
    p_trail_new,
    proprio_nodes,
    seed_action,
    v_agent,
    v_cell_off,
    v_cell_on,
    v_trail,
)


class WorldTests(unittest.TestCase):
    def test_world_state_boundary(self):
        w = World(start=(0, 0))
        st = w.step("UP")
        self.assertEqual(st["result"], "BLOCKED")
        self.assertTrue(st["collision"])
        self.assertEqual(w.pos, (0, 0))
        self.assertIn(V_COLLISION, st["visual"])

        st2 = w.step("RIGHT")
        self.assertEqual(st2["result"], "MOVED")
        self.assertEqual(w.pos, (1, 0))

    def test_visual_event_encoding(self):
        w = World(start=(0, 0))
        init = w.initial_visual()
        self.assertIn(v_agent(0, 0), init)
        self.assertIn(v_cell_on(0, 0), init)
        self.assertNotIn(v_trail(0, 0), init)
        self.assertNotIn(V_COLLISION, init)

        st = w.step("RIGHT")
        self.assertIn(v_agent(1, 0), st["visual"])
        self.assertIn(v_cell_off(0, 0), st["visual"])
        self.assertIn(v_cell_on(1, 0), st["visual"])
        self.assertIn(v_trail(1, 0), st["visual"])

        st2 = w.step("LEFT")
        self.assertEqual(w.pos, (0, 0))
        self.assertNotIn(v_trail(0, 0), st2["visual"])

        st3 = w.step("RIGHT")
        self.assertNotIn(v_trail(1, 0), st3["visual"])

    def test_proprio_encoding(self):
        w = World(start=(0, 0))
        st = w.step("RIGHT")
        p = proprio_nodes(w.pos, "RIGHT", st["result"], st["collision"],
                          st["trail_new"], st["stable"])
        self.assertIn(p_pos(1, 0), p)
        self.assertIn(p_last_a("RIGHT"), p)
        self.assertIn(p_res("MOVED"), p)
        self.assertIn(p_coll(False), p)
        self.assertIn(p_trail_new(True), p)
        self.assertIn(p_stable(False), p)

        p0 = proprio_nodes((0, 0), None, "STAYED", False, False, True)
        self.assertIn(p_pos(0, 0), p0)
        self.assertIn(p_res("STAYED"), p0)
        self.assertIn(p_coll(False), p0)
        self.assertIn(p_trail_new(False), p0)
        self.assertIn(p_stable(True), p0)
        self.assertFalse(any(n.startswith("P_LAST_A_") for n in p0))


class LoopTests(unittest.TestCase):
    def test_action_source_prng(self):
        a = L1Runner()
        b = L1Runner()
        sa = [a.step()["action"] for _ in range(11)]
        sb = [b.step()["action"] for _ in range(11)]
        self.assertEqual(sa, sb)
        self.assertEqual(sa[0], "STAY")
        self.assertEqual(len(sa), 11)
        # Independent check: PRNG starts consuming at t=1.
        r = random.Random(PRNG_SEED)
        self.assertEqual(sa[1:], [r.choice(ACTIONS) for _ in range(10)])

    def test_self_window_learn(self):
        r = L1Runner()
        rec = r.step()
        self.assertEqual(rec["window_type"], "SELF")
        self.assertEqual(rec["action"], "STAY")
        self.assertEqual(rec["action_source"], "INIT")
        self.assertIn(a_node("STAY"), rec["window_nodes"])
        self.assertIn(v_agent(0, 0), rec["window_nodes"])
        self.assertIn(v_cell_on(0, 0), rec["window_nodes"])
        self.assertFalse(any(n.startswith("P_LAST_A_") for n in rec["proprio"]))
        self.assertGreater(rec["edge_count"], 0)

    def test_external_window_learn(self):
        r = L1Runner()
        r.run(51)
        ext = [x for x in r.m6 if x["tick"] == 50]
        self.assertEqual(len(ext), 1)
        self.assertTrue(ext[0]["a_deg"])

    def test_no_mixed_window(self):
        r = L1Runner()
        r.run(51)
        snap = r.handle.state_snapshot()
        for a in ACTIONS:
            self.assertEqual(_count(snap, "P_EXT_1", a_node(a)), 0)

    def test_single_write_point(self):
        r = L1Runner()
        calls = []
        orig = r.handle.learn

        def wrapped(event, t=None):
            calls.append(t)
            return orig(event, t=t)

        r.handle.learn = wrapped
        for _ in range(5):
            rec = r.step()
            self.assertEqual(rec["writes"], 1)
            self.assertIn(rec["write_owner"], ("SELF", "EXTERNAL"))
        self.assertEqual(len(r.records), 5)
        self.assertEqual(len(calls), 5)

    def test_gate1_baseline(self):
        r = L1Runner()
        snap = r.handle.state_snapshot()
        self.assertEqual(len(snap["nodes"]), len(all_nodes()))
        self.assertEqual(len(snap["connections"]), 0)
        self.assertEqual(r.baseline, l0_state_hash(snap))
        before = r.baseline
        rec = r.step()
        self.assertGreater(rec["edge_count"], 0)
        self.assertNotEqual(rec["l0_state_hash"], before)


class SeedTests(unittest.TestCase):
    def test_seed_action_t0(self):
        self.assertEqual(seed_action((0, 0), None), {p_pos(0, 0): 1.0})

    def test_seed_action_t1(self):
        s = seed_action((0, 1), "RIGHT")
        self.assertEqual(s[p_pos(0, 1)], 1.0)
        self.assertEqual(s[p_last_a("RIGHT")], 1.0)
        self.assertEqual(s[a_node("RIGHT")], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
