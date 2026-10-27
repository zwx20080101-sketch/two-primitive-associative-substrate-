"""Eight new V5-v2 inverse-retrieval tests."""

from __future__ import annotations

import unittest

from sandbox.synapse_net_v5 import AssemblyRecord
from sandbox.synapse_net_v5_v2 import SynapseNetV5V2
from sandbox.synapse_net_v4 import ContextRecord, _canonical_context


def _add_record(
    net: SynapseNetV5V2,
    anchor: str,
    context: set[str],
    count: int,
    last_seen: int,
) -> None:
    key = _canonical_context(context)
    record = ContextRecord(
        anchor=anchor,
        context=frozenset(context),
        context_key=key,
        count=count,
        last_seen=last_seen,
    )
    net.by_anchor.setdefault(anchor, {})[key] = record
    net.context_record_count += 1


class SynapseNetV5V2RetrievalTests(unittest.TestCase):
    def test_inverse_retrieval_exact_position(self):
        net = SynapseNetV5V2()
        p_node = "p:P_POS_0_0"
        _add_record(
            net,
            "v:V_AGENT_0_0",
            {p_node, "a:UP", "v:V_AGENT_0_0"},
            1,
            1,
        )
        result = net.retrieve_action(
            p_node,
            {"v:V_AGENT_0_0"},
            current_tick=2,
        )
        self.assertEqual(result.retrieved_action, "a:UP")
        self.assertEqual(result.jaccard, 1.0)

    def test_inverse_retrieval_visual_jaccard(self):
        net = SynapseNetV5V2()
        p_node = "p:P_POS_0_0"
        _add_record(
            net,
            "v:V_AGENT_0_0",
            {
                p_node,
                "a:DOWN",
                "v:V_AGENT_0_0",
                "v:V_CELL_ON_0_0",
            },
            1,
            1,
        )
        result = net.retrieve_action(
            p_node,
            {"v:V_AGENT_0_0"},
            current_tick=2,
        )
        self.assertAlmostEqual(result.jaccard, 0.5, places=12)
        self.assertEqual(result.retrieved_action, "a:DOWN")

    def test_inverse_retrieval_macro_expansion(self):
        net = SynapseNetV5V2()
        members = frozenset({
            "v:V_AGENT_0_0",
            "v:V_CELL_ON_0_0",
        })
        net.assemblies["m:A_1"] = AssemblyRecord(
            "m:A_1",
            members,
            3,
            1,
        )
        p_node = "p:P_POS_0_0"
        _add_record(
            net,
            "m:A_1",
            {p_node, "a:UP", "m:A_1"},
            1,
            1,
        )
        result = net.retrieve_action(
            p_node,
            set(members),
            current_tick=2,
        )
        self.assertEqual(result.jaccard, 1.0)
        self.assertEqual(result.retrieved_action, "a:UP")

    def test_inverse_retrieval_tiebreak(self):
        net = SynapseNetV5V2()
        p_node = "p:P_POS_0_0"
        visuals = {"v:V_AGENT_0_0"}
        _add_record(
            net,
            "v:V_AGENT_0_0",
            {p_node, "a:UP", *visuals},
            5,
            2,
        )
        _add_record(
            net,
            "v:V_CELL_ON_0_0",
            {p_node, "a:DOWN", *visuals},
            1,
            4,
        )
        result = net.retrieve_action(
            p_node,
            visuals,
            current_tick=5,
        )
        self.assertTrue(result.tie_break_triggered)
        self.assertEqual(result.retrieved_action, "a:DOWN")

    def test_inverse_retrieval_no_history(self):
        result = SynapseNetV5V2().retrieve_action(
            "p:P_POS_0_0",
            {"v:V_AGENT_0_0"},
            current_tick=1,
        )
        self.assertIsNone(result.retrieved_action)
        self.assertEqual(result.candidate_records, 0)

    def test_inverse_retrieval_does_not_inject_candidates(self):
        net = SynapseNetV5V2()
        p_node = "p:P_POS_0_0"
        net.learn_event(
            [p_node, "a:UP", "v:V_AGENT_0_0"],
            {
                p_node: 1.0,
                "a:UP": 0.9,
                "v:V_AGENT_0_0": 0.8,
            },
            tick=1,
            context_anchors=(p_node, "a:UP"),
        )
        actions = {
            node
            for records in net.by_anchor.values()
            for record in records.values()
            for node in record.context
            if node.startswith("a:")
        }
        self.assertEqual(actions, {"a:UP"})

    def test_query_before_write(self):
        net = SynapseNetV5V2()
        p_node = "p:P_POS_0_0"
        visuals = {
            "v:V_AGENT_0_0",
            "v:V_CELL_ON_0_0",
        }
        before = net.retrieve_action(
            p_node,
            visuals,
            current_tick=1,
        )
        self.assertIsNone(before.retrieved_action)
        net.learn_event(
            [p_node, "a:UP", *sorted(visuals), "v:V_TRAIL_0_0"],
            {
                p_node: 0.5,
                "a:UP": 0.5,
                "v:V_AGENT_0_0": 1.0,
                "v:V_CELL_ON_0_0": 0.9,
                "v:V_TRAIL_0_0": 0.4,
            },
            tick=1,
            context_anchors=(p_node, "a:UP"),
        )
        same_tick = net.retrieve_action(
            p_node,
            visuals,
            current_tick=1,
        )
        self.assertIsNone(same_tick.retrieved_action)
        next_tick = net.retrieve_action(
            p_node,
            visuals,
            current_tick=2,
        )
        self.assertEqual(next_tick.retrieved_action, "a:UP")

    def test_p_t_not_p_t_minus_1(self):
        net = SynapseNetV5V2()
        p_t = "p:P_POS_0_1"
        p_previous = "p:P_POS_0_0"
        _add_record(
            net,
            "v:V_AGENT_0_1",
            {p_t, "a:LEFT", "v:V_AGENT_0_1"},
            1,
            1,
        )
        current = net.retrieve_action(
            p_t,
            {"v:V_AGENT_0_1"},
            current_tick=2,
        )
        previous = net.retrieve_action(
            p_previous,
            {"v:V_AGENT_0_1"},
            current_tick=2,
        )
        self.assertEqual(current.retrieved_action, "a:LEFT")
        self.assertIsNone(previous.retrieved_action)


if __name__ == "__main__":
    unittest.main(verbosity=2)
