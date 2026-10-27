"""M1 modular topology tests. No world runs or Gate 2 replay."""

from __future__ import annotations

import unittest

from sandbox.l0_handle import HaltError
from sandbox.module_registry import (
    MODULE_ACTION,
    MODULE_BINDING,
    MODULE_PROPRIO,
    MODULE_VISUAL,
    MODULES,
    ModuleRegistry,
)


class ModuleRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = ModuleRegistry()

    def test_four_independent_instances_and_fixed_dictionaries(self):
        self.assertEqual(
            self.registry.node_count(MODULE_VISUAL), 402
        )
        self.assertEqual(
            self.registry.node_count(MODULE_ACTION), 5
        )
        self.assertEqual(
            self.registry.node_count(MODULE_PROPRIO), 114
        )
        self.assertEqual(
            self.registry.node_count(MODULE_BINDING), 521
        )
        handles = {
            id(self.registry._handles[module])
            for module in MODULES
        }
        self.assertEqual(len(handles), 4)

    def test_reserved_multimodal_namespaces_are_empty(self):
        self.assertEqual(
            self.registry.reserved_modalities,
            {"smell": "s:", "touch": "t:"},
        )
        self.assertNotIn("smell", self.registry.dictionaries)
        self.assertNotIn("touch", self.registry.dictionaries)

    def test_visual_rejects_action_node(self):
        with self.assertRaises(HaltError) as caught:
            self.registry.learn_visual(["a:UP"], tick=1)
        self.assertEqual(
            caught.exception.code,
            "MODULE_ISOLATION_VIOLATION",
        )

    def test_action_rejects_visual_node(self):
        with self.assertRaises(HaltError) as caught:
            self.registry.learn_action(
                ["v:V_AGENT_0_0", "a:UP"],
                tick=1,
            )
        self.assertEqual(
            caught.exception.code,
            "MODULE_ISOLATION_VIOLATION",
        )

    def test_proprio_rejects_binding_node(self):
        with self.assertRaises(HaltError) as caught:
            self.registry.learn_proprio(
                ["b:p:P_POS_0_0"],
                tick=1,
            )
        self.assertEqual(
            caught.exception.code,
            "MODULE_ISOLATION_VIOLATION",
        )

    def test_binding_rejects_raw_visual_node(self):
        with self.assertRaises(HaltError) as caught:
            self.registry.learn_binding(
                ["v:V_AGENT_0_0"],
                tick=1,
            )
        self.assertEqual(
            caught.exception.code,
            "BINDING_NAMESPACE_VIOLATION",
        )

    def test_binding_rejects_multiple_nodes_from_same_modality(self):
        with self.assertRaises(HaltError) as caught:
            self.registry.learn_binding(
                [
                    "b:v:V_AGENT_0_0",
                    "b:v:V_AGENT_1_1",
                ],
                tick=1,
            )
        self.assertEqual(
            caught.exception.code,
            "BINDING_NAMESPACE_VIOLATION",
        )

    def test_binding_rejects_unregistered_namespace_node(self):
        with self.assertRaises(HaltError) as caught:
            self.registry.learn_binding(
                ["b:v:V_NOT_IN_DICTIONARY"],
                tick=1,
            )
        self.assertEqual(
            caught.exception.code,
            "BINDING_NAMESPACE_VIOLATION",
        )

    def test_one_write_per_module_per_tick(self):
        self.registry.learn_visual(["v:V_AGENT_0_0"], tick=1)
        with self.assertRaises(HaltError) as caught:
            self.registry.learn_visual(["v:V_AGENT_0_1"], tick=1)
        self.assertEqual(
            caught.exception.code,
            "MODULE_WRITE_LIMIT_VIOLATION",
        )

    def test_action_self_transition(self):
        before = self.registry.snapshot(MODULE_ACTION)["nodes"]["a:UP"][
            "appear_count"
        ]
        self.registry.learn_action(["a:UP", "a:UP"], tick=1)
        snapshot = self.registry.snapshot(MODULE_ACTION)
        after = snapshot["nodes"]["a:UP"]["appear_count"]
        self.assertEqual(after, before + 1)
        self.assertEqual(snapshot["connections"], {})

    def test_module_connection_state_is_isolated(self):
        self.registry.learn_visual(
            [
                "v:V_AGENT_0_0",
                "v:V_CELL_ON_0_0",
            ],
            tick=1,
        )
        self.assertEqual(
            self.registry.connection_count(MODULE_VISUAL),
            1,
        )
        self.assertEqual(
            self.registry.connection_count(MODULE_ACTION),
            0,
        )
        self.assertEqual(
            self.registry.connection_count(MODULE_PROPRIO),
            0,
        )
        self.assertEqual(
            self.registry.connection_count(MODULE_BINDING),
            0,
        )

    def test_binding_to_visual_path_uses_visual_activation(self):
        self.registry.learn_visual(
            [
                "v:V_AGENT_0_0",
                "v:V_CELL_ON_0_0",
            ],
            tick=1,
        )
        self.registry.learn_binding_representatives(
            {
                "visual": "v:V_AGENT_0_0",
                "action": "a:UP",
            },
            tick=1,
        )

        result = self.registry.visual_expectation("a:UP", count=2)
        self.assertEqual(result.visual_seeds, ("v:V_AGENT_0_0",))
        self.assertEqual(len(result.visual_expected), 2)
        self.assertIn("v:V_AGENT_0_0", result.visual_expected)
        self.assertIn("v:V_CELL_ON_0_0", result.visual_expected)
        self.assertEqual(
            result.seed_overlap,
            ("v:V_AGENT_0_0",),
        )
        self.assertFalse(result.empty_candidate)

    def test_visual_expectation_returns_empty_when_insufficient(self):
        self.registry.learn_binding_representatives(
            {
                "visual": "v:V_AGENT_0_0",
                "action": "a:UP",
            },
            tick=1,
        )

        result = self.registry.visual_expectation("a:UP", count=2)
        self.assertEqual(result.visual_seeds, ("v:V_AGENT_0_0",))
        self.assertEqual(result.visual_expected, ())
        self.assertTrue(result.empty_candidate)

        empty = self.registry.visual_expectation("a:DOWN", count=2)
        self.assertEqual(empty.visual_seeds, ())
        self.assertEqual(empty.visual_expected, ())
        self.assertTrue(empty.empty_candidate)

    def test_top1_tie_breaks_by_node_id(self):
        self.registry.learn_action(
            ["a:DOWN", "a:UP"],
            tick=1,
        )
        top = self.registry.top1(
            MODULE_ACTION,
            {"a:UP": 1.0, "a:DOWN": 1.0},
        )
        self.assertEqual(top, "a:DOWN")

