"""S1 multi-brain skeleton hard-constraint tests."""

from __future__ import annotations

import ast
import inspect
import math
import unittest
from pathlib import Path

from sandbox.event_bus import BrainHalt, Event, EventBus, Priority
from sandbox.module_registry_v2 import ModuleRegistryV2
from sandbox.modules.hippocampus import ContextRecord, Hippocampus
from sandbox.modules.shadow import ShadowAgent
from sandbox.modules.spine import Spine
from sandbox.modules.world import ClosedLoopWorld
from sandbox.modules.workspace import Workspace
from sandbox.operators.surprise import predictive, retrieval
from sandbox.s3_operator_run import EDGE_THRESHOLD, _s3_payloads
from sandbox.s10_macro_calibration_run import (
    _macro_snapshot,
    _position_monitor,
)
from sandbox.s13_hunger_macro_run import _directional_weight_metric

ROOT = Path(__file__).resolve().parents[1]
SKELETON_FILES = [
    ROOT / "event_bus.py",
    ROOT / "module_registry_v2.py",
    ROOT / "s1_skeleton.py",
    ROOT / "s10_macro_calibration_run.py",
    ROOT / "s11_pain_valence_run.py",
    ROOT / "s12_linear_pain_run.py",
    ROOT / "s13_hunger_macro_run.py",
    ROOT / "s14_event_window_run.py",
    ROOT / "s15_anti_inertia_run.py",
    ROOT / "s16_focused_hunger_run.py",
    *sorted((ROOT / "modules").glob("*.py")),
    *sorted((ROOT / "operators").glob("*.py")),
]


def _payload(tick: int, edges: list[str], *, flash: bool = False) -> dict:
    return {
        "tick": tick,
        "actual_edges": edges,
        "flash": flash,
        "proprio": {
            "nodes": ["p:P_POS_0_0", "p:P_STABLE_0"],
            "summary": {
                "pos": [0, 0],
                "result": "MOVED",
                "collision": flash,
            },
        },
    }


class MultiBrainSkeletonTests(unittest.TestCase):
    def test_five_modules_registered(self):
        registry = ModuleRegistryV2()
        self.assertEqual(
            set(registry.modules),
            {"Retina", "Spine", "Glia", "Hippocampus", "Workspace"},
        )

    def test_independent_l0_handles(self):
        registry = ModuleRegistryV2()
        handles = {
            id(module.l0_handle)
            for module in registry.modules.values()
        }
        self.assertEqual(len(handles), 5)

    def test_workspace_subscriptions(self):
        registry = ModuleRegistryV2()
        topics = registry.bus._subscriptions["Workspace"]
        self.assertIn("proprio.output", topics)
        self.assertNotIn("spine.activation", topics)

    def test_eventbus_delay_one_frame(self):
        registry = ModuleRegistryV2()
        registry.bus.inject_world_tick(_payload(1, ["v:V_AGENT_0_0"]))
        registry.bus.dispatch_one()
        next_event = registry.bus._queue[0][-1]
        self.assertEqual(next_event.topic, "retina.output")
        self.assertAlmostEqual(next_event.timestamp, 0.10)

    def test_retina_laplacian_uses_local_3x3_neighbors(self):
        registry = ModuleRegistryV2()
        grid = [[0.0 for _ in range(10)] for _ in range(10)]
        grid[5][5] = 1.0
        registry.bus.inject_world_tick({
            "tick": 1,
            "grid": grid,
            "position": [5, 5],
            "action": "STAY",
            "proprio": {"nodes": [], "summary": {}},
        })
        registry.bus.dispatch_one()
        retina_event = next(
            item[-1] for item in registry.bus._queue
            if item[-1].topic == "retina.output"
        )
        self.assertEqual(retina_event.payload["candidate_count"], 5)
        self.assertEqual(len(retina_event.payload["edges"]), 5)
        self.assertIn("v:V_EDGE_5_5", retina_event.payload["edges"])

    def test_initial_world_tick_injection(self):
        registry = ModuleRegistryV2()
        metrics = registry.run_s1([_payload(1, ["v:V_AGENT_0_0"])])
        self.assertEqual(metrics["world_ticks_processed"], 1)
        self.assertTrue(all(value > 0 for value in metrics["done_counts"].values()))

    def test_empty_queue_deadlock(self):
        with self.assertRaises(BrainHalt) as caught:
            EventBus().run_until_idle(1)
        self.assertEqual(caught.exception.code, "DEADLOCK_DETECTED")

    def test_max_time_deadlock(self):
        bus = EventBus(max_simulation_time=0.01)
        bus.inject_world_tick(_payload(1, ["v:V_AGENT_0_0"]))
        with self.assertRaises(BrainHalt) as caught:
            bus.run_until_idle(1)
        self.assertEqual(caught.exception.code, "DEADLOCK_DETECTED")

    def test_event_explosion_guard(self):
        bus = EventBus(max_events=0)
        bus.inject_world_tick(_payload(1, ["v:V_AGENT_0_0"]))
        with self.assertRaises(BrainHalt) as caught:
            bus.dispatch_one()
        self.assertEqual(caught.exception.code, "DEADLOCK_DETECTED")

    def test_no_wall_clock(self):
        banned_imports = {"time", "datetime"}
        banned_calls = {"time", "monotonic", "perf_counter", "now"}
        findings = []
        for path in SKELETON_FILES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in banned_imports:
                            findings.append((path.name, alias.name))
                elif isinstance(node, ast.ImportFrom):
                    if (node.module or "").split(".")[0] in banned_imports:
                        findings.append((path.name, node.module))
                elif isinstance(node, ast.Call) and isinstance(
                    node.func, ast.Attribute
                ):
                    if node.func.attr in banned_calls:
                        findings.append((path.name, node.func.attr))
        self.assertEqual(findings, [])

    def test_priority_ordering_same_timestamp(self):
        bus = EventBus()
        bus._push(Event(
            timestamp=1.0,
            priority=Priority.LOW,
            source_module="World",
            target_module=None,
            topic="low",
            event_seq=2,
        ))
        bus._push(Event(
            timestamp=1.0,
            priority=Priority.HIGH,
            source_module="World",
            target_module=None,
            topic="high",
            event_seq=1,
        ))
        bus.dispatch_one()
        bus.dispatch_one()
        self.assertEqual([entry.topic for entry in bus.trace], ["high", "low"])

    def test_no_priority_preemption(self):
        bus = EventBus()
        bus._push(Event(
            timestamp=1.0,
            priority=Priority.NORMAL,
            source_module="World",
            target_module=None,
            topic="normal",
            event_seq=1,
        ))
        bus._push(Event(
            timestamp=2.0,
            priority=Priority.HIGH,
            source_module="World",
            target_module=None,
            topic="high",
            event_seq=2,
        ))
        bus.dispatch_one()
        self.assertEqual(bus.trace[0].topic, "normal")
        self.assertAlmostEqual(bus.trace[0].timestamp, 1.0)

    def test_local_direct_whitelist_only(self):
        registry = ModuleRegistryV2()
        registry.bus.emit(
            "Retina",
            "retina.flash_signal",
            {"tick": 1, "flash_node": "v:V_COLLISION"},
            target_module="Spine",
        )
        registry.bus.emit(
            "Hippocampus",
            "hippocampus.danger_signal",
            {"tick": 1, "danger_node": "v:V_COLLISION"},
            target_module="Spine",
        )
        registry.bus.emit(
            "Spine",
            "spine.overload_signal",
            {"tick": 1, "affected_nodes": ["v:V_COLLISION"]},
            target_module="Glia",
        )
        queued_topics = {item[-1].topic for item in registry.bus._queue}
        self.assertEqual(
            queued_topics,
            {
                "retina.flash_signal",
                "hippocampus.danger_signal",
                "spine.overload_signal",
            },
        )
        with self.assertRaises(BrainHalt) as caught:
            registry.bus.emit(
                "Retina",
                "retina.flash_signal",
                {"tick": 1},
                target_module="Glia",
            )
        self.assertEqual(caught.exception.code, "DIRECT_LINE_VIOLATION")

    def test_causal_violation(self):
        registry = ModuleRegistryV2()
        parent = Event(
            timestamp=1.0,
            priority=Priority.NORMAL,
            source_module="World",
            target_module=None,
            topic="world.tick",
        )
        with self.assertRaises(BrainHalt) as caught:
            registry.bus.emit(
                "Retina",
                "retina.output",
                {},
                delay=-1.0,
                caused_by=parent,
            )
        self.assertEqual(caught.exception.code, "CAUSAL_VIOLATION")

    def test_temporal_violation(self):
        registry = ModuleRegistryV2()
        earlier = Event(1.0, Priority.NORMAL, "World", None, "world.tick")
        registry.retina.last_received_timestamp = 2.0
        with self.assertRaises(BrainHalt) as caught:
            registry.retina.receive(earlier)
        self.assertEqual(caught.exception.code, "TEMPORAL_VIOLATION")

    def test_workspace_never_produces_sensory_nodes(self):
        registry = ModuleRegistryV2()
        registry.run_s1([
            _payload(1, ["v:V_AGENT_0_0"]),
            _payload(2, ["v:V_CELL_ON_0_1"]),
        ])
        workspace_topics = {
            entry.topic
            for entry in registry.bus.trace
            if entry.source_module == "Workspace"
        }
        self.assertLessEqual(
            workspace_topics,
            {"workspace.log", "workspace.modulation_request"},
        )
        source = (ROOT / "modules" / "workspace.py").read_text(encoding="utf-8")
        self.assertNotIn("SynapseNet", source)
        self.assertNotIn("activate(", source)

    def test_empty_evidence_warning(self):
        workspace = Workspace()
        warnings = workspace.validate_evidence("ROUTINE", [])
        self.assertIn("EMPTY_EVIDENCE", warnings)

    def test_evidence_drift_warning(self):
        workspace = Workspace()
        warnings = workspace.validate_evidence(
            "SURPRISED",
            [("p:P_POS_0_0", 1.0)],
        )
        self.assertIn("INTERPRETATION_DRIFT", warnings)

    def test_glia_parameter_clamp(self):
        registry = ModuleRegistryV2()
        self.assertEqual(registry.glia._clamp("rate_t", 0.1), 0.1)
        self.assertEqual(registry.glia._clamp("rate_t", 0.9), 0.8)
        with self.assertRaises(BrainHalt) as caught:
            registry.glia.validate_parameter("rate_t", 0.9)
        self.assertEqual(
            caught.exception.code,
            "GLIA_PARAMETER_OUT_OF_RANGE",
        )

    def test_workspace_cannot_prune(self):
        registry = ModuleRegistryV2()
        event = Event(
            1.0,
            Priority.NORMAL,
            "Workspace",
            None,
            "workspace.modulation_request",
            {"target_params": ["prune_ratio"]},
        )
        with self.assertRaises(BrainHalt) as caught:
            registry.glia.handle_event(event)
        self.assertEqual(
            caught.exception.code,
            "WORKSPACE_PRUNE_FORBIDDEN",
        )

    def test_workspace_modulation_via_event(self):
        registry = ModuleRegistryV2("predictive")
        metrics = registry.run_s1([
            _payload(
                tick,
                ["v:V_AGENT_0_0"] if tick % 2 else ["v:V_CELL_ON_0_1"],
            )
            for tick in range(1, 23)
        ])
        topics = metrics["topic_counts"]
        self.assertGreater(topics.get("workspace.modulation_request", 0), 0)
        self.assertGreater(topics.get("glia.modulation", 0), 0)

    def test_workspace_modulation_refractory(self):
        registry = ModuleRegistryV2("predictive")
        payload = {
            "tick": 1,
            "actual_edges": ["v:V_EDGE_0_0"],
            "predicted_edges": ["v:V_EDGE_1_1"],
            "predicted_timestamp": 1.0,
            "actual_timestamp": 1.0,
        }
        registry.bus.current_simulation_time = 1.0
        registry.bus._local_clocks["Workspace"] = 1.0
        registry.workspace.receive(Event(
            1.0,
            Priority.NORMAL,
            "Hippocampus",
            None,
            "hippocampus.context",
            payload,
        ))
        registry.bus.current_simulation_time = 1.5
        registry.bus._local_clocks["Workspace"] = 1.5
        registry.workspace.receive(Event(
            1.5,
            Priority.NORMAL,
            "Hippocampus",
            None,
            "hippocampus.context",
            dict(payload, tick=2, predicted_timestamp=1.5,
                 actual_timestamp=1.5),
        ))
        requests = [
            entry[-1] for entry in registry.bus._queue
            if entry[-1].topic == "workspace.modulation_request"
        ]
        self.assertEqual(len(requests), 1)
        self.assertEqual(
            requests[0].payload["delta"],
            {"rate_t": -0.1, "weight_scale": 1.2},
        )
        self.assertEqual(requests[0].payload["duration"], 5.0)
        self.assertEqual(requests[0].payload["decay_tau"], 2.0)
        self.assertEqual(registry.workspace.modulation_request_count, 1)
        self.assertEqual(registry.workspace.modulation_suppressed_count, 1)

    def test_modulation_decay_and_clamp(self):
        registry = ModuleRegistryV2()
        registry.bus.current_simulation_time = 10.0
        registry.bus._local_clocks["Glia"] = 10.0
        registry.glia.handle_event(Event(
            10.0,
            Priority.NORMAL,
            "Workspace",
            None,
            "workspace.modulation_request",
            {
                "tick": 1,
                "target_params": ["rate_t", "weight_scale"],
                "delta": {"rate_t": -0.1, "weight_scale": 1.2},
                "duration": 5.0,
                "decay_tau": 2.0,
            },
        ))
        self.assertAlmostEqual(
            registry.glia.parameters["rate_t"],
            0.4,
        )
        self.assertAlmostEqual(
            registry.glia.parameters["weight_scale"],
            2.0,
        )
        self.assertGreaterEqual(registry.glia.parameters["rate_t"], 0.1)
        self.assertLessEqual(registry.glia.parameters["weight_scale"], 2.0)

        registry.bus.current_simulation_time = 17.0
        registry.bus._local_clocks["Glia"] = 17.0
        registry.glia.handle_event(Event(
            17.0,
            Priority.NORMAL,
            "Spine",
            None,
            "spine.activation",
            {"tick": 2, "actual_edges": []},
        ))
        factor = math.exp(-1.0)
        self.assertAlmostEqual(
            registry.glia.workspace_bias["rate_t"],
            -0.1 * factor,
        )
        self.assertAlmostEqual(
            registry.glia.workspace_bias["weight_scale"],
            1.2 * factor,
        )
        self.assertAlmostEqual(
            registry.glia.parameters["rate_t"],
            0.5 - 0.1 * factor,
        )
        self.assertAlmostEqual(
            registry.glia.parameters["weight_scale"],
            1.0 + 1.2 * factor,
        )
        self.assertGreaterEqual(registry.glia.parameters["rate_t"], 0.1)
        self.assertLessEqual(registry.glia.parameters["weight_scale"], 2.0)

    def test_workspace_bias_clamps_to_hard_bounds(self):
        registry = ModuleRegistryV2()
        registry.bus.current_simulation_time = 10.0
        registry.bus._local_clocks["Glia"] = 10.0
        registry.glia.handle_event(Event(
            10.0,
            Priority.NORMAL,
            "Workspace",
            None,
            "workspace.modulation_request",
            {
                "tick": 1,
                "target_params": ["rate_t", "weight_scale"],
                "delta": {"rate_t": -99.0, "weight_scale": 99.0},
                "duration": 5.0,
                "decay_tau": 2.0,
            },
        ))
        self.assertEqual(registry.glia.parameters["rate_t"], 0.1)
        self.assertEqual(registry.glia.parameters["weight_scale"], 2.0)

    def test_s5_spine_weight_scale_preserves_resolution(self):
        registry = ModuleRegistryV2(chemical_operators=True)
        self.assertIn("glia.modulation", registry.spine.subscriptions)
        registry.bus.current_simulation_time = 10.0
        registry.bus._local_clocks["Spine"] = 10.0
        registry.spine.handle_event(Event(
            10.0,
            Priority.NORMAL,
            "Glia",
            None,
            "glia.modulation",
            {
                "parameters": {
                    "rate_t": 0.4,
                    "weight_scale": 2.0,
                },
                "auto_parameters": {
                    "rate_t": 0.5,
                    "weight_scale": 1.0,
                },
                "workspace_bias": {
                    "rate_t": -0.1,
                    "weight_scale": 1.2,
                },
                "bias_expires_at": None,
                "decay_tau": 2.0,
            },
        ))
        registry.spine.handle_event(Event(
            10.0,
            Priority.NORMAL,
            "Retina",
            None,
            "retina.output",
            {
                "tick": 1,
                "edges": ["v:V_EDGE_0_0", "v:V_EDGE_0_1"],
                "sparse": False,
                "position": [0, 0],
                "action": "STAY",
                "proprio": {},
                "observation_time": 10.0,
            },
        ))
        activation_event = next(
            entry[-1] for entry in reversed(registry.bus._queue)
            if entry[-1].topic == "spine.activation"
        )
        activation_values = activation_event.payload["activation_values"]
        base_values = activation_event.payload["base_activation_values"]
        self.assertTrue(activation_values)
        self.assertTrue(all(
            value == base_values[node] * 2.0
            for node, value in activation_values.items()
        ))
        self.assertGreater(max(activation_values.values()), 1.0)

    def test_s5_retrieval_threshold_polarity(self):
        alert_threshold = Hippocampus.retrieval_threshold(0.4)
        calm_threshold = Hippocampus.retrieval_threshold(0.6)
        self.assertAlmostEqual(alert_threshold, 0.45)
        self.assertAlmostEqual(calm_threshold, 0.55)
        self.assertLess(alert_threshold, calm_threshold)

    def test_s5_alert_rate_loosens_retrieval_similarity(self):
        def run_with_rate(rate_t):
            registry = ModuleRegistryV2(chemical_operators=True)
            registry.hippocampus.records = [ContextRecord(
                timestamp=1.0,
                tick=1,
                position=(0, 0),
                action="STAY",
                edges=("v:V_EDGE_0_0", "v:V_EDGE_0_1"),
            )]
            registry.bus.current_simulation_time = 2.0
            registry.bus._local_clocks["Hippocampus"] = 2.0
            registry.hippocampus.handle_event(Event(
                2.0,
                Priority.NORMAL,
                "Spine",
                None,
                "spine.activation",
                {
                    "tick": 2,
                    "actual_edges": [
                        "v:V_EDGE_0_0",
                        "v:V_EDGE_0_1",
                        "v:V_EDGE_0_2",
                        "v:V_EDGE_0_3",
                    ],
                    "modulated_edges": [
                        "v:V_EDGE_0_0",
                        "v:V_EDGE_0_1",
                        "v:V_EDGE_0_2",
                        "v:V_EDGE_0_3",
                    ],
                    "glia_rate_t": rate_t,
                    "position": [0, 0],
                    "action": "STAY",
                    "observation_time": 2.0,
                },
            ))
            return registry.hippocampus.retrieval_history[-1]

        alert = run_with_rate(0.4)
        calm = run_with_rate(0.6)
        self.assertAlmostEqual(alert["best_similarity"], 0.5)
        self.assertTrue(alert["accepted"])
        self.assertFalse(calm["accepted"])

    def test_s6_output_gate_does_not_modify_l0_topology(self):
        payloads = _s3_payloads()[:20]

        def run(output_gating):
            registry = ModuleRegistryV2(
                surprise_operator="predictive",
                edge_threshold=EDGE_THRESHOLD,
                chemical_operators=True,
                output_gating=output_gating,
                fixed_glia_parameters={
                    "rate_t": 0.7,
                    "weight_scale": 1.0,
                },
            )
            registry.run_s1(payloads)
            return (
                registry.spine.l0_handle.state_snapshot(),
                registry.spine.activation_history,
            )

        plain_snapshot, plain_history = run(False)
        gated_snapshot, gated_history = run(True)
        self.assertEqual(plain_snapshot, gated_snapshot)
        self.assertTrue(any(
            row["filtered_by_rate_count"] > 0
            for row in gated_history
        ))

    def test_s6_alert_rate_passes_more_weak_activations(self):
        payloads = _s3_payloads()[:20]

        def run(rate_t):
            registry = ModuleRegistryV2(
                surprise_operator="predictive",
                edge_threshold=EDGE_THRESHOLD,
                chemical_operators=True,
                output_gating=True,
                fixed_glia_parameters={
                    "rate_t": rate_t,
                    "weight_scale": 1.0,
                },
            )
            registry.run_s1(payloads)
            return registry.spine.activation_history

        alert = run(0.4)
        calm = run(0.7)
        self.assertGreater(
            sum(row["post_gate_count"] for row in alert),
            sum(row["post_gate_count"] for row in calm),
        )
        self.assertGreater(
            sum(row["weak_survivor_count"] for row in alert),
            sum(row["weak_survivor_count"] for row in calm),
        )

    def test_s7_danger_signal_does_not_modify_spine_l0_topology(self):
        registry = ModuleRegistryV2(
            chemical_operators=True,
            reflex_action_to_world=True,
            fixed_glia_parameters={
                "rate_t": 0.5,
                "weight_scale": 1.0,
            },
        )
        registry.bus.register(ClosedLoopWorld(max_ticks=1))
        registry.bus.current_simulation_time = 1.0
        registry.bus._local_clocks["Spine"] = 1.0
        before = registry.spine.l0_handle.state_snapshot()
        for seq, coordinate in ((100, [4, 5]), (101, [4, 6])):
            registry.spine.handle_event(Event(
                1.0,
                Priority.HIGH,
                "Hippocampus",
                "Spine",
                "hippocampus.danger_signal",
                {
                    "tick": 1,
                    "coordinate": coordinate,
                    "danger_node": "v:V_EDGE_4_5",
                },
                event_seq=seq,
            ))
        after = registry.spine.l0_handle.state_snapshot()
        self.assertEqual(before, after)
        registry.bus.run_until_idle(target_world_ticks=0)
        self.assertEqual(len(registry.spine.action_command_history), 1)
        self.assertEqual(
            registry.spine.action_command_history[0]["coordinate"],
            [4, 6],
        )
        self.assertEqual(
            registry.spine.action_command_history[0]["merged_signal_count"],
            2,
        )
        self.assertEqual(
            registry.bus.topic_counts.get("spine.action_command"),
            1,
        )

    def test_s7_world_has_no_workspace_dependency(self):
        parameters = inspect.signature(ClosedLoopWorld.__init__).parameters
        self.assertNotIn("workspace", parameters)
        world = ClosedLoopWorld()
        self.assertFalse(hasattr(world, "workspace"))

    def test_s7_visual_difference_uses_virtual_node_without_retrieval(self):
        registry = ModuleRegistryV2(
            chemical_operators=True,
        )
        registry.bus.current_simulation_time = 10.0
        registry.bus._local_clocks["Hippocampus"] = 10.0
        registry.hippocampus.handle_event(Event(
            10.0,
            Priority.NORMAL,
            "Spine",
            None,
            "spine.activation",
            {
                "tick": 1,
                "actual_edges": [],
                "modulated_edges": [],
                "collision": True,
                "position": [2, 3],
                "action": "STAY",
                "observation_time": 9.9,
                "glia_rate_t": 0.5,
            },
        ))
        self.assertEqual(len(registry.hippocampus.danger_emissions), 1)
        danger = registry.hippocampus.danger_emissions[0]
        self.assertEqual(
            danger["danger_node"],
            "v:V_EDGE_VIRTUAL_DANGER",
        )
        self.assertEqual(danger["coordinate"], [2, 3])
        self.assertEqual(danger["trigger_reason"], "VISUAL_DIFFERENCE")
        self.assertEqual(danger["visual_distance"], 1.0)

    def test_s8_learning_rate_and_wta_update(self):
        self.assertEqual(Spine.learning_rate_for_surprise(0.19), 0.0)
        self.assertAlmostEqual(
            Spine.learning_rate_for_surprise(0.5),
            1.5,
        )
        self.assertEqual(Spine.learning_rate_for_surprise(1.0), 3.0)

        spine = Spine(
            hebbian_learning=True,
            learned_action_selection=True,
            stdp_seed=7,
        )
        spine._remember_visuals({"v:a": 1.0, "v:b": 3.0}, 10.0)
        before = spine.l0_handle.state_snapshot()
        spine._learn_from_action(Event(
            10.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 1,
                "action": "UP",
                "action_source": "DANGER_RETREAT",
                "surprise_value": 1.0,
            },
        ))
        self.assertAlmostEqual(
            spine.action_weights[("v:a", "UP")],
            3.0 * 1.0 / (4.0 + 1e-6),
        )
        self.assertAlmostEqual(
            spine.action_weights[("v:b", "UP")],
            3.0 * 3.0 / (4.0 + 1e-6),
        )
        self.assertEqual(before, spine.l0_handle.state_snapshot())

    def test_s8_weights_persist_clamp_and_drive_choice(self):
        spine = Spine(
            hebbian_learning=True,
            learned_action_selection=True,
            stdp_seed=7,
        )
        spine._remember_visuals({"v:a": 1.0}, 10.0)
        for event_seq in range(1, 20):
            spine._learn_from_action(Event(
                10.0 + event_seq * 0.01,
                Priority.NORMAL,
                "World",
                None,
                "world.action_done",
                {
                    "tick": event_seq,
                    "action": "DOWN",
                    "action_source": "DANGER_RETREAT",
                    "surprise_value": 1.0,
                },
                event_seq=event_seq,
            ))
        self.assertGreater(
            spine.action_weights[("v:a", "DOWN")],
            0.0,
        )
        self.assertEqual(
            max(spine.action_weights.values()),
            Spine.W_MAX,
        )
        for update in spine.action_weight_updates:
            self.assertGreaterEqual(
                update["new_weight"],
                update["previous_weight"],
            )
        chosen, scores = spine._select_action(10.2)
        self.assertEqual(chosen, "DOWN")
        self.assertEqual(max(scores, key=scores.get), "DOWN")

    def test_s8_baseline_does_not_learn(self):
        spine = Spine(
            hebbian_learning=False,
            learned_action_selection=True,
            stdp_seed=7,
        )
        spine._remember_visuals({"v:a": 1.0}, 10.0)
        spine.handle_event(Event(
            10.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 1,
                "action": "UP",
                "action_source": "DANGER_RETREAT",
                "surprise_value": 1.0,
            },
        ))
        self.assertEqual(spine.action_weights, {})
        self.assertEqual(spine.action_weight_updates, [])

    def test_s8_world_uses_spine_suggested_action(self):
        world = ClosedLoopWorld(
            start=(5, 5),
            learned_action_selection=True,
            emit_action_done=False,
        )
        bus = EventBus()
        bus.register(world)
        bus.current_simulation_time = 1.0
        bus._local_clocks["World"] = 1.0
        world.handle_event(Event(
            1.0,
            Priority.NORMAL,
            "Spine",
            "World",
            "spine.action_command",
            {
                "tick": 1,
                "coordinate": [5, 5],
                "suggested_action": "LEFT",
            },
        ))
        bus.run_until_idle(target_world_ticks=0)
        self.assertEqual(world.environment.pos, (4, 5))
        self.assertEqual(world.action_records[-1]["source"], "DANGER_RETREAT")

    def test_s8_v2_shadow_is_passive_snapshot_reader(self):
        shadow = ShadowAgent(seed=7)
        bus = EventBus()
        bus.register(shadow)
        bus._push(Event(
            1.0,
            Priority.NORMAL,
            "Retina",
            None,
            "retina.output",
            {
                "tick": 1,
                "edges": ["v:V_EDGE_1_1"],
            },
            event_seq=1,
        ))
        bus._push(Event(
            1.0,
            Priority.NORMAL,
            "Spine",
            None,
            "spine.shadow_decision",
            {
                "tick": 1,
                "visual_activations": {"v:V_EDGE_1_1": 1.0},
                "surprise_value": 1.0,
                "learning_suggested_action": "DOWN",
            },
            event_seq=2,
        ))
        bus.run_until_idle(target_world_ticks=0)
        self.assertEqual(len(shadow.decisions), 1)
        self.assertEqual(
            shadow.decisions[0]["edges"],
            ["v:V_EDGE_1_1"],
        )
        self.assertEqual(shadow.action_weights, {})
        self.assertFalse(hasattr(shadow, "environment"))
        shadow_events = [
            row for row in bus.trace
            if row.source_module == "ShadowAgent"
        ]
        self.assertEqual(shadow_events, [])

    def test_s9_three_factor_uses_next_frame_and_threshold(self):
        spine = Spine(
            hebbian_learning=True,
            learned_action_selection=True,
            three_factor_learning=True,
            stdp_seed=9,
        )
        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 10.0)
        spine.handle_event(Event(
            10.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 1,
                "action": "UP",
                "action_source": "DANGER_RETREAT",
                "surprise_value": 1.0,
            },
        ))
        self.assertEqual(spine.action_weights, {})
        spine.handle_event(Event(
            10.2,
            Priority.NORMAL,
            "Hippocampus",
            None,
            "hippocampus.surprise",
            {
                "tick": 2,
                "visual_distance": 0.96,
            },
        ))
        self.assertEqual(spine.dopamine_history[-1]["dopamine"], 0.0)
        self.assertEqual(spine.action_weights, {})

        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 11.0)
        spine.handle_event(Event(
            11.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 3,
                "action": "UP",
                "action_source": "DANGER_RETREAT",
                "surprise_value": 1.0,
            },
        ))
        spine.handle_event(Event(
            11.2,
            Priority.NORMAL,
            "Hippocampus",
            None,
            "hippocampus.surprise",
            {
                "tick": 4,
                "visual_distance": 0.8,
            },
        ))
        self.assertEqual(spine.dopamine_history[-1]["dopamine"], 1.0)
        self.assertGreater(
            spine.action_weights[("v:V_EDGE_1_1", "UP")],
            0.0,
        )

    def test_s9_tie_prefers_newest_weight_update(self):
        spine = Spine(
            learned_action_selection=True,
            stdp_seed=9,
        )
        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 10.0)
        spine.action_weights[("v:V_EDGE_1_1", "UP")] = 2.0
        spine.action_weights[("v:V_EDGE_1_1", "DOWN")] = 2.0
        spine.action_weight_last_update[("v:V_EDGE_1_1", "UP")] = 10
        spine.action_weight_last_update[("v:V_EDGE_1_1", "DOWN")] = 11
        chosen, _ = spine._select_action(10.2, tick=2)
        self.assertEqual(chosen, "DOWN")

    def test_s9_environment_shift_reuses_rows(self):
        world = ClosedLoopWorld(
            phase_shift_tick=1000,
            max_ticks=2000,
        )
        phase1 = world.observation(1000)
        phase2 = world.observation(1001)
        self.assertEqual(phase1["phase"], 1)
        self.assertEqual(phase1["hazard_row"], 9)
        self.assertEqual(phase2["phase"], 2)
        self.assertEqual(phase2["hazard_row"], 0)

    def test_s10_phase2_band_is_passable_and_resets_agent(self):
        world = ClosedLoopWorld(
            start=(2, 4),
            phase_shift_tick=100,
            max_ticks=200,
            phase2_hazard_rows=(0, 1, 2),
            phase2_reset_position=(5, 7),
        )
        phase2 = world.observation(101)
        self.assertEqual(phase2["hazard_rows"], [0, 1, 2])
        self.assertEqual(phase2["position"], [5, 7])
        self.assertEqual(
            world.phase_reset_records[0]["previous_position"],
            [2, 4],
        )
        for row in (0, 1, 2):
            self.assertTrue(all(
                phase2["grid"][x][row] == 1.0
                for x in range(10)
            ))

        world.environment.pos = (5, 1)
        inside = world.observation(102)
        self.assertEqual(inside["position"], [5, 1])

    def test_s10_dopamine_threshold_is_configurable(self):
        spine = Spine(
            hebbian_learning=True,
            learned_action_selection=True,
            three_factor_learning=True,
            dopamine_threshold=0.15,
            stdp_seed=9,
        )
        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 10.0)
        spinal_action = Event(
            10.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 1,
                "action": "DOWN",
                "action_source": "DANGER_RETREAT",
                "surprise_value": 1.0,
            },
        )
        spine.handle_event(spinal_action)
        spine.handle_event(Event(
            10.2,
            Priority.NORMAL,
            "Hippocampus",
            None,
            "hippocampus.surprise",
            {
                "tick": 2,
                "visual_distance": 0.9,
            },
        ))
        self.assertAlmostEqual(
            spine.dopamine_history[-1]["delta_s"],
            0.1,
        )
        self.assertEqual(spine.dopamine_history[-1]["dopamine"], 0.0)
        self.assertEqual(spine.action_weights, {})

    def test_s10_macro_snapshot_aggregates_visual_edges(self):
        updates = [
            {
                "tick": 1,
                "timestamp": 0.1,
                "visual_node": "v:V_EDGE_1_1",
                "action": "UP",
                "new_weight": 2.0,
            },
            {
                "tick": 2,
                "timestamp": 0.2,
                "visual_node": "v:V_EDGE_2_2",
                "action": "UP",
                "new_weight": 4.0,
            },
            {
                "tick": 2,
                "timestamp": 0.2,
                "visual_node": "v:V_EDGE_3_3",
                "action": "DOWN",
                "new_weight": 1.0,
            },
        ]
        snapshot = _macro_snapshot(updates, 2)
        self.assertEqual(snapshot["up"]["sum"], 6.0)
        self.assertEqual(snapshot["up"]["nonzero_edge_count"], 2)
        self.assertEqual(snapshot["up"]["mean_nonzero"], 3.0)
        self.assertEqual(snapshot["down"]["sum"], 1.0)
        self.assertEqual(
            snapshot["down"]["mean_all_100_visual_nodes"],
            0.01,
        )

    def test_s10_position_monitor_warns_after_200_static_ticks(self):
        world = ClosedLoopWorld(max_ticks=200)
        world.position_trace = [
            {
                "tick": tick,
                "position": [4, 4],
                "phase": 1,
                "hazard_rows": [9],
            }
            for tick in range(1, 201)
        ]
        monitor = _position_monitor(
            world,
            ticks=200,
            danger_ticks=set(),
        )
        self.assertEqual(
            monitor["longest_same_position"]["length"],
            200,
        )
        self.assertEqual(
            monitor["warning"]["code"],
            "AGENT_STUCK_IN_CORNER",
        )

    def test_s11_pain_is_continuous_and_phase_specific(self):
        world = ClosedLoopWorld(
            start=(5, 0),
            phase_shift_tick=100,
            max_ticks=200,
            phase2_hazard_rows=(0, 1, 2),
            phase2_reset_position=(5, 7),
            pain_profile="quadratic_s11",
        )
        self.assertAlmostEqual(world.current_pain, 0.0)
        self.assertAlmostEqual(
            world._pain_at_position((5, 5)),
            (5 / 9) ** 2,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 9)),
            1.0,
        )
        world.environment_shift()
        self.assertAlmostEqual(
            world.current_pain,
            (1 - 7 / 9) ** 2,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 0)),
            1.0,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 9)),
            0.0,
        )

    def test_s11_pain_valence_replaces_visual_surprise_delta(self):
        spine = Spine(
            hebbian_learning=True,
            learned_action_selection=True,
            three_factor_learning=True,
            pain_valence_learning=True,
            pain_threshold=0.1,
            stdp_seed=9,
        )
        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 10.0)
        spine.handle_event(Event(
            10.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 1,
                "action": "UP",
                "action_source": "DANGER_RETREAT",
                "surprise_value": 1.0,
                "pain_before": 0.6,
                "pain_after": 0.4,
                "delta_pain": 0.2,
            },
        ))
        self.assertEqual(
            spine.dopamine_history[-1]["signal_type"],
            "PAIN",
        )
        self.assertEqual(
            spine.dopamine_history[-1]["dopamine"],
            1.0,
        )
        self.assertEqual(spine.pending_three_factor, [])
        self.assertGreater(
            spine.action_weights[("v:V_EDGE_1_1", "UP")],
            0.0,
        )

        previous = spine.action_weights[("v:V_EDGE_1_1", "UP")]
        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 11.0)
        spine.handle_event(Event(
            11.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 2,
                "action": "UP",
                "action_source": "DANGER_RETREAT",
                "surprise_value": 1.0,
                "pain_before": 0.4,
                "pain_after": 0.6,
                "delta_pain": -0.2,
            },
        ))
        self.assertEqual(
            spine.dopamine_history[-1]["dopamine"],
            0.0,
        )
        self.assertEqual(
            spine.action_weights[("v:V_EDGE_1_1", "UP")],
            previous,
        )

    def test_s12_linear_pain_gradient_and_band_plateau(self):
        world = ClosedLoopWorld(
            start=(5, 5),
            phase_shift_tick=100,
            max_ticks=200,
            phase2_hazard_rows=(0, 1, 2),
            phase2_reset_position=(5, 7),
            pain_profile="linear_s12",
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 0)),
            0.0,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 4)),
            4 / 9,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 9)),
            1.0,
        )
        world.environment_shift()
        self.assertAlmostEqual(
            world._pain_at_position((5, 0)),
            1.0,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 2)),
            1.0,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 5)),
            4 / 7,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 9)),
            0.0,
        )

    def test_s12_low_pain_walk_prefers_unseen_direction(self):
        world = ClosedLoopWorld(
            start=(5, 0),
            prng_seed=7,
            pain_profile="linear_s12",
        )
        world.current_pain = 0.0
        world.direction_history = [
            {"tick": 150, "action": "UP"},
            {"tick": 160, "action": "DOWN"},
            {"tick": 170, "action": "LEFT"},
        ]
        action = world._choose_random_walk_action(200)
        self.assertEqual(action, "RIGHT")
        self.assertEqual(world.freshness_random_count, 1)

    def test_s13_hunger_grows_in_safe_zone_and_resets(self):
        world = ClosedLoopWorld(
            start=(5, 0),
            hunger_enabled=True,
            pain_profile="linear_s12",
        )
        world.current_pain = world._pain_at_position((5, 0))
        for tick in range(1, 41):
            world._advance_hunger(tick)
        self.assertAlmostEqual(world.hunger, 0.4)
        self.assertAlmostEqual(world.current_effective_pain, 0.3)
        self.assertGreaterEqual(
            len([
                row for row in world.hunger_event_records
                if row["event"] == "INCREMENT"
            ]),
            4,
        )

        world.environment.pos = (5, 5)
        world.current_pain = world._pain_at_position((5, 5))
        world._advance_hunger(41)
        self.assertEqual(world.hunger, 0.0)
        self.assertAlmostEqual(
            world.current_effective_pain,
            5 / 9,
        )
        self.assertEqual(
            world.hunger_event_records[-1]["event"],
            "RESET",
        )

    def test_s13_top5_metric_matches_argmax_scale(self):
        state = {
            ("v:V_EDGE_0_0", "UP"): 10.0,
            ("v:V_EDGE_0_1", "UP"): 9.0,
            ("v:V_EDGE_0_2", "UP"): 8.0,
            ("v:V_EDGE_0_3", "UP"): 7.0,
            ("v:V_EDGE_0_4", "UP"): 6.0,
            ("v:V_EDGE_0_5", "UP"): 1.0,
            ("v:V_EDGE_1_0", "DOWN"): 9.0,
            ("v:V_EDGE_1_1", "DOWN"): 9.0,
            ("v:V_EDGE_1_2", "DOWN"): 9.0,
            ("v:V_EDGE_1_3", "DOWN"): 9.0,
            ("v:V_EDGE_1_4", "DOWN"): 9.0,
        }
        up = _directional_weight_metric(state, "UP")
        down = _directional_weight_metric(state, "DOWN")
        self.assertEqual(up["top5_mean"], 8.0)
        self.assertEqual(down["top5_mean"], 9.0)
        self.assertGreater(down["top5_mean"], up["top5_mean"])
        self.assertEqual(up["max_edge"], 10.0)
        self.assertEqual(up["total_sum_reference_only"], 41.0)

    def test_s14_hunger_safe_move_never_learns_but_danger_move_can(self):
        spine = Spine(
            hebbian_learning=True,
            learned_action_selection=True,
            three_factor_learning=True,
            pain_valence_learning=True,
            hunger_exploration_enabled=True,
            pain_threshold=0.1,
            stdp_seed=9,
        )
        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 10.0)
        spine.handle_event(Event(
            10.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 1,
                "action": "UP",
                "action_source": "HUNGER_EXPLORATION",
                "trigger_source": "HUNGER",
                "counts_as_danger": False,
                "surprise_value": 1.0,
                "pain_before": 0.1,
                "pain_after": 0.0,
            },
        ))
        self.assertEqual(spine.dopamine_history, [])
        self.assertEqual(spine.action_weights, {})

        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 11.0)
        spine.handle_event(Event(
            11.1,
            Priority.NORMAL,
            "World",
            None,
            "world.action_done",
            {
                "tick": 2,
                "action": "DOWN",
                "action_source": "HUNGER_EXPLORATION",
                "trigger_source": "HUNGER",
                "counts_as_danger": True,
                "surprise_value": 1.0,
                "pain_before": 0.6,
                "pain_after": 0.3,
            },
        ))
        self.assertEqual(len(spine.dopamine_history), 1)
        self.assertEqual(
            spine.dopamine_history[0]["trigger_source"],
            "HUNGER",
        )
        self.assertEqual(spine.dopamine_history[0]["dopamine"], 1.0)

    def test_s15_pain_band_and_hunger_increment(self):
        world = ClosedLoopWorld(
            start=(5, 0),
            phase_shift_tick=100,
            max_ticks=200,
            phase2_hazard_rows=(0, 1),
            phase2_reset_position=(5, 5),
            pain_profile="linear_s15",
            hunger_enabled=True,
            hunger_increment=0.02,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 9)),
            1.0,
        )
        world.environment_shift()
        self.assertAlmostEqual(
            world._pain_at_position((5, 1)),
            1.0,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 2)),
            7 / 8,
        )
        self.assertAlmostEqual(
            world._pain_at_position((5, 9)),
            0.0,
        )
        world.current_pain = 0.0
        world._advance_hunger(1)
        self.assertAlmostEqual(world.hunger, 0.02)

    def test_s16_stuck_clear_requires_real_pain_change(self):
        world = ClosedLoopWorld(
            pain_profile="linear_s12",
            hunger_increment=0.01,
            stuck_reset_requires_pain_change=True,
        )
        world.direction_stuck_counts["UP"] = 2
        world._update_direction_memory(
            "UP",
            moved=True,
            collision=False,
            delta_pain=0.0,
        )
        self.assertEqual(world.direction_stuck_counts["UP"], 2)
        world._update_direction_memory(
            "UP",
            moved=True,
            collision=False,
            delta_pain=0.1,
        )
        self.assertEqual(world.direction_stuck_counts["UP"], 2)
        world._update_direction_memory(
            "UP",
            moved=True,
            collision=False,
            delta_pain=0.1,
        )
        self.assertEqual(world.direction_stuck_counts["UP"], 0)

    def test_s16_hunger_argmax_uses_stuck_penalty(self):
        spine = Spine(
            learned_action_selection=True,
            hunger_exploration_enabled=True,
            hunger_selection_mode="stuck_adjusted_argmax",
            stdp_seed=9,
        )
        spine._remember_visuals({"v:V_EDGE_1_1": 1.0}, 10.0)
        spine.action_weights[("v:V_EDGE_1_1", "UP")] = 100.0
        spine.action_weights[("v:V_EDGE_1_1", "DOWN")] = 1.0
        chosen, _ = spine._select_stuck_adjusted_action(
            10.1,
            tick=1,
            stuck_counts={
                "UP": 1000,
                "DOWN": 0,
                "LEFT": 0,
                "RIGHT": 0,
            },
        )
        self.assertEqual(chosen, "DOWN")

    def test_eventbus_max_backlog_halts(self):
        bus = EventBus(max_queue_backlog=1)
        bus._push(Event(
            1.0,
            Priority.NORMAL,
            "World",
            None,
            "world.tick",
        ))
        with self.assertRaises(BrainHalt) as caught:
            bus._push(Event(
                2.0,
                Priority.NORMAL,
                "World",
                None,
                "world.tick",
            ))
        self.assertEqual(caught.exception.code, "MAX_EVENT_BACKLOG")

    def test_deterministic_replay(self):
        payloads = [
            _payload(1, ["v:V_AGENT_0_0"]),
            _payload(2, ["v:V_CELL_ON_0_1"]),
        ]
        first = ModuleRegistryV2("retrieval")
        second = ModuleRegistryV2("retrieval")
        first_metrics = first.run_s1(payloads)
        second_metrics = second.run_s1(payloads)
        first_trace = [
            (
                x.timestamp,
                x.priority,
                x.source_module,
                x.target_module,
                x.topic,
                x.event_seq,
            )
            for x in first.bus.trace
        ]
        second_trace = [
            (
                x.timestamp,
                x.priority,
                x.source_module,
                x.target_module,
                x.topic,
                x.event_seq,
            )
            for x in second.bus.trace
        ]
        self.assertEqual(first_metrics, second_metrics)
        self.assertEqual(first_trace, second_trace)

    def test_event_trace_fields(self):
        registry = ModuleRegistryV2()
        registry.run_s1([_payload(1, ["v:V_AGENT_0_0"])])
        self.assertTrue(registry.bus.trace)
        for row in registry.bus.trace:
            self.assertIsInstance(row.timestamp, float)
            self.assertIsInstance(row.source_module, str)
            self.assertIsInstance(row.topic, str)
            self.assertIsInstance(row.payload_summary, str)

    def test_no_extra_modules(self):
        class Extra:
            module_id = "Extra"

            def bind(self, bus):
                return None

        bus = EventBus()
        with self.assertRaises(BrainHalt) as caught:
            bus.register(Extra())
        self.assertEqual(caught.exception.code, "MODULE_BOUNDARY_VIOLATION")

    def test_surprise_operator_contract(self):
        a = predictive({"v:a"}, {"v:b"})
        b = retrieval({"v:a"}, {"v:b"})
        self.assertTrue(0.0 <= a.surprise_value <= 1.0)
        self.assertTrue(0.0 <= b.surprise_value <= 1.0)
        self.assertEqual(a.focus_node, "v:a")
        self.assertEqual(b.focus_node, "v:a")

    def test_deadlock_metrics_recorded(self):
        bus = EventBus(max_simulation_time=0.01)
        bus.inject_world_tick(_payload(1, ["v:V_AGENT_0_0"]))
        with self.assertRaises(BrainHalt):
            bus.run_until_idle(1)
        self.assertGreaterEqual(bus.fallback_trigger_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
