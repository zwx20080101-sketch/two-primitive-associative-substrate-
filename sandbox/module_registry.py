"""M1 modular sandbox topology over independent vendored L0 instances."""

from __future__ import annotations

from dataclasses import dataclass

from sandbox.l0_handle import HaltError, L0Handle
from sandbox.l1_world import ACTIONS, all_nodes

MODULE_VISUAL = "L0-Visual"
MODULE_ACTION = "L0-Action"
MODULE_PROPRIO = "L0-Proprio"
MODULE_BINDING = "Binding"
MODULES = (
    MODULE_VISUAL,
    MODULE_ACTION,
    MODULE_PROPRIO,
    MODULE_BINDING,
)

VISUAL_MODALITY = "visual"
ACTION_MODALITY = "action"
PROPRIO_MODALITY = "proprio"

MODULE_NAMESPACES = {
    MODULE_VISUAL: "v:",
    MODULE_ACTION: "a:",
    MODULE_PROPRIO: "p:",
    MODULE_BINDING: "b:",
}
MODALITY_NAMESPACES = {
    VISUAL_MODALITY: "v:",
    ACTION_MODALITY: "a:",
    PROPRIO_MODALITY: "p:",
}
BINDING_PREFIX_TO_MODALITY = {
    "v": VISUAL_MODALITY,
    "a": ACTION_MODALITY,
    "p": PROPRIO_MODALITY,
}
RESERVED_MODALITY_NAMESPACES = {
    "smell": "s:",
    "touch": "t:",
}


@dataclass(frozen=True)
class ModuleDictionary:
    module: str
    namespace: str
    nodes: frozenset[str]

    @property
    def size(self) -> int:
        return len(self.nodes)


@dataclass(frozen=True)
class VisualExpectation:
    action_node: str
    binding_nonzero_count: int
    binding_total_nodes: int
    visual_seeds: tuple[str, ...]
    visual_activated_count: int
    visual_expected: tuple[str, ...]
    empty_candidate: bool
    seed_overlap: tuple[str, ...]


class ModuleRegistry:
    """Own four isolated L0Handle instances with fixed namespaces."""

    def __init__(self) -> None:
        original = all_nodes()
        visual = tuple(f"v:{node}" for node in original if node.startswith("V_"))
        action = tuple(f"a:{action}" for action in ACTIONS)
        proprio = tuple(
            f"p:{node}"
            for node in original
            if node.startswith("P_") and node != "P_EXT_1"
        )
        binding = tuple(
            f"b:{node}"
            for node in (*visual, *action, *proprio)
        )

        self.dictionaries = {
            MODULE_VISUAL: ModuleDictionary(
                MODULE_VISUAL, "v:", frozenset(visual)
            ),
            MODULE_ACTION: ModuleDictionary(
                MODULE_ACTION, "a:", frozenset(action)
            ),
            MODULE_PROPRIO: ModuleDictionary(
                MODULE_PROPRIO, "p:", frozenset(proprio)
            ),
            MODULE_BINDING: ModuleDictionary(
                MODULE_BINDING, "b:", frozenset(binding)
            ),
        }
        self.reserved_modalities = dict(RESERVED_MODALITY_NAMESPACES)

        self._handles = {
            module: L0Handle(time_decay_lambda=0.0, inhibition=0.0)
            for module in MODULES
        }
        self._last_write_tick: dict[str, int] = {}
        self._initialize_fixed_dictionaries()

    def _initialize_fixed_dictionaries(self) -> None:
        for module, spec in self.dictionaries.items():
            handle = self._handles[module]
            for node in sorted(spec.nodes):
                handle.learn([node], t=0)

    def dictionary(self, module: str) -> ModuleDictionary:
        return self.dictionaries[module]

    def node_count(self, module: str) -> int:
        return len(self._handles[module].state_snapshot()["nodes"])

    def connection_count(self, module: str) -> int:
        return len(self._handles[module].state_snapshot()["connections"])

    def clock(self, module: str) -> float:
        return self._handles[module].get_clock()

    def activate(self, module: str,
                 start: dict[str, float]) -> dict[str, float]:
        return self._handles[module].activate(start)

    def snapshot(self, module: str) -> dict:
        return self._handles[module].state_snapshot()

    def _raise_isolation(self, module: str, node: str,
                         reason: str) -> None:
        raise HaltError(
            "MODULE_ISOLATION_VIOLATION",
            f"module={module!r} node={node!r} {reason}",
        )

    def _validate_module_event(self, module: str,
                               nodes: list[str]) -> None:
        if not nodes:
            self._raise_isolation(module, "", "empty event")
        spec = self.dictionaries[module]
        for node in nodes:
            if not node.startswith(spec.namespace):
                self._raise_isolation(
                    module,
                    node,
                    f"expected namespace {spec.namespace!r}",
                )
            if node not in spec.nodes:
                self._raise_isolation(
                    module,
                    node,
                    "node not in preregistered dictionary",
                )

    def _learn(self, module: str, nodes: list[str], tick: int) -> None:
        tick = int(tick)
        handle = self._handles[module]
        if self._last_write_tick.get(module) == tick:
            raise HaltError(
                "MODULE_WRITE_LIMIT_VIOLATION",
                f"module={module!r} tick={tick}",
            )
        if not tick > handle.get_clock():
            raise HaltError(
                "L0_TICK_NOT_MONOTONE",
                f"module={module!r} tick={tick} clock={handle.get_clock()}",
            )
        handle.learn(list(nodes), t=tick)
        self._last_write_tick[module] = tick

    def learn_visual(self, nodes: list[str], tick: int) -> None:
        self._validate_module_event(MODULE_VISUAL, nodes)
        self._learn(MODULE_VISUAL, nodes, tick)

    def learn_action(self, nodes: list[str], tick: int) -> None:
        if len(nodes) > 2:
            self._raise_isolation(
                MODULE_ACTION,
                ",".join(nodes),
                "action transition accepts at most two nodes",
            )
        self._validate_module_event(MODULE_ACTION, nodes)
        self._learn(MODULE_ACTION, nodes, tick)

    def learn_proprio(self, nodes: list[str], tick: int) -> None:
        self._validate_module_event(MODULE_PROPRIO, nodes)
        self._learn(MODULE_PROPRIO, nodes, tick)

    def binding_node(self, node: str) -> str:
        if node not in self.dictionaries[MODULE_VISUAL].nodes and \
           node not in self.dictionaries[MODULE_ACTION].nodes and \
           node not in self.dictionaries[MODULE_PROPRIO].nodes:
            raise HaltError(
                "BINDING_NAMESPACE_VIOLATION",
                f"representative not registered: {node!r}",
            )
        return f"b:{node}"

    def learn_binding(self, nodes: list[str], tick: int) -> None:
        if not nodes:
            raise HaltError(
                "BINDING_NAMESPACE_VIOLATION",
                "empty binding event",
            )
        allowed = self.dictionaries[MODULE_BINDING].nodes
        modalities = []
        for node in nodes:
            if not node.startswith("b:"):
                raise HaltError(
                    "BINDING_NAMESPACE_VIOLATION",
                    f"raw/non-binding node: {node!r}",
                )
            if node not in allowed:
                raise HaltError(
                    "BINDING_NAMESPACE_VIOLATION",
                    f"unregistered binding node: {node!r}",
                )
            parts = node.split(":", 2)
            if (
                len(parts) != 3
                or parts[1] not in BINDING_PREFIX_TO_MODALITY
            ):
                raise HaltError(
                    "BINDING_NAMESPACE_VIOLATION",
                    f"unknown binding modality: {node!r}",
                )
            modalities.append(parts[1])
        if len(modalities) != len(set(modalities)):
            raise HaltError(
                "BINDING_NAMESPACE_VIOLATION",
                "same-modality representatives in one binding event",
            )
        self._learn(MODULE_BINDING, nodes, tick)

    def learn_binding_representatives(
        self,
        representatives: dict[str, str],
        tick: int,
    ) -> list[str]:
        unknown = set(representatives) - set(MODALITY_NAMESPACES)
        if unknown:
            raise HaltError(
                "BINDING_NAMESPACE_VIOLATION",
                f"unknown modalities: {sorted(unknown)}",
            )
        nodes = []
        for modality, node in representatives.items():
            namespace = MODALITY_NAMESPACES[modality]
            if not node.startswith(namespace):
                raise HaltError(
                    "BINDING_NAMESPACE_VIOLATION",
                    f"modality={modality!r} node={node!r}",
                )
            nodes.append(self.binding_node(node))
        self.learn_binding(nodes, tick)
        return nodes

    def top1(self, module: str, start: dict[str, float]) -> str | None:
        activated = self._handles[module].activate(start)
        candidates = [
            node for node in activated
            if node in self.dictionaries[module].nodes
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda node: (-activated[node], node))

    def extract_visual_seeds(self, action_node: str) -> tuple[str, ...]:
        if action_node not in self.dictionaries[MODULE_ACTION].nodes:
            raise HaltError(
                "BINDING_NAMESPACE_VIOLATION",
                f"unknown action representative: {action_node!r}",
            )
        binding_action = self.binding_node(action_node)
        activated = self._handles[MODULE_BINDING].activate(
            {binding_action: 1.0}
        )
        visual_nodes = tuple(sorted(
            node[2:]
            for node, value in activated.items()
            if value > 0 and node.startswith("b:v:")
        ))
        return visual_nodes

    def visual_expectation(self, action_node: str,
                           count: int) -> VisualExpectation:
        if count <= 0:
            raise ValueError("count must be positive")
        binding_action = self.binding_node(action_node)
        binding_activation = self._handles[MODULE_BINDING].activate(
            {binding_action: 1.0}
        )
        visual_seeds = tuple(sorted(
            node[2:]
            for node, value in binding_activation.items()
            if value > 0 and node.startswith("b:v:")
        ))

        visual_activation = (
            self._handles[MODULE_VISUAL].activate(list(visual_seeds))
            if visual_seeds else {}
        )
        ranked = sorted(
            (
                node for node in visual_activation
                if node in self.dictionaries[MODULE_VISUAL].nodes
            ),
            key=lambda node: (-visual_activation[node], node),
        )
        expected = tuple(ranked[:count]) if len(ranked) >= count else ()
        return VisualExpectation(
            action_node=action_node,
            binding_nonzero_count=len(binding_activation),
            binding_total_nodes=self.dictionaries[MODULE_BINDING].size,
            visual_seeds=visual_seeds,
            visual_activated_count=len(ranked),
            visual_expected=expected,
            empty_candidate=not expected,
            seed_overlap=tuple(sorted(set(expected) & set(visual_seeds))),
        )

