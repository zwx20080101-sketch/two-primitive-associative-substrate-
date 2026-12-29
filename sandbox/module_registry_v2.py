"""S1 five-module registry and fixed subscription topology."""

from __future__ import annotations

from sandbox.event_bus import BrainHalt, EventBus
from sandbox.modules.glia import Glia
from sandbox.modules.hippocampus import Hippocampus
from sandbox.modules.retina import Retina
from sandbox.modules.spine import Spine
from sandbox.modules.workspace import Workspace


class ModuleRegistryV2:
    def __init__(
        self,
        surprise_operator: str = "predictive",
        edge_threshold: float = 0.3,
        chemical_operators: bool = False,
        spine_chemical: bool | None = None,
        hippocampus_input_source: str | None = None,
        hippocampus_rate_threshold: bool | None = None,
        output_gating: bool = False,
        fixed_glia_parameters: dict | None = None,
        workspace_modulation: bool = True,
        enable_workspace: bool = True,
        reflex_action_to_world: bool = False,
        collision_danger_enabled: bool = False,
        hebbian_learning: bool = False,
        learned_action_selection: bool = False,
        stdp_seed: int = 20261103,
        shadow_observer: bool = False,
        three_factor_learning: bool = False,
        exploration_rate: float = 0.0,
        tracked_visual_node: str | None = None,
        dopamine_threshold: float = 0.05,
        pain_valence_learning: bool = False,
        pain_threshold: float = 0.1,
        hunger_exploration_enabled: bool = False,
        hunger_selection_mode: str = "argmax",
    ):
        self.bus = EventBus()
        self.retina = Retina(edge_threshold=edge_threshold)
        spine_chemical = (
            chemical_operators
            if spine_chemical is None
            else bool(spine_chemical)
        )
        self.spine = Spine(
            chemical_operators=spine_chemical,
            output_gating=output_gating,
            initial_glia_parameters=fixed_glia_parameters,
            reflex_action_to_world=reflex_action_to_world,
            hebbian_learning=hebbian_learning,
            learned_action_selection=learned_action_selection,
            stdp_seed=stdp_seed,
            shadow_observer=shadow_observer,
            three_factor_learning=three_factor_learning,
            exploration_rate=exploration_rate,
            tracked_visual_node=tracked_visual_node,
            dopamine_threshold=dopamine_threshold,
            pain_valence_learning=pain_valence_learning,
            pain_threshold=pain_threshold,
            hunger_exploration_enabled=hunger_exploration_enabled,
            hunger_selection_mode=hunger_selection_mode,
        )
        self.glia = Glia(
            emit_spine_activity=not spine_chemical,
            fixed_parameters=fixed_glia_parameters,
        )
        self.hippocampus = Hippocampus(
            chemical_operators=(
                chemical_operators
                if hippocampus_rate_threshold is None
                else bool(hippocampus_rate_threshold)
            ),
            input_source=hippocampus_input_source or (
                "spine_topk" if chemical_operators else "retina"
            ),
            use_rate_threshold=hippocampus_rate_threshold,
            collision_danger_enabled=collision_danger_enabled,
        )
        self.workspace = (
            Workspace(
                surprise_operator=surprise_operator,
                send_modulation_requests=workspace_modulation,
            )
            if enable_workspace
            else None
        )
        self.modules = {
            module.module_id: module
            for module in (
                self.retina,
                self.spine,
                self.glia,
                self.hippocampus,
                self.workspace,
            )
            if module is not None
        }
        expected_modules = 5 if enable_workspace else 4
        if len(self.modules) != expected_modules:
            raise BrainHalt(
                "MODULE_BOUNDARY_VIOLATION",
                f"expected {expected_modules} modules",
            )
        for module in self.modules.values():
            self.bus.register(module)

    def run_s1(self, payloads: list[dict]) -> dict:
        for payload in payloads:
            self.bus.inject_world_tick(payload)
        metrics = self.bus.run_until_idle(
            target_world_ticks=len(payloads),
            max_simulation_time=1000.0,
        )
        metrics["warnings"] = self.workspace.warnings.as_dict()
        return metrics

