"""Retina: thresholded discrete Laplacian followed by top-5 evidence."""

from sandbox.event_bus import Event
from sandbox.modules.base import BrainModule


class Retina(BrainModule):
    module_id = "Retina"
    processing_delay = 0.05
    subscriptions = frozenset({"world.tick"})

    def __init__(self, edge_threshold: float = 0.3, k_edge: int = 5):
        super().__init__()
        self.edge_threshold = float(edge_threshold)
        self.k_edge = int(k_edge)
        self.active_counts: list[int] = []
        self.candidate_counts: list[int] = []
        self.self_edge_ratios: list[float] = []
        self.edge_history: list[dict] = []
        self.timing_history: list[dict] = []

    @staticmethod
    def _laplacian(grid: list[list[float]], x: int, y: int) -> float:
        center = float(grid[x][y])
        left = float(grid[x - 1][y]) if x > 0 else 0.0
        right = float(grid[x + 1][y]) if x < 9 else 0.0
        up = float(grid[x][y - 1]) if y > 0 else 0.0
        down = float(grid[x][y + 1]) if y < 9 else 0.0
        return 4.0 * center - left - right - up - down

    def handle_event(self, event: Event) -> None:
        grid = event.payload.get("grid")
        self_edge_ratio = 0.0
        if grid is None:
            edges = list(event.payload.get("actual_edges", ()))
            candidate_count = len(edges)
        else:
            candidates = []
            total_energy = 0.0
            self_energy = 0.0
            position = event.payload.get("position")
            agent_position = (
                (int(position[0]), int(position[1]))
                if position is not None
                else None
            )
            for x in range(10):
                for y in range(10):
                    magnitude = abs(self._laplacian(grid, x, y))
                    total_energy += magnitude
                    if (
                        agent_position is not None
                        and abs(x - agent_position[0]) <= 1
                        and abs(y - agent_position[1]) <= 1
                    ):
                        self_energy += magnitude
                    if magnitude > self.edge_threshold:
                        candidates.append((magnitude, f"v:V_EDGE_{x}_{y}"))
            candidates.sort(key=lambda item: (-item[0], item[1]))
            candidate_count = len(candidates)
            edges = [node for _, node in candidates[:self.k_edge]]
            self_edge_ratio = (
                self_energy / total_energy if total_energy > 0 else 0.0
            )
        self.active_counts.append(len(edges))
        self.candidate_counts.append(candidate_count)
        self.self_edge_ratios.append(self_edge_ratio)
        timestamp = event.timestamp
        output_event = self.emit(
            "retina.output",
            {
                "tick": event.payload.get("tick"),
                "edges": edges,
                "sparse": len(edges) < 2,
                "candidate_count": candidate_count,
                "self_edge_energy_ratio": self_edge_ratio,
                "position": event.payload.get("position"),
                "action": event.payload.get("action"),
                "collision": bool(event.payload.get("flash", False)),
                "proprio": event.payload.get("proprio", {}),
                "timestamp": timestamp,
                "observation_time": event.timestamp,
            },
            caused_by=event,
        )
        self.timing_history.append({
            "tick": event.payload.get("tick"),
            "world_tick_timestamp": event.timestamp,
            "retina_output_timestamp": output_event.timestamp,
            "self_edge_energy_ratio": self_edge_ratio,
        })
        self.edge_history.append({
            "tick": event.payload.get("tick"),
            "world_tick_timestamp": event.timestamp,
            "retina_output_timestamp": output_event.timestamp,
            "edges": list(edges),
            "candidate_count": candidate_count,
        })
        if event.payload.get("flash"):
            self.emit(
                "retina.flash_signal",
                {
                    "tick": event.payload.get("tick"),
                    "flash_node": edges[0] if edges else None,
                    "intensity": 1.0,
                },
                priority=0,
                target_module="Spine",
                caused_by=event,
            )

