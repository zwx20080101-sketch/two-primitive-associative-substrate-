"""L1 three-anchor world: 10x10 canvas, actions, visual events, proprioception."""

from __future__ import annotations

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")
MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
SIZE = 10
K_EVENTS = 8


def a_node(action: str) -> str:
    return f"A_{action}"


def p_pos(x: int, y: int) -> str:
    return f"P_POS_{x}_{y}"


def p_last_a(action: str) -> str:
    return f"P_LAST_A_{action}"


def p_res(result: str) -> str:
    return f"P_RES_{result}"


def p_coll(flag: bool) -> str:
    return f"P_COLL_{1 if flag else 0}"


def p_trail_new(flag: bool) -> str:
    return f"P_TRAIL_NEW_{1 if flag else 0}"


def p_stable(flag: bool) -> str:
    return f"P_STABLE_{1 if flag else 0}"


def v_agent(x: int, y: int) -> str:
    return f"V_AGENT_{x}_{y}"


def v_trail(x: int, y: int) -> str:
    return f"V_TRAIL_{x}_{y}"


def v_cell_on(x: int, y: int) -> str:
    return f"V_CELL_ON_{x}_{y}"


def v_cell_off(x: int, y: int) -> str:
    return f"V_CELL_OFF_{x}_{y}"


V_COLLISION = "V_COLLISION"
V_OVERFLOW = "V_OVERFLOW"
P_EXT_1 = "P_EXT_1"


def all_nodes() -> list[str]:
    nodes = {a_node(a) for a in ACTIONS}
    nodes |= {p_pos(x, y) for x in range(SIZE) for y in range(SIZE)}
    nodes |= {p_last_a(a) for a in ACTIONS}
    nodes |= {p_res(r) for r in ("MOVED", "BLOCKED", "STAYED")}
    nodes |= {p_coll(False), p_coll(True), p_trail_new(False), p_trail_new(True),
              p_stable(False), p_stable(True)}
    nodes |= {v_agent(x, y) for x in range(SIZE) for y in range(SIZE)}
    nodes |= {v_trail(x, y) for x in range(SIZE) for y in range(SIZE)}
    nodes |= {v_cell_on(x, y) for x in range(SIZE) for y in range(SIZE)}
    nodes |= {v_cell_off(x, y) for x in range(SIZE) for y in range(SIZE)}
    nodes |= {V_COLLISION, V_OVERFLOW, P_EXT_1}
    return sorted(nodes)


class World:
    def __init__(self, start: tuple[int, int] = (0, 0)):
        self.pos = start
        self.trail: set[tuple[int, int]] = {start}

    def initial_visual(self) -> list[str]:
        """t=0 deterministic initial observation: occupancy 0->1, no trail event."""
        return [v_agent(*self.pos), v_cell_on(*self.pos)]

    def step(self, action: str) -> dict:
        if action not in ACTIONS:
            raise ValueError(f"unknown action: {action!r}")
        old = self.pos
        collision = False

        if action == "STAY":
            new = old
            result = "STAYED"
        else:
            dx, dy = MOVES[action]
            cand = (old[0] + dx, old[1] + dy)
            if 0 <= cand[0] < SIZE and 0 <= cand[1] < SIZE:
                new = cand
                result = "MOVED"
            else:
                new = old
                result = "BLOCKED"
                collision = True

        self.pos = new
        visual = [v_agent(*new)]
        if result == "MOVED":
            visual.append(v_cell_off(*old))
            visual.append(v_cell_on(*new))

        trail_new = new not in self.trail
        if trail_new:
            visual.append(v_trail(*new))
            self.trail.add(new)
        if collision:
            visual.append(V_COLLISION)
        if len(visual) > K_EVENTS:
            visual.append(V_OVERFLOW)

        return {
            "pos_before": old,
            "pos_after": new,
            "action": action,
            "result": result,
            "collision": collision,
            "trail_new": trail_new,
            "stable": new == old,
            "visual": visual,
        }


def proprio_nodes(pos: tuple[int, int], last_action: str | None, result: str,
                  collision: bool, trail_new: bool, stable: bool) -> set[str]:
    nodes = {
        p_pos(*pos),
        p_res(result),
        p_coll(collision),
        p_trail_new(trail_new),
        p_stable(stable),
    }
    if last_action is not None:
        nodes.add(p_last_a(last_action))
    return nodes


def seed_action(pos: tuple[int, int], last_action: str | None) -> dict:
    seed = {p_pos(*pos): 1.0}
    if last_action is not None:
        seed[p_last_a(last_action)] = 1.0
        seed[a_node(last_action)] = 1.0
    return seed
