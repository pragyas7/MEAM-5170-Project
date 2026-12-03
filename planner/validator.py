"""Exact PDDL state-space validator for `domain.pddl` (mobile-grasp-push).

Supports :strips, :typing, :negative-preconditions, and :conditional-effects
(held objects ride along on drive-forward, drive-backward, and push).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from env.geometry import OPPOSITE
from env.pddl import SymbolicProblem

VALID_HEADINGS = {"north", "east", "south", "west"}
VALID_ARMS = {"stowed", "extended-low"}


@dataclass
class PDDLState:
    robot_at: str
    facing: str
    arm_at: str = "stowed"
    hand_open: bool = True
    holding: set[str] = field(default_factory=set)
    obj_at: dict[str, str] = field(default_factory=dict)
    door_open: dict[str, bool] = field(default_factory=dict)

    def copy(self) -> "PDDLState":
        return PDDLState(
            robot_at=self.robot_at,
            facing=self.facing,
            arm_at=self.arm_at,
            hand_open=self.hand_open,
            holding=set(self.holding),
            obj_at=dict(self.obj_at),
            door_open=dict(self.door_open),
        )

    def summary(self) -> str:
        held = ",".join(sorted(self.holding)) if self.holding else "none"
        hand = "open" if self.hand_open else "closed"
        objs = ", ".join(f"{k}@{v}" for k, v in sorted(self.obj_at.items()))
        if self.door_open:
            doors = ", ".join(f"{k}={'open' if v else 'closed'}" for k, v in sorted(self.door_open.items()))
            return f"robot@{self.robot_at} facing={self.facing} arm={self.arm_at} hand={hand} holding={held} [{objs}] doors=[{doors}]"
        return f"robot@{self.robot_at} facing={self.facing} arm={self.arm_at} hand={hand} holding={held} [{objs}]"


@dataclass
class ValidationResult:
    ok: bool
    goal_satisfied: bool
    error: str | None = None
    failed_step: int | None = None
    message: str = ""
    final_state: PDDLState | None = None
    trace: list[tuple[list[str], PDDLState]] = field(default_factory=list)


def initial_state(problem: SymbolicProblem) -> PDDLState:
    return PDDLState(
        robot_at=problem.robot_loc,
        facing=problem.heading,
        arm_at="stowed",
        hand_open=True,
        holding=set(),
        obj_at={o.name: o.loc for o in problem.objects},
        door_open={d.name: d.door_open for d in problem.doors},
    )


def _edge_set(problem: SymbolicProblem) -> set[tuple[str, str, str]]:
    edges: set[tuple[str, str, str]] = set()
    for e in problem.edges:
        edges.add((e.a, e.b, e.heading))
        edges.add((e.b, e.a, OPPOSITE[e.heading]))
    return edges


def _door_edges(problem: SymbolicProblem) -> dict[tuple[str, str], str]:
    mapping: dict[tuple[str, str], str] = {}
    for d in problem.doors:
        pairs = d.crossing_edges or [(d.a, d.m), (d.b, d.m)]
        for u, v in pairs:
            mapping[(u, v)] = d.name
            mapping[(v, u)] = d.name
    return mapping


def check_goal(problem: SymbolicProblem, state: PDDLState) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for atom in problem.goal:
        if atom[0] == "obj-at":
            if state.obj_at.get(atom[1]) != atom[2]:
                missing.append(f"(obj-at {atom[1]} {atom[2]}) [currently at {state.obj_at.get(atom[1])}]")
        elif atom[0] == "robot-at":
            if state.robot_at != atom[1]:
                missing.append(f"(robot-at {atom[1]}) [currently at {state.robot_at}]")
        else:
            missing.append(f"unknown goal atom {atom}")
    return len(missing) == 0, missing


def step_action(
    problem: SymbolicProblem,
    state: PDDLState,
    action: list[str],
    edges: set[tuple[str, str, str]],
    locs: set[str],
    objs: set[str],
    no_turn: set[str],
    door_edges: dict[tuple[str, str], str] | None = None,
) -> tuple[PDDLState | None, str | None]:
    """Apply one PDDL action. Returns `(next_state, error_message)`."""
    if not action:
        return None, "empty action"
    door_edges = door_edges if door_edges is not None else _door_edges(problem)
    doors = {d.name for d in problem.doors}
    name, args = action[0], action[1:]
    nxt = state.copy()

    def closed_door_error(a: str, b: str) -> str | None:
        d = door_edges.get((a, b))
        if d is not None and not state.door_open.get(d, False):
            return f"precondition failed: hinged door {d} between {a} and {b} is closed (call open-door first)"
        return None

    if name == "turn":
        if len(args) != 3:
            return None, f"turn expects 3 args, got {len(args)}"
        loc, h1, h2 = args
        if loc not in locs:
            return None, f"unknown loc {loc}"
        if h1 not in VALID_HEADINGS or h2 not in VALID_HEADINGS:
            return None, f"invalid heading in turn({loc}, {h1}, {h2})"
        if state.robot_at != loc:
            return None, f"precondition (robot-at {loc}) failed (robot is at {state.robot_at})"
        if state.facing != h1:
            return None, f"precondition (facing {h1}) failed (robot faces {state.facing})"
        if loc in no_turn:
            return None, f"precondition (not (no-turn {loc})) failed ({loc} is a no-turn waypoint)"
        nxt.facing = h2
        return nxt, None

    if name == "drive-forward":
        if len(args) != 3:
            return None, f"drive-forward expects 3 args, got {len(args)}"
        a, b, h = args
        if state.robot_at != a:
            return None, f"precondition (robot-at {a}) failed (robot is at {state.robot_at})"
        if state.facing != h:
            return None, f"precondition (facing {h}) failed (robot faces {state.facing})"
        if (a, b, h) not in edges:
            return None, f"precondition (edge {a} {b} {h}) failed (no such edge)"
        if err := closed_door_error(a, b):
            return None, err
        nxt.robot_at = b
        for o in state.holding:
            nxt.obj_at[o] = b
        return nxt, None

    if name == "drive-backward":
        if len(args) != 4:
            return None, f"drive-backward expects 4 args, got {len(args)}"
        a, b, h, g = args
        if state.robot_at != a:
            return None, f"precondition (robot-at {a}) failed (robot is at {state.robot_at})"
        if state.facing != h:
            return None, f"precondition (facing {h}) failed (robot faces {state.facing})"
        if OPPOSITE.get(h) != g:
            return None, f"precondition (opposite {h} {g}) failed"
        if (a, b, g) not in edges:
            return None, f"precondition (edge {a} {b} {g}) failed (no such edge)"
        if err := closed_door_error(a, b):
            return None, err
        nxt.robot_at = b
        for o in state.holding:
            nxt.obj_at[o] = b
        return nxt, None

    if name == "open-door":
        if len(args) != 4:
            return None, f"open-door expects 4 args, got {len(args)}"
        d, a, b, h = args
        if d not in doors:
            return None, f"unknown door {d}"
        if state.robot_at != a:
            return None, f"precondition (robot-at {a}) failed (robot is at {state.robot_at})"
        if state.facing != h:
            return None, f"precondition (facing {h}) failed (robot faces {state.facing})"
        if (a, b, h) not in edges:
            return None, f"precondition (edge {a} {b} {h}) failed (no such edge)"
        d_obj = next((x for x in problem.doors if x.name == d), None)
        if d_obj is None or (a, b) not in ((d_obj.a, d_obj.m), (d_obj.b, d_obj.m)):
            return None, f"precondition (door-between {d} {a} {b}) failed (must open from door approach toward {d}_m)"
        if state.door_open.get(d, False):
            return None, f"precondition (door-closed {d}) failed ({d} is already open)"
        if not state.hand_open:
            return None, "precondition (hand-open) failed (release held object before opening door)"
        nxt.door_open[d] = True
        return nxt, None

    if name == "move-arm":
        if len(args) != 2:
            return None, f"move-arm expects 2 args, got {len(args)}"
        c1, c2 = args
        if c1 not in VALID_ARMS or c2 not in VALID_ARMS:
            return None, f"invalid arm config in move-arm({c1}, {c2})"
        if state.arm_at != c1:
            return None, f"precondition (arm-at {c1}) failed (arm is {state.arm_at})"
        nxt.arm_at = c2
        return nxt, None

    if name == "close-hand":
        if len(args) != 0:
            return None, f"close-hand expects 0 args, got {len(args)}"
        if not state.hand_open:
            return None, "precondition (hand-open) failed (hand is already closed)"
        nxt.hand_open = False
        return nxt, None

    if name == "open-hand":
        if len(args) != 0:
            return None, f"open-hand expects 0 args, got {len(args)}"
        if state.hand_open:
            return None, "precondition (hand-closed) failed (hand is already open)"
        nxt.hand_open = True
        nxt.holding.clear()
        return nxt, None

    if name == "grasp":
        if len(args) != 2:
            return None, f"grasp expects 2 args, got {len(args)}"
        o, loc = args
        if o not in objs:
            return None, f"unknown object {o}"
        if state.robot_at != loc:
            return None, f"precondition (robot-at {loc}) failed (robot is at {state.robot_at})"
        if state.obj_at.get(o) != loc:
            return None, f"precondition (obj-at {o} {loc}) failed ({o} is at {state.obj_at.get(o)})"
        if not state.hand_open:
            return None, "precondition (hand-open) failed (hand is closed)"
        if state.arm_at != "extended-low":
            return None, f"precondition (arm-at extended-low) failed (arm is {state.arm_at})"
        nxt.holding.add(o)
        nxt.hand_open = False
        return nxt, None

    if name == "push":
        if len(args) != 4:
            return None, f"push expects 4 args, got {len(args)}"
        o, a, b, h = args
        if o not in objs:
            return None, f"unknown object {o}"
        if state.robot_at != a:
            return None, f"precondition (robot-at {a}) failed (robot is at {state.robot_at})"
        if state.obj_at.get(o) != a:
            return None, f"precondition (obj-at {o} {a}) failed ({o} is at {state.obj_at.get(o)})"
        if state.facing != h:
            return None, f"precondition (facing {h}) failed (robot faces {state.facing})"
        if (a, b, h) not in edges:
            return None, f"precondition (edge {a} {b} {h}) failed (no such edge)"
        if err := closed_door_error(a, b):
            return None, err
        if state.arm_at != "extended-low":
            return None, f"precondition (arm-at extended-low) failed (arm is {state.arm_at})"
        if state.hand_open:
            return None, "precondition (hand-closed) failed (hand is open)"
        if o in state.holding:
            return None, f"precondition (not (holding {o})) failed (robot is holding {o})"
        nxt.robot_at = b
        nxt.obj_at[o] = b
        for x in state.holding:
            nxt.obj_at[x] = b
        return nxt, None

    return None, f"unknown action {name!r}"


def _state_guidance(
    problem: SymbolicProblem,
    state: PDDLState,
    edges: set[tuple[str, str, str]],
    no_turn: set[str],
    door_edges: dict[tuple[str, str], str],
    failed_act: list[str] | None = None,
) -> str:
    """Build concise, actionable PDDL state + legal next moves for feedback repair."""
    loc = state.robot_at
    opp = OPPOSITE.get(state.facing, "?")
    out_edges = sorted((h, nb) for (a, nb, h) in edges if a == loc)
    edge_txt = ", ".join(f"{h}->{nb}" for h, nb in out_edges) if out_edges else "none"
    hints: list[str] = [
        f"State before step: {state.summary()}",
        f"Outgoing edges from {loc}: {edge_txt}",
    ]
    closed_here = {nb: door_edges[(loc, nb)] for _, nb in out_edges if (loc, nb) in door_edges and not state.door_open.get(door_edges[(loc, nb)], False)}
    bwd_cands = [f"(drive-backward {loc} {nb} {state.facing} {opp})" for h, nb in out_edges if h == opp and nb not in closed_here]
    fwd_cands = [f"(drive-forward {loc} {nb} {state.facing})" for h, nb in out_edges if h == state.facing and nb not in closed_here]
    if failed_act:
        op = failed_act[0]
        if op == "drive-backward":
            hints.append(
                f"drive-backward takes 4 args (from to facing opp); currently at {loc} facing={state.facing} (opp={opp})"
                + (f"; valid backward: {', '.join(bwd_cands)}" if bwd_cands else "")
            )
        elif op == "drive-forward" and fwd_cands:
            hints.append(f"Valid drive-forward from {loc}: {', '.join(fwd_cands)}")
        elif op == "turn" and loc in no_turn:
            hints.append(f"{loc} is [no-turn]; use drive-backward instead of turning here" + (f": {', '.join(bwd_cands)}" if bwd_cands else ""))
    if loc in no_turn and not (failed_act and failed_act[0] == "turn"):
        hints.append(f"{loc} is [no-turn] (cannot turn here)")
    return "\n".join(hints)


def validate_plan(problem: SymbolicProblem, plan: list[list[str]]) -> ValidationResult:
    """Validate an entire PDDL plan against `problem` and check whether all goals hold."""
    state = initial_state(problem)
    edges = _edge_set(problem)
    locs = {w.name for w in problem.waypoints}
    objs = {o.name for o in problem.objects}
    no_turn = set(problem.no_turn)
    door_edges = _door_edges(problem)
    trace: list[tuple[list[str], PDDLState]] = []

    if not plan:
        goal_ok, missing = check_goal(problem, state)
        if goal_ok:
            return ValidationResult(True, True, message="empty plan already satisfies goal", final_state=state)
        return ValidationResult(
            False,
            False,
            error="pddl_invalid",
            failed_step=0,
            message="empty plan; unsatisfied goals: " + "; ".join(missing),
            final_state=state,
        )

    for idx, act in enumerate(plan):
        nxt, err = step_action(problem, state, act, edges, locs, objs, no_turn, door_edges)
        if err is not None or nxt is None:
            act_str = "(" + " ".join(act) + ")"
            guide = _state_guidance(problem, state, edges, no_turn, door_edges, failed_act=act)
            return ValidationResult(
                ok=False,
                goal_satisfied=False,
                error="pddl_invalid",
                failed_step=idx,
                message=f"Step {idx} {act_str} invalid: {err}\n{guide}",
                final_state=state,
                trace=trace,
            )
        state = nxt
        trace.append((list(act), state.copy()))

    goal_ok, missing = check_goal(problem, state)
    if not goal_ok:
        guide = _state_guidance(problem, state, edges, no_turn, door_edges)
        return ValidationResult(
            ok=False,
            goal_satisfied=False,
            error="goal_not_reached",
            failed_step=len(plan) - 1,
            message="Plan is PDDL-valid at every step, but goals not reached: " + "; ".join(missing) + "\n" + guide,
            final_state=state,
            trace=trace,
        )
    return ValidationResult(
        ok=True,
        goal_satisfied=True,
        message=f"PDDL valid ({len(plan)} steps)",
        final_state=state,
        trace=trace,
    )
