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
    gentle_carry: bool = False
    obj_at: dict[str, str] = field(default_factory=dict)
    locked_doors: set[str] = field(default_factory=set)
    closed_doors: set[str] = field(default_factory=set)
    edge_closed: set[tuple[str, str]] = field(default_factory=set)

    def copy(self) -> "PDDLState":
        return PDDLState(
            robot_at=self.robot_at,
            facing=self.facing,
            arm_at=self.arm_at,
            hand_open=self.hand_open,
            holding=set(self.holding),
            gentle_carry=self.gentle_carry,
            obj_at=dict(self.obj_at),
            locked_doors=set(self.locked_doors),
            closed_doors=set(self.closed_doors),
            edge_closed=set(self.edge_closed),
        )

    def summary(self) -> str:
        held = ",".join(sorted(self.holding)) if self.holding else "none"
        hand = "open" if self.hand_open else "closed"
        objs = ", ".join(f"{k}@{v}" for k, v in sorted(self.obj_at.items()))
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
    locked_doors = {d.name for d in problem.doors if d.has_door and d.locked}
    closed_doors = {d.name for d in problem.doors if d.has_door}
    edge_closed: set[tuple[str, str]] = set()
    for d in problem.doors:
        if d.has_door:
            for u, v in d.edges:
                edge_closed.add((u, v))
    return PDDLState(
        robot_at=problem.robot_loc,
        facing=problem.heading,
        arm_at="stowed",
        hand_open=True,
        holding=set(),
        gentle_carry=False,
        obj_at={o.name: o.loc for o in problem.objects},
        locked_doors=locked_doors,
        closed_doors=closed_doors,
        edge_closed=edge_closed,
    )


def _door_maps(problem: SymbolicProblem) -> tuple[set[str], set[tuple[str, str, str]], set[tuple[str, str, str]], dict[str, list[tuple[str, str]]]]:
    doors: set[str] = set()
    button_for: set[tuple[str, str, str]] = set()
    door_approaches: set[tuple[str, str, str]] = set()
    door_edges: dict[str, list[tuple[str, str]]] = {}
    for d in problem.doors:
        if not d.has_door:
            continue
        doors.add(d.name)
        if d.button_wp and d.button_heading:
            button_for.add((d.name, d.button_wp, d.button_heading))
        ha = "east" if d.axis == "x" else "north"
        door_approaches.add((d.name, d.approach_a, ha))
        door_approaches.add((d.name, d.approach_b, OPPOSITE[ha]))
        door_edges[d.name] = list(d.edges)
    return doors, button_for, door_approaches, door_edges


def _edge_set(problem: SymbolicProblem) -> set[tuple[str, str, str]]:
    edges: set[tuple[str, str, str]] = set()
    for e in problem.edges:
        edges.add((e.a, e.b, e.heading))
        edges.add((e.b, e.a, OPPOSITE[e.heading]))
    return edges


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
    door_info: tuple[set[str], set[tuple[str, str, str]], set[tuple[str, str, str]], dict[str, list[tuple[str, str]]]] | None = None,
) -> tuple[PDDLState | None, str | None]:
    """Apply one PDDL action. Returns `(next_state, error_message)`."""
    if not action:
        return None, "empty action"
    name, args = action[0], action[1:]
    nxt = state.copy()
    if door_info is None:
        door_info = _door_maps(problem)
    doors, button_for, door_approaches, door_edges = door_info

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
        if (a, b) in state.edge_closed:
            return None, f"precondition (not (edge-closed {a} {b})) failed (door is closed)"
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
        if (a, b) in state.edge_closed:
            return None, f"precondition (not (edge-closed {a} {b})) failed (door is closed)"
        nxt.robot_at = b
        for o in state.holding:
            nxt.obj_at[o] = b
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
        nxt.gentle_carry = False
        nxt.holding.clear()
        return nxt, None

    if name in ("grasp", "grasp-gentle"):
        if len(args) != 2:
            return None, f"{name} expects 2 args, got {len(args)}"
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
        if name == "grasp-gentle":
            nxt.gentle_carry = True
        return nxt, None

    if name in ("push", "push-gentle"):
        if len(args) != 4:
            return None, f"{name} expects 4 args, got {len(args)}"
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
        if (a, b) in state.edge_closed:
            return None, f"precondition (not (edge-closed {a} {b})) failed (door is closed)"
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

    if name == "press-button":
        if len(args) != 3:
            return None, f"press-button expects 3 args, got {len(args)}"
        d, loc, h = args
        if d not in doors:
            return None, f"unknown door {d}"
        if state.robot_at != loc:
            return None, f"precondition (robot-at {loc}) failed (robot is at {state.robot_at})"
        if state.facing != h:
            return None, f"precondition (facing {h}) failed (robot faces {state.facing})"
        if (d, loc, h) not in button_for:
            return None, f"precondition (button-for {d} {loc} {h}) failed"
        if d not in state.locked_doors:
            return None, f"precondition (door-locked {d}) failed ({d} is already unlocked)"
        if not state.hand_open:
            return None, "precondition (hand-open) failed"
        if state.arm_at != "stowed":
            return None, f"precondition (arm-at stowed) failed (arm is {state.arm_at})"
        nxt.locked_doors.discard(d)
        return nxt, None

    if name == "open-door":
        if len(args) != 3:
            return None, f"open-door expects 3 args, got {len(args)}"
        d, loc, h = args
        if d not in doors:
            return None, f"unknown door {d}"
        if state.robot_at != loc:
            return None, f"precondition (robot-at {loc}) failed (robot is at {state.robot_at})"
        if state.facing != h:
            return None, f"precondition (facing {h}) failed (robot faces {state.facing})"
        if (d, loc, h) not in door_approaches:
            return None, f"precondition (door-approach {d} {loc} {h}) failed"
        if d in state.locked_doors:
            return None, f"precondition (not (door-locked {d})) failed ({d} is locked)"
        if d not in state.closed_doors:
            return None, f"precondition (door-closed {d}) failed ({d} is already open)"
        if not state.hand_open:
            return None, "precondition (hand-open) failed"
        if state.arm_at != "stowed":
            return None, f"precondition (arm-at stowed) failed (arm is {state.arm_at})"
        nxt.closed_doors.discard(d)
        for u, v in door_edges.get(d, []):
            nxt.edge_closed.discard((u, v))
        return nxt, None

    return None, f"unknown action {name!r}"


def validate_plan(problem: SymbolicProblem, plan: list[list[str]]) -> ValidationResult:
    """Validate an entire PDDL plan against `problem` and check whether all goals hold."""
    state = initial_state(problem)
    edges = _edge_set(problem)
    locs = {w.name for w in problem.waypoints}
    objs = {o.name for o in problem.objects}
    no_turn = set(problem.no_turn)
    door_info = _door_maps(problem)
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
        nxt, err = step_action(problem, state, act, edges, locs, objs, no_turn, door_info)
        if err is not None or nxt is None:
            act_str = "(" + " ".join(act) + ")"
            return ValidationResult(
                ok=False,
                goal_satisfied=False,
                error="pddl_invalid",
                failed_step=idx,
                message=f"Step {idx} {act_str} invalid: {err}",
                final_state=state,
                trace=trace,
            )
        state = nxt
        trace.append((list(act), state.copy()))

    goal_ok, missing = check_goal(problem, state)
    if not goal_ok:
        return ValidationResult(
            ok=False,
            goal_satisfied=False,
            error="goal_not_reached",
            failed_step=len(plan) - 1,
            message="Plan is PDDL-valid at every step, but goals not reached: " + "; ".join(missing),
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
