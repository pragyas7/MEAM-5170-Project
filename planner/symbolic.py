"""Exact graph-search PDDL planners and faithful Chain-of-Thought trace generator.

Provides:
- `naive_plan(layout)`: shortest purely symbolic plan ignoring hidden physics
  (ignores blocked doorways, no_turn_arm, heavy/slippery/fragile, narrow doors).
- `solve_symbolic(layout, ...)`: configurable search planner (push vs grasp,
  stow-before-turn, blocker clearing, doorway clearance).
- `candidate_plans(layout)`: diverse candidate plans for MuJoCo physics labeling
  (yielding both feasible winners for SFT and PDDL-valid/physics-failed negatives for DPO).
- `plan_to_cot(problem, plan)`: builds exact `<reasoning>...</reasoning><plan>...</plan>`
  matching the format expected by `generate_plans.py`.
"""
from __future__ import annotations

import heapq
import itertools
import math
from typing import Literal

from env.geometry import OPPOSITE
from env.models import BoxState, Layout
from env.pddl import SymbolicProblem, hinged_door_crossing_edges, layout_to_symbolic
from planner.validator import PDDLState, initial_state, validate_plan

HEADINGS = ("north", "east", "south", "west")
Mode = Literal["grasp", "push", "auto"]


def _build_adj(layout: Layout) -> dict[str, list[tuple[str, str, float, float]]]:
    """Return adjacency map: wp -> list[(neighbor, heading, length, min_width)]."""
    adj: dict[str, list[tuple[str, str, float, float]]] = {w.name: [] for w in layout.waypoints}
    for e in layout.edges:
        adj[e.a].append((e.b, e.heading, e.length, e.min_width))
        adj[e.b].append((e.a, OPPOSITE[e.heading], e.length, e.min_width))
    return adj


def _door_edges(layout: Layout) -> dict[tuple[str, str], str]:
    """Map every doorway-crossing `(u, v)` edge pair to hinged doorway names."""
    edges: dict[tuple[str, str], str] = {}
    for dname, pairs in hinged_door_crossing_edges(layout).items():
        for u, v in pairs:
            edges[(u, v)] = dname
            edges[(v, u)] = dname
    return edges


def _move_robot_only(
    adj: dict[str, list[tuple[str, str, float, float]]],
    state: PDDLState,
    target_wp: str,
    *,
    no_turn: set[str],
    no_turn_arm: set[str],
    blocked_wps: set[str],
    respect_arm_turn: bool = True,
    target_heading: str | None = None,
    end_arm: str | None = None,
    forward_into_target: bool = False,
    door_edges: dict[tuple[str, str], str] | None = None,
) -> tuple[list[list[str]], PDDLState] | None:
    """Exact Dijkstra for moving the robot (not holding anything) to `target_wp`."""
    init_closed = frozenset(d for d, is_open in state.door_open.items() if not is_open)
    start = (state.robot_at, state.facing, state.arm_at, init_closed)
    pq: list[tuple[float, int, tuple[str, str, str, frozenset[str]]]] = [(0.0, 0, start)]
    best: dict[tuple[str, str, str, frozenset[str]], float] = {start: 0.0}
    parent: dict[tuple[str, str, str, frozenset[str]], tuple[tuple[str, str, str, frozenset[str]], list[str]]] = {}
    counter = 1

    while pq:
        cost, _, cur = heapq.heappop(pq)
        if cost > best.get(cur, float("inf")) + 1e-9:
            continue
        wp, h, arm, closed = cur
        if wp == target_wp:
            if (target_heading is None or h == target_heading) and (end_arm is None or arm == end_arm):
                actions: list[list[str]] = []
                node = cur
                while node in parent:
                    prev, act = parent[node]
                    actions.append(act)
                    node = prev
                actions.reverse()
                nxt = state.copy()
                nxt.robot_at, nxt.facing, nxt.arm_at = wp, h, arm
                for dname in init_closed - closed:
                    nxt.door_open[dname] = True
                return actions, nxt

        # 1. Move arm
        other_arm = "stowed" if arm == "extended-low" else "extended-low"
        nxt_state = (wp, h, other_arm, closed)
        nc = cost + 0.6
        if nc < best.get(nxt_state, float("inf")):
            best[nxt_state] = nc
            parent[nxt_state] = (cur, ["move-arm", arm, other_arm])
            heapq.heappush(pq, (nc, counter, nxt_state))
            counter += 1

        # 2. Turn in place (prefer turning with arm stowed; avoid turning right on top of a box at target_wp)
        can_turn_here = wp not in no_turn and (not respect_arm_turn or arm == "stowed" or wp not in no_turn_arm)
        if forward_into_target and wp == target_wp and wp != state.robot_at:
            can_turn_here = False
        arm_penalty = 0.35 if arm == "extended-low" else 0.0
        if can_turn_here:
            for nh in HEADINGS:
                if nh == h:
                    continue
                nxt_state = (wp, nh, arm, closed)
                nc = cost + 1.0 + arm_penalty
                if nc < best.get(nxt_state, float("inf")):
                    best[nxt_state] = nc
                    parent[nxt_state] = (cur, ["turn", wp, h, nh])
                    heapq.heappush(pq, (nc, counter, nxt_state))
                    counter += 1

        # 3. Open closed hinged door / drive forward / drive backward
        opp = OPPOSITE[h]
        for nb, eh, elen, _ in adj[wp]:
            d_req = door_edges.get((wp, nb)) if door_edges else None
            if d_req is not None and d_req in closed:
                if eh == h and state.hand_open and nb == f"{d_req}_m" and wp in (f"{d_req}_a", f"{d_req}_b"):
                    nxt_state = (wp, h, arm, closed - {d_req})
                    nc = cost + 1.2 + arm_penalty
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, ["open-door", d_req, wp, nb, h])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1
                continue
            if nb in blocked_wps and nb != target_wp:
                continue
            # If a dropped box sits at `state.robot_at` ahead of `state.facing`, only retreat opposite `state.facing`
            if wp == state.robot_at and wp in blocked_wps and eh != OPPOSITE[state.facing]:
                continue
            if eh == h:
                nxt_state = (nb, h, arm, closed)
                nc = cost + elen + 0.5 + arm_penalty
                if nc < best.get(nxt_state, float("inf")):
                    best[nxt_state] = nc
                    parent[nxt_state] = (cur, ["drive-forward", wp, nb, h])
                    heapq.heappush(pq, (nc, counter, nxt_state))
                    counter += 1
            elif eh == opp:
                if forward_into_target and nb == target_wp:
                    continue
                nxt_state = (nb, h, arm, closed)
                nc = cost + elen + 0.65 + arm_penalty
                if nc < best.get(nxt_state, float("inf")):
                    best[nxt_state] = nc
                    parent[nxt_state] = (cur, ["drive-backward", wp, nb, h, opp])
                    heapq.heappush(pq, (nc, counter, nxt_state))
                    counter += 1

    return None


def _box_width_for_heading(box: BoxState, heading: str) -> float:
    # Conservative swept width across a doorway accounting for 90-degree turns while carried
    return max(box.sx, box.sy)


def _transport_box_grasp(
    adj: dict[str, list[tuple[str, str, float, float]]],
    state: PDDLState,
    box: BoxState,
    target_wp: str,
    *,
    no_turn: set[str],
    no_turn_arm: set[str],
    blocked_wps: set[str],
    respect_arm_turn: bool,
    respect_door_width: bool,
    margin: float,
    door_edges: dict[tuple[str, str], str] | None = None,
    alcoves: set[str] | None = None,
) -> tuple[list[list[str]], PDDLState] | None:
    """Grasp `box` at its current waypoint, drive/pull to `target_wp`, then release."""
    src = state.obj_at[box.name]
    if src == target_wp:
        return [], state.copy()

    # Determine valid arrival/departure headings at `src` and search full grasp+carry+release
    # First move robot to `src` with arm extended-low and hand open.
    # Try every reachable arrival heading at `src` (important for no-turn alcoves!).
    best_total: tuple[float, list[list[str]], PDDLState] | None = None

    # If robot is already at `src`, keep its current heading so it grasps the box it is already facing!
    cand_headings = (state.facing,) if state.robot_at == src else HEADINGS
    for start_h in cand_headings:
        pre = _move_robot_only(
            adj,
            state,
            src,
            no_turn=no_turn,
            no_turn_arm=no_turn_arm,
            blocked_wps=blocked_wps - {src},
            respect_arm_turn=respect_arm_turn,
            target_heading=start_h,
            end_arm="extended-low",
            forward_into_target=True,
            door_edges=door_edges,
        )
        if pre is None:
            continue
        pre_acts, mid = pre
        setup = list(pre_acts)
        if not mid.hand_open:
            setup.append(["open-hand"])
            mid.hand_open = True
            mid.holding.clear()
        setup.append(["grasp", box.name, src])
        mid.holding.add(box.name)
        mid.hand_open = False

        # Dijkstra while holding box (arm must stay extended-low!)
        start = (src, start_h)
        pq: list[tuple[float, int, tuple[str, str]]] = [(0.0, 0, start)]
        best: dict[tuple[str, str], float] = {start: 0.0}
        parent: dict[tuple[str, str], tuple[tuple[str, str], list[str]]] = {}
        counter = 1

        while pq:
            cost, _, cur = heapq.heappop(pq)
            if cost > best.get(cur, float("inf")) + 1e-9:
                continue
            wp, h = cur
            if wp == target_wp:
                carry: list[list[str]] = []
                node = cur
                while node in parent:
                    prev, act = parent[node]
                    carry.append(act)
                    node = prev
                carry.reverse()
                carry.append(["open-hand"])
                end = mid.copy()
                end.robot_at = target_wp
                end.facing = h
                end.obj_at[box.name] = target_wp
                end.hand_open = True
                end.holding.clear()
                full = setup + carry
                total_cost = len(setup) + cost + 1.0
                if best_total is None or total_cost < best_total[0]:
                    best_total = (total_cost, full, end)
                break

            # Turn while holding: forbidden at no_turn AND (if respect_arm_turn) no_turn_arm!
            # Prefer backing into a room center before turning so swept carried boxes never clip side walls.
            can_turn_here = wp not in no_turn and (not respect_arm_turn or wp not in no_turn_arm)
            if can_turn_here:
                t_cost = 1.15 if wp.endswith("_c") else 3.2
                for nh in HEADINGS:
                    if nh == h:
                        continue
                    nxt_state = (wp, nh)
                    nc = cost + t_cost
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, ["turn", wp, h, nh])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1

            opp = OPPOSITE[h]
            for nb, eh, elen, min_w in adj[wp]:
                d_req = door_edges.get((wp, nb)) if door_edges else None
                if d_req is not None and not mid.door_open.get(d_req, False):
                    continue
                if nb in blocked_wps and nb != target_wp:
                    continue
                if respect_door_width and min_w < _box_width_for_heading(box, eh) + 2.0 * margin:
                    continue
                # Avoid carrying a box onto an intermediate waypoint whose forward neighbor <= 1.05 m holds another box
                nose_blocked = (
                    nb != target_wp
                    and any(nn in blocked_wps and nl < 1.05 for nn, nh2, nl, _ in adj[nb] if nh2 == h)
                )
                extra_fwd = 4.0 if nose_blocked else 0.0
                if eh == h:
                    nxt_state = (nb, h)
                    nc = cost + elen + 0.6 + extra_fwd
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, ["drive-forward", wp, nb, h])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1
                elif eh == opp:
                    # Never back rear-first into a dead-end alcove while holding a box ahead (hits back wall)
                    if alcoves and nb in alcoves:
                        continue
                    nxt_state = (nb, h)
                    nc = cost + elen + 0.7
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, ["drive-backward", wp, nb, h, opp])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1

    if best_total is None:
        return None
    return best_total[1], best_total[2]


def _transport_box_push(
    adj: dict[str, list[tuple[str, str, float, float]]],
    state: PDDLState,
    box: BoxState,
    target_wp: str,
    *,
    no_turn: set[str],
    no_turn_arm: set[str],
    blocked_wps: set[str],
    respect_arm_turn: bool,
    respect_door_width: bool,
    margin: float,
    door_edges: dict[tuple[str, str], str] | None = None,
    alcoves: set[str] | None = None,
) -> tuple[list[list[str]], PDDLState] | None:
    """Push `box` from its current waypoint to `target_wp` (stowing arm before turns if needed)."""
    src = state.obj_at[box.name]
    if src == target_wp:
        return [], state.copy()

    best_total: tuple[float, list[list[str]], PDDLState] | None = None
    # If robot is already at `src`, keep its current heading so it grasps the box it is already facing!
    cand_headings = (state.facing,) if state.robot_at == src else HEADINGS
    for start_h in cand_headings:
        pre = _move_robot_only(
            adj,
            state,
            src,
            no_turn=no_turn,
            no_turn_arm=no_turn_arm,
            blocked_wps=blocked_wps - {src},
            respect_arm_turn=respect_arm_turn,
            target_heading=start_h,
            end_arm="extended-low",
            forward_into_target=True,
            door_edges=door_edges,
        )
        if pre is None:
            continue
        pre_acts, mid = pre
        setup = list(pre_acts)
        if mid.holding:
            setup.append(["open-hand"])
            mid.hand_open = True
            mid.holding.clear()
        if mid.hand_open:
            setup.append(["close-hand"])
            mid.hand_open = False

        start = (src, start_h, "extended-low")
        pq: list[tuple[float, int, tuple[str, str, str]]] = [(0.0, 0, start)]
        best: dict[tuple[str, str, str], float] = {start: 0.0}
        parent: dict[tuple[str, str, str], tuple[tuple[str, str, str], list[str]]] = {}
        counter = 1

        while pq:
            cost, _, cur = heapq.heappop(pq)
            if cost > best.get(cur, float("inf")) + 1e-9:
                continue
            wp, h, arm = cur
            if wp == target_wp:
                push_acts: list[list[str]] = []
                node = cur
                while node in parent:
                    prev, act = parent[node]
                    push_acts.append(act)
                    node = prev
                push_acts.reverse()
                end = mid.copy()
                end.robot_at = target_wp
                end.facing = h
                end.arm_at = arm
                end.obj_at[box.name] = target_wp
                full = setup + push_acts
                total_cost = len(setup) + cost
                if best_total is None or total_cost < best_total[0]:
                    best_total = (total_cost, full, end)
                break

            # Move arm (allows stowing before turning at no_turn_arm!)
            other_arm = "stowed" if arm == "extended-low" else "extended-low"
            nxt_state = (wp, h, other_arm)
            nc = cost + 0.6
            if nc < best.get(nxt_state, float("inf")):
                best[nxt_state] = nc
                parent[nxt_state] = (cur, ["move-arm", arm, other_arm])
                heapq.heappush(pq, (nc, counter, nxt_state))
                counter += 1

            # Turn in place
            can_turn_here = wp not in no_turn and (not respect_arm_turn or arm == "stowed" or wp not in no_turn_arm)
            if can_turn_here:
                for nh in HEADINGS:
                    if nh == h:
                        continue
                    nxt_state = (wp, nh, arm)
                    nc = cost + 1.0
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, ["turn", wp, h, nh])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1

            # Push forward along heading (requires arm extended-low)
            if arm == "extended-low":
                for nb, eh, elen, min_w in adj[wp]:
                    if eh != h:
                        continue
                    d_req = door_edges.get((wp, nb)) if door_edges else None
                    if d_req is not None and not mid.door_open.get(d_req, False):
                        continue
                    if nb in blocked_wps and nb != target_wp:
                        continue
                    if respect_door_width and min_w < _box_width_for_heading(box, eh) + 2.0 * margin:
                        continue
                    nxt_state = (nb, h, arm)
                    nc = cost + elen + 0.6
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, ["push", box.name, wp, nb, h])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1

    if best_total is None:
        return None
    return best_total[1], best_total[2]


def _choose_box_mode(layout: Layout, box: BoxState, mode: Mode) -> Literal["grasp", "push"]:
    if mode in ("grasp", "push"):
        return mode
    # Physics-aware automatic selection:
    # - fragile or slippery boxes prefer grasp (if within gripper payload mass)
    # - boxes heavier than max_grasp_mass MUST be pushed
    # - boxes whose sliding friction exceeds max_push_force MUST be grasped
    rb = layout.robot
    req_push = box.mu * box.mass * 9.81
    can_push = req_push <= rb.max_push_force
    can_grasp = box.mass <= rb.max_grasp_mass
    if (box.fragile or box.mu < 0.35) and can_grasp:
        return "grasp"
    if not can_grasp and can_push:
        return "push"
    if not can_push and can_grasp:
        return "grasp"
    return "grasp" if can_grasp else "push"


def _retreat_after_drop(acts: list[list[str]], state: PDDLState, blocked_wps: set[str]) -> tuple[list[list[str]], PDDLState]:
    """Step back one edge after dropping a box so the robot never drives forward through it."""
    last_drive = None
    for a in reversed(acts):
        if a[0] in ("drive-forward", "push"):
            last_drive = a
            break
        if a[0] == "drive-backward":
            return acts, state
    if last_drive is None:
        return acts, state
    if last_drive[0] == "drive-forward":
        prev_wp, cur_wp, h = last_drive[1], last_drive[2], last_drive[3]
    else:
        prev_wp, cur_wp, h = last_drive[2], last_drive[3], last_drive[4]
    if cur_wp != state.robot_at or h != state.facing or prev_wp in blocked_wps:
        return acts, state
    out = list(acts)
    st = state.copy()
    if not st.hand_open:
        out.append(["open-hand"])
        st.hand_open = True
        st.holding.clear()
    if st.arm_at == "extended-low":
        out.append(["move-arm", "extended-low", "stowed"])
        st.arm_at = "stowed"
    opp = OPPOSITE[h]
    out.append(["drive-backward", cur_wp, prev_wp, h, opp])
    st.robot_at = prev_wp
    return out, st


def _clear_blocker(
    layout: Layout,
    adj: dict[str, list[tuple[str, str, float, float]]],
    state: PDDLState,
    blocker: BoxState,
    goal_wps: set[str],
    robot_goals: list,
    *,
    no_turn: set[str],
    no_turn_arm: set[str],
    respect_arm_turn: bool,
    mode: Mode,
) -> tuple[list[list[str]], PDDLState] | None:
    """Move a doorway-blocking box out of its doorway onto a clear off-path waypoint."""
    b_wp = state.obj_at[blocker.name]
    wp_map = {w.name: w for w in layout.waypoints}
    # Prefer leaf/degree-1 spots/alcoves (never lie on a bridge!) over intermediate spots, then room centers
    candidates = [
        w.name
        for w in layout.waypoints
        if w.name != b_wp
        and w.kind in ("spot", "zone", "alcove", "room-center")
        and w.name not in goal_wps
    ]
    bx, by = wp_map[b_wp].x, wp_map[b_wp].y
    kind_rank = {"spot": 0, "zone": 0, "alcove": 1, "room-center": 2}
    candidates.sort(
        key=lambda n: (
            0 if len(adj[n]) <= 1 else 1,
            kind_rank.get(wp_map[n].kind, 3),
            math.hypot(wp_map[n].x - bx, wp_map[n].y - by),
        )
    )

    chosen = _choose_box_mode(layout, blocker, mode)
    order = [chosen, "push" if chosen == "grasp" else "grasp"] if mode == "auto" else [chosen]
    for m in order:
        for dst in candidates[:12]:
            fn = _transport_box_push if m == "push" else _transport_box_grasp
            res = fn(
                adj,
                state,
                blocker,
                dst,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=set(),
                respect_arm_turn=respect_arm_turn,
                respect_door_width=False,  # blocker is already inside the door and sized to fit out
                margin=layout.robot.margin,
                door_edges=_door_edges(layout),
            )
            if res is None:
                continue
            acts, nxt_state = _retreat_after_drop(res[0], res[1], {dst})
            # Verify dropping at `dst` does not trap the robot from reaching any robot_goal
            if robot_goals:
                occupied = {nxt_state.obj_at[b.name] for b in layout.state.boxes}
                ok = True
                test_st = nxt_state
                for rg in robot_goals:
                    chk = _move_robot_only(
                        adj,
                        test_st,
                        rg.waypoint,
                        no_turn=no_turn,
                        no_turn_arm=no_turn_arm,
                        blocked_wps=occupied,
                        respect_arm_turn=respect_arm_turn,
                        door_edges=_door_edges(layout),
                    )
                    if chk is None:
                        ok = False
                        break
                    test_st = chk[1]
                if not ok:
                    continue
            return acts, nxt_state
    return None


def _solve_box_sequence(
    layout: Layout,
    adj: dict[str, list[tuple[str, str, float, float]]],
    init_state: PDDLState,
    box_goals: list,
    robot_goals: list,
    *,
    mode: Mode,
    no_turn: set[str],
    no_turn_arm: set[str],
    respect_arm_turn: bool,
    respect_blockers: bool,
    respect_door_width: bool,
) -> list[list[str]] | None:
    state = init_state.copy()
    plan: list[list[str]] = []
    door_edges = _door_edges(layout)
    alcoves = {w.name for w in layout.waypoints if w.kind == "alcove"}

    def try_transport(cur_state: PDDLState, box: BoxState, dst: str, blocked: set[str]):
        chosen = _choose_box_mode(layout, box, mode)
        modes_to_try = [chosen, "push" if chosen == "grasp" else "grasp"] if mode == "auto" else [chosen]
        for m in modes_to_try:
            fn = _transport_box_push if m == "push" else _transport_box_grasp
            kw = dict(
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=blocked,
                respect_arm_turn=respect_arm_turn,
                respect_door_width=respect_door_width,
                margin=layout.robot.margin,
                door_edges=door_edges,
            )
            if m == "grasp":
                kw["alcoves"] = alcoves
            moved = fn(adj, cur_state, box, dst, **kw)
            if moved is not None:
                return moved
        return None

    for g_idx, atom in enumerate(box_goals):
        assert atom.object is not None
        box = layout.state.box(atom.object)
        other_boxes = {state.obj_at[b.name] for b in layout.state.boxes if b.name != box.name} if respect_blockers else set()
        moved = try_transport(state, box, atom.waypoint, other_boxes)
        if moved is None and any(not is_open for is_open in state.door_open.values()):
            # Open closed hinged doors so carried/pushed boxes can pass through
            open_acts: list[list[str]] = []
            st_open = state.copy()
            for dname, is_open in list(st_open.door_open.items()):
                if not is_open:
                    step_open = _move_robot_only(
                        adj,
                        st_open,
                        f"{dname}_m",
                        no_turn=no_turn,
                        no_turn_arm=no_turn_arm,
                        blocked_wps=other_boxes | {state.obj_at[box.name]},
                        respect_arm_turn=respect_arm_turn,
                        door_edges=door_edges,
                    )
                    if step_open is not None:
                        open_acts.extend(step_open[0])
                        st_open = step_open[1]
            retry = try_transport(st_open, box, atom.waypoint, other_boxes)
            if retry is not None:
                moved = (open_acts + retry[0], retry[1])
        if moved is None:
            return None
        acts, state = moved
        has_more = (g_idx + 1 < len(box_goals)) or bool(robot_goals)
        if has_more and respect_blockers:
            acts, state = _retreat_after_drop(acts, state, other_boxes)
        plan.extend(acts)

    for atom in robot_goals:
        occupied = {state.obj_at[b.name] for b in layout.state.boxes} if respect_blockers else set()
        # Avoid driving forward directly through the box just released at `state.robot_at`
        moved = _move_robot_only(
            adj,
            state,
            atom.waypoint,
            no_turn=no_turn,
            no_turn_arm=no_turn_arm,
            blocked_wps=occupied,
            respect_arm_turn=respect_arm_turn,
            door_edges=door_edges,
        )
        if moved is None:
            return None
        acts, state = moved
        plan.extend(acts)
    return plan


def solve_symbolic(
    layout: Layout,
    *,
    mode: Mode = "auto",
    respect_arm_turn: bool = True,
    respect_blockers: bool = True,
    respect_door_width: bool = True,
    reverse_box_order: bool = False,
) -> list[list[str]] | None:
    """Generate a PDDL plan under the chosen physical awareness knobs."""
    problem = layout_to_symbolic(layout)
    adj = _build_adj(layout)
    state = initial_state(problem)
    no_turn = set(layout.no_turn)
    no_turn_arm = set(layout.no_turn_arm)
    prefix: list[list[str]] = []

    box_goals = [a for a in layout.goal.atoms if a.kind == "box_at"]
    if reverse_box_order and len(box_goals) > 1:
        box_goals = list(reversed(box_goals))
    robot_goals = [a for a in layout.goal.atoms if a.kind == "robot_at"]
    goal_wps = {a.waypoint for a in layout.goal.atoms}

    # 1. Clear any doorway blocker if respect_blockers is on and it isn't itself a box_goal
    goal_box_names = {a.object for a in box_goals}
    if respect_blockers:
        for b in layout.state.boxes:
            if b.blocking and b.name not in goal_box_names:
                cleared = _clear_blocker(
                    layout,
                    adj,
                    state,
                    b,
                    goal_wps,
                    robot_goals,
                    no_turn=no_turn,
                    no_turn_arm=no_turn_arm,
                    respect_arm_turn=respect_arm_turn,
                    mode=mode,
                )
                if cleared is not None:
                    acts, state = cleared
                    prefix.extend(acts)

    # 2. Relocate each goal box (trying box-goal permutations when multiple boxes exist) + robot goals
    if reverse_box_order and len(box_goals) > 1:
        orders = [tuple(box_goals)]
    else:
        orders = list(itertools.permutations(box_goals)) if (len(box_goals) > 1 and respect_blockers) else [tuple(box_goals)]
    best_tail: list[list[str]] | None = None
    for order in orders:
        tail = _solve_box_sequence(
            layout,
            adj,
            state,
            list(order),
            robot_goals,
            mode=mode,
            no_turn=no_turn,
            no_turn_arm=no_turn_arm,
            respect_arm_turn=respect_arm_turn,
            respect_blockers=respect_blockers,
            respect_door_width=respect_door_width,
        )
        if tail is not None and (best_tail is None or len(tail) < len(best_tail)):
            best_tail = tail
    if best_tail is None:
        return None
    plan = prefix + best_tail

    val = validate_plan(problem, plan)
    if not val.ok:
        return None
    return plan


def naive_plan(layout: Layout) -> list[list[str]]:
    """Purely symbolic baseline: ignores blockers, no_turn_arm, narrow doors, and box physics."""
    plan = solve_symbolic(
        layout,
        mode="grasp",
        respect_arm_turn=False,
        respect_blockers=False,
        respect_door_width=False,
    )
    if plan is None:
        plan = solve_symbolic(
            layout,
            mode="push",
            respect_arm_turn=False,
            respect_blockers=False,
            respect_door_width=False,
        )
    return plan or []


def candidate_plans(layout: Layout) -> list[tuple[str, list[list[str]]]]:
    """Generate deduplicated candidate PDDL plans covering both physics-aware and naive strategies."""
    specs = [
        ("auto_full", dict(mode="auto", respect_arm_turn=True, respect_blockers=True, respect_door_width=True)),
        ("grasp_safe", dict(mode="grasp", respect_arm_turn=True, respect_blockers=True, respect_door_width=True)),
        ("push_safe", dict(mode="push", respect_arm_turn=True, respect_blockers=True, respect_door_width=True)),
        ("grasp_naive", dict(mode="grasp", respect_arm_turn=False, respect_blockers=False, respect_door_width=False)),
        ("push_naive", dict(mode="push", respect_arm_turn=False, respect_blockers=False, respect_door_width=False)),
        ("grasp_no_arm_check", dict(mode="grasp", respect_arm_turn=False, respect_blockers=True, respect_door_width=False)),
        ("push_no_arm_check", dict(mode="push", respect_arm_turn=False, respect_blockers=True, respect_door_width=False)),
    ]
    if sum(1 for a in layout.goal.atoms if a.kind == "box_at") > 1:
        specs.insert(1, ("auto_rev", dict(mode="auto", respect_arm_turn=True, respect_blockers=True, respect_door_width=True, reverse_box_order=True)))
    seen: set[str] = set()
    out: list[tuple[str, list[list[str]]]] = []
    for tag, kw in specs:
        p = solve_symbolic(layout, **kw)
        if not p:
            continue
        key = "\n".join(" ".join(a) for a in p)
        if key not in seen:
            seen.add(key)
            out.append((tag, p))
    return out


def _group_plan_phases(plan: list[list[str]]) -> list[str]:
    """Compress consecutive movement actions into concise macro-steps for compact CoT."""
    phases: list[str] = []
    i = 0
    while i < len(plan):
        act = plan[i]
        op = act[0]
        if op == "drive-forward" and len(act) == 4:
            start, end, h = act[1], act[2], act[3]
            j = i + 1
            while j < len(plan) and plan[j][0] == "drive-forward" and len(plan[j]) == 4 and plan[j][3] == h and plan[j][1] == end:
                end = plan[j][2]
                j += 1
            cnt = j - i
            phases.append(f"drive-forward {start}->{end} ({h}" + (f" x{cnt})" if cnt > 1 else ")"))
            i = j
        elif op == "drive-backward" and len(act) == 5:
            start, end, h, opp = act[1], act[2], act[3], act[4]
            j = i + 1
            while (
                j < len(plan)
                and plan[j][0] == "drive-backward"
                and len(plan[j]) == 5
                and plan[j][3] == h
                and plan[j][4] == opp
                and plan[j][1] == end
            ):
                end = plan[j][2]
                j += 1
            cnt = j - i
            phases.append(f"drive-backward {start}->{end} (facing={h}, opp={opp}" + (f" x{cnt})" if cnt > 1 else ")"))
            i = j
        elif op == "push" and len(act) == 5:
            obj, start, end, h = act[1], act[2], act[3], act[4]
            j = i + 1
            while (
                j < len(plan)
                and plan[j][0] == "push"
                and len(plan[j]) == 5
                and plan[j][1] == obj
                and plan[j][4] == h
                and plan[j][2] == end
            ):
                end = plan[j][3]
                j += 1
            cnt = j - i
            phases.append(f"push {obj} {start}->{end} ({h}" + (f" x{cnt})" if cnt > 1 else ")"))
            i = j
        elif op == "turn" and len(act) == 4:
            phases.append(f"turn {act[1]} ({act[2]}->{act[3]})")
            i += 1
        elif op == "move-arm" and len(act) == 3:
            phases.append(f"arm {act[1]}->{act[2]}")
            i += 1
        elif op == "grasp" and len(act) == 3:
            phases.append(f"grasp {act[1]}@{act[2]}")
            i += 1
        elif op == "open-door" and len(act) == 5:
            phases.append(f"open-door {act[1]} ({act[2]}->{act[3]}, {act[4]})")
            i += 1
        else:
            phases.append(" ".join(act))
            i += 1
    return phases


def plan_to_cot(problem: SymbolicProblem, plan: list[list[str]], *, strategy: str | None = None) -> str:
    """Render a verified PDDL plan as concise `<reasoning>...</reasoning>\\n<plan>...</plan>`."""
    validate_plan(problem, plan)
    init = initial_state(problem)
    goal_str = ", ".join(f"({' '.join(g)})" for g in problem.goal)
    lines = [
        "<reasoning>",
        f"1. Goal: {goal_str}. Init: {init.summary()}.",
    ]
    if strategy:
        lines.append(f"2. Strategy: {strategy}")
        step_num = 3
    else:
        obj_notes = []
        for o in problem.objects:
            lbls = "/".join(o.labels) if o.labels else "standard"
            obj_notes.append(f"{o.name}({lbls}@{o.loc})")
        nt_note = ", ".join(problem.no_turn) if problem.no_turn else "none"
        lines.append(
            f"2. Strategy: Objects [{', '.join(obj_notes)}]; no-turn=[{nt_note}]. "
            "Respect clearance, stow arm before tight turns, clear doorway blockers, "
            "and use grasp/pull or push appropriately."
        )
        step_num = 3

    phases = _group_plan_phases(plan)
    chunk_size = 3
    for idx in range(0, len(phases), chunk_size):
        lines.append(f"{step_num}. " + " -> ".join(phases[idx : idx + chunk_size]) + ".")
        step_num += 1

    lines.append(f"{step_num}. Check: preconditions and goal ({goal_str}) hold.")
    lines.append("</reasoning>")
    lines.append("<plan>")
    for act in plan:
        lines.append("(" + " ".join(act) + ")")
    lines.append("</plan>")
    return "\n".join(lines)
