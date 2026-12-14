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
from env.pddl import SymbolicProblem, layout_to_symbolic
from planner.validator import PDDLState, initial_state, validate_plan

HEADINGS = ("north", "east", "south", "west")
Mode = Literal["grasp", "push", "grasp-gentle", "push-gentle", "auto"]


def _build_adj(layout: Layout) -> dict[str, list[tuple[str, str, float, float]]]:
    """Return adjacency map: wp -> list[(neighbor, heading, length, min_width)]."""
    adj: dict[str, list[tuple[str, str, float, float]]] = {w.name: [] for w in layout.waypoints}
    for e in layout.edges:
        adj[e.a].append((e.b, e.heading, e.length, e.min_width))
        adj[e.b].append((e.a, OPPOSITE[e.heading], e.length, e.min_width))
    return adj


def _move_robot_only(
    adj: dict[str, list[tuple[str, str, float, float]]],
    state: PDDLState,
    target_wp: str,
    *,
    no_turn: set[str],
    no_turn_arm: set[str],
    blocked_wps: set[str],
    blocked_edges: set[tuple[str, str]] | None = None,
    respect_arm_turn: bool = True,
    target_heading: str | None = None,
    end_arm: str | None = None,
    forward_into_target: bool = False,
) -> tuple[list[list[str]], PDDLState] | None:
    """Exact Dijkstra for moving the robot (not holding anything) to `target_wp`."""
    blocked_edges = blocked_edges or set()
    start = (state.robot_at, state.facing, state.arm_at)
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
                return actions, nxt

        # 1. Move arm
        other_arm = "stowed" if arm == "extended-low" else "extended-low"
        nxt_state = (wp, h, other_arm)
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
                nxt_state = (wp, nh, arm)
                nc = cost + 1.0 + arm_penalty
                if nc < best.get(nxt_state, float("inf")):
                    best[nxt_state] = nc
                    parent[nxt_state] = (cur, ["turn", wp, h, nh])
                    heapq.heappush(pq, (nc, counter, nxt_state))
                    counter += 1

        # 3. Drive forward / backward (prefer traveling with arm stowed until arrival)
        opp = OPPOSITE[h]
        for nb, eh, elen, _ in adj[wp]:
            if (wp, nb) in blocked_edges:
                continue
            if nb in blocked_wps and nb != target_wp:
                continue
            if eh == h:
                nxt_state = (nb, h, arm)
                nc = cost + elen + 0.5 + arm_penalty
                if nc < best.get(nxt_state, float("inf")):
                    best[nxt_state] = nc
                    parent[nxt_state] = (cur, ["drive-forward", wp, nb, h])
                    heapq.heappush(pq, (nc, counter, nxt_state))
                    counter += 1
            elif eh == opp:
                if forward_into_target and nb == target_wp:
                    continue
                nxt_state = (nb, h, arm)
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
    blocked_edges: set[tuple[str, str]] | None = None,
    respect_arm_turn: bool,
    respect_door_width: bool,
    margin: float,
    gentle: bool = False,
) -> tuple[list[list[str]], PDDLState] | None:
    """Grasp `box` at its current waypoint, drive/pull to `target_wp`, then release."""
    blocked_edges = blocked_edges or set()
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
            blocked_edges=blocked_edges,
            respect_arm_turn=respect_arm_turn,
            target_heading=start_h,
            end_arm="extended-low",
            forward_into_target=True,
        )
        if pre is None:
            continue
        pre_acts, mid = pre
        setup = list(pre_acts)
        if not mid.hand_open:
            setup.append(["open-hand"])
            mid.hand_open = True
            mid.gentle_carry = False
            mid.holding.clear()
        grasp_op = "grasp-gentle" if gentle else "grasp"
        setup.append([grasp_op, box.name, src])
        mid.holding.add(box.name)
        mid.hand_open = False
        mid.gentle_carry = gentle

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
                end.gentle_carry = False
                end.holding.clear()
                full = setup + carry
                total_cost = len(setup) + cost + 1.0
                if best_total is None or total_cost < best_total[0]:
                    best_total = (total_cost, full, end)
                break

            # Turn while holding: forbidden at no_turn AND (if respect_arm_turn) no_turn_arm or wall-adjacent
            # approach/mouth waypoints where the cantilevered held box would swing into the wall!
            can_turn_here = wp not in no_turn and (
                not respect_arm_turn or (wp not in no_turn_arm and not wp.endswith(("_a", "_b", "_m")))
            )
            if can_turn_here:
                for nh in HEADINGS:
                    if nh == h:
                        continue
                    nxt_state = (wp, nh)
                    nc = cost + 1.2
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, ["turn", wp, h, nh])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1

            opp = OPPOSITE[h]
            for nb, eh, elen, min_w in adj[wp]:
                if (wp, nb) in blocked_edges:
                    continue
                if nb in blocked_wps and nb != target_wp:
                    continue
                if respect_door_width and min_w < _box_width_for_heading(box, eh) + 2.0 * margin:
                    continue
                if eh == h:
                    nxt_state = (nb, h)
                    nc = cost + elen + 0.6
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, ["drive-forward", wp, nb, h])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1
                elif eh == opp:
                    # Never back into a dead-end leaf waypoint while carrying a box ahead of the base
                    # (the base would have to enter past the leaf waypoint into the wall behind it).
                    if nb == target_wp and len(adj[nb]) <= 1:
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
    blocked_edges: set[tuple[str, str]] | None = None,
    respect_arm_turn: bool,
    respect_door_width: bool,
    margin: float,
    gentle: bool = False,
) -> tuple[list[list[str]], PDDLState] | None:
    """Push `box` from its current waypoint to `target_wp` (stowing arm before turns if needed)."""
    blocked_edges = blocked_edges or set()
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
            blocked_edges=blocked_edges,
            respect_arm_turn=respect_arm_turn,
            target_heading=start_h,
            end_arm="extended-low",
            forward_into_target=True,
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
                push_op = "push-gentle" if gentle else "push"
                for nb, eh, elen, min_w in adj[wp]:
                    if eh != h:
                        continue
                    if (wp, nb) in blocked_edges:
                        continue
                    if nb in blocked_wps and nb != target_wp:
                        continue
                    if respect_door_width and min_w < _box_width_for_heading(box, eh) + 2.0 * margin:
                        continue
                    nxt_state = (nb, h, arm)
                    nc = cost + elen + 0.6
                    if nc < best.get(nxt_state, float("inf")):
                        best[nxt_state] = nc
                        parent[nxt_state] = (cur, [push_op, box.name, wp, nb, h])
                        heapq.heappush(pq, (nc, counter, nxt_state))
                        counter += 1

    if best_total is None:
        return None
    return best_total[1], best_total[2]


def _surface_between(layout: Layout, wp_a: str, wp_b: str | None) -> set[str]:
    if wp_b is None or wp_a == wp_b:
        fr = layout.waypoint_surface(wp_a)
        return {fr.surface} if fr else set()
    from collections import deque

    adj = layout.wp_adjacency()
    prev: dict[str, str | None] = {wp_a: None}
    q = deque([wp_a])
    while q:
        u = q.popleft()
        if u == wp_b:
            break
        for nb in adj.get(u, []):
            if nb not in prev:
                prev[nb] = u
                q.append(nb)
    path: list[str] = []
    if wp_b in prev:
        cur: str | None = wp_b
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
    else:
        path = [wp_a, wp_b]

    out: set[str] = set()
    for u, v in zip(path, path[1:]):
        wu, wv = layout.waypoint(u), layout.waypoint(v)
        for i in range(9):
            t = i / 8.0
            fr = layout.surface_at(wu.x + t * (wv.x - wu.x), wu.y + t * (wv.y - wu.y))
            if fr is not None:
                out.add(fr.surface)
    return out


def _choose_box_mode(
    layout: Layout,
    box: BoxState,
    mode: Mode,
    *,
    src: str | None = None,
    dst: str | None = None,
    respect_fragile: bool = True,
    respect_surfaces: bool = True,
) -> str:
    if mode in ("grasp", "push", "grasp-gentle", "push-gentle"):
        return mode
    rb = layout.robot
    req_push = box.mu * box.mass * 9.81
    can_push = req_push <= rb.max_push_force
    can_grasp = box.mass <= rb.max_grasp_mass
    surfs = _surface_between(layout, src, dst) if (respect_surfaces and src is not None) else set()
    if respect_fragile and box.fragile:
        return "grasp-gentle" if can_grasp else "push-gentle"
    if "carpet" in surfs and can_grasp:
        return "grasp"
    if "ice" in surfs:
        return "grasp" if can_grasp else "push-gentle"
    if box.mu < 0.35 and can_grasp:
        return "grasp"
    if not can_grasp and can_push:
        return "push"
    if not can_push and can_grasp:
        return "grasp"
    return "grasp" if can_grasp else "push"


def _transport_mode_fn(m: str):
    if m == "grasp":
        return _transport_box_grasp, False
    if m == "grasp-gentle":
        return _transport_box_grasp, True
    if m == "push":
        return _transport_box_push, False
    if m == "push-gentle":
        return _transport_box_push, True
    raise ValueError(m)


def _unlock_and_open_door(
    layout: Layout,
    adj: dict[str, list[tuple[str, str, float, float]]],
    state: PDDLState,
    door_name: str,
    *,
    no_turn: set[str],
    no_turn_arm: set[str],
    respect_arm_turn: bool,
    blocked_wps: set[str],
) -> tuple[list[list[str]], PDDLState] | None:
    d = layout.doorway(door_name)
    if not d.has_door:
        return [], state.copy()
    acts: list[list[str]] = []
    st = state.copy()

    if door_name in st.locked_doors:
        if not d.button_wp or not d.button_heading:
            return None
        mv = _move_robot_only(
            adj,
            st,
            d.button_wp,
            no_turn=no_turn,
            no_turn_arm=no_turn_arm,
            blocked_wps=blocked_wps - {d.button_wp},
            blocked_edges=st.edge_closed,
            respect_arm_turn=respect_arm_turn,
            target_heading=d.button_heading,
            end_arm="stowed",
        )
        if mv is None:
            return None
        mv_acts, st = mv
        acts.extend(mv_acts)
        if not st.hand_open:
            acts.append(["open-hand"])
            st.hand_open = True
            st.gentle_carry = False
            st.holding.clear()
        acts.append(["press-button", door_name, d.button_wp, d.button_heading])
        st.locked_doors.discard(door_name)

    if door_name in st.closed_doors:
        ha = "east" if d.axis == "x" else "north"
        hb = OPPOSITE[ha]
        best_open: tuple[int, list[list[str]], PDDLState, str, str] | None = None
        for ap_wp, ap_h in ((f"{door_name}_a", ha), (f"{door_name}_b", hb)):
            mv = _move_robot_only(
                adj,
                st,
                ap_wp,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=blocked_wps - {ap_wp},
                blocked_edges=st.edge_closed,
                respect_arm_turn=respect_arm_turn,
                target_heading=ap_h,
                end_arm="stowed",
            )
            if mv is not None:
                if best_open is None or len(mv[0]) < best_open[0]:
                    best_open = (len(mv[0]), mv[0], mv[1], ap_wp, ap_h)
        if best_open is None:
            return None
        _, mv_acts, st, ap_wp, ap_h = best_open
        acts.extend(mv_acts)
        if not st.hand_open:
            acts.append(["open-hand"])
            st.hand_open = True
            st.gentle_carry = False
            st.holding.clear()
        acts.append(["open-door", door_name, ap_wp, ap_h])
        st.closed_doors.discard(door_name)
        sym_d_mid = f"{door_name}_m"
        st.edge_closed = {
            (u, v) for (u, v) in st.edge_closed if u != sym_d_mid and v != sym_d_mid
        }
    return acts, st


def _open_needed_doors(
    layout: Layout,
    adj: dict[str, list[tuple[str, str, float, float]]],
    state: PDDLState,
    target_wps: list[str],
    *,
    no_turn: set[str],
    no_turn_arm: set[str],
    respect_arm_turn: bool,
    blocked_wps: set[str],
) -> tuple[list[list[str]], PDDLState]:
    """Unlock and push open any closed doors blocking reachability to `target_wps`."""
    if not state.closed_doors:
        return [], state.copy()
    acts: list[list[str]] = []
    st = state.copy()
    closed_door_by_mid = {f"{d.name}_m": d.name for d in layout.doorways if d.has_door}

    def _unreachable_targets(cur_st: PDDLState) -> list[str]:
        from collections import deque

        seen = {cur_st.robot_at}
        q = deque([cur_st.robot_at])
        while q:
            u = q.popleft()
            for nb, _, _, _ in adj[u]:
                if (u, nb) in cur_st.edge_closed or nb in seen:
                    continue
                if nb in blocked_wps and nb not in target_wps:
                    continue
                seen.add(nb)
                q.append(nb)
        return [t for t in target_wps if t not in seen]

    for _ in range(len(st.closed_doors) + 1):
        missing = _unreachable_targets(st)
        if not missing:
            break
        # Find doors along shortest paths to missing waypoints (ignoring edge_closed)
        opened_any = False
        candidate_doors: list[str] = []
        # Prioritize doors whose mid appears on a shortest path to a missing target
        from collections import deque

        for tgt in missing:
            prev_map: dict[str, str | None] = {st.robot_at: None}
            q = deque([st.robot_at])
            while q:
                u = q.popleft()
                if u == tgt:
                    break
                for nb, _, _, _ in adj[u]:
                    if nb not in prev_map:
                        prev_map[nb] = u
                        q.append(nb)
            if tgt in prev_map:
                cur = tgt
                while cur is not None:
                    if cur in closed_door_by_mid and closed_door_by_mid[cur] in st.closed_doors:
                        dn = closed_door_by_mid[cur]
                        if dn not in candidate_doors:
                            candidate_doors.append(dn)
                    cur = prev_map[cur]
        for dn in list(st.closed_doors):
            if dn not in candidate_doors:
                candidate_doors.append(dn)
        for dn in candidate_doors:
            res = _unlock_and_open_door(
                layout,
                adj,
                st,
                dn,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                respect_arm_turn=respect_arm_turn,
                blocked_wps=blocked_wps,
            )
            if res is not None:
                d_acts, st = res
                acts.extend(d_acts)
                opened_any = True
                break
        if not opened_any:
            break
    return acts, st


def _retreat_after_drop(acts: list[list[str]], state: PDDLState, blocked_wps: set[str]) -> tuple[list[list[str]], PDDLState]:
    """Step back one edge after dropping a box so the robot never drives forward through it."""
    last_drive = None
    for a in reversed(acts):
        if a[0] in ("drive-forward", "push", "push-gentle"):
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
        st.gentle_carry = False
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
    respect_fragile: bool = True,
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

    chosen = _choose_box_mode(layout, blocker, mode, src=b_wp, respect_fragile=respect_fragile)
    if mode == "auto":
        alt = "push" if "grasp" in chosen else ("grasp-gentle" if (respect_fragile and blocker.fragile) else "grasp")
        order = [chosen, alt]
    else:
        order = [chosen]
    for m in order:
        fn, gentle = _transport_mode_fn(m)
        for dst in candidates[:12]:
            res = fn(
                adj,
                state,
                blocker,
                dst,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=set(),
                blocked_edges=state.edge_closed,
                respect_arm_turn=respect_arm_turn,
                respect_door_width=False,  # blocker is already inside the door and sized to fit out
                margin=layout.robot.margin,
                gentle=gentle,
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
                    d_acts, test_st = _open_needed_doors(
                        layout, adj, test_st, [rg.waypoint],
                        no_turn=no_turn, no_turn_arm=no_turn_arm,
                        respect_arm_turn=respect_arm_turn, blocked_wps=occupied,
                    )
                    chk = _move_robot_only(
                        adj,
                        test_st,
                        rg.waypoint,
                        no_turn=no_turn,
                        no_turn_arm=no_turn_arm,
                        blocked_wps=occupied,
                        blocked_edges=test_st.edge_closed,
                        respect_arm_turn=respect_arm_turn,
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
    respect_fragile: bool = True,
    respect_surfaces: bool = True,
) -> list[list[str]] | None:
    state = init_state.copy()
    plan: list[list[str]] = []

    for g_idx, atom in enumerate(box_goals):
        assert atom.object is not None
        box = layout.state.box(atom.object)
        other_boxes = {state.obj_at[b.name] for b in layout.state.boxes if b.name != box.name} if respect_blockers else set()
        d_acts, state = _open_needed_doors(
            layout,
            adj,
            state,
            [state.obj_at[box.name], atom.waypoint],
            no_turn=no_turn,
            no_turn_arm=no_turn_arm,
            respect_arm_turn=respect_arm_turn,
            blocked_wps=other_boxes,
        )
        plan.extend(d_acts)
        chosen = _choose_box_mode(
            layout,
            box,
            mode,
            src=state.obj_at[box.name],
            dst=atom.waypoint,
            respect_fragile=respect_fragile,
            respect_surfaces=respect_surfaces,
        )
        if mode == "auto":
            alt = "push-gentle" if ("ice" in _surface_between(layout, state.obj_at[box.name], atom.waypoint) and "grasp" in chosen) else (
                "push" if "grasp" in chosen else ("grasp-gentle" if (respect_fragile and box.fragile) else "grasp")
            )
            modes_to_try = [chosen, alt] if alt != chosen else [chosen]
        else:
            modes_to_try = [chosen]
        moved = None
        for m in modes_to_try:
            fn, gentle = _transport_mode_fn(m)
            moved = fn(
                adj,
                state,
                box,
                atom.waypoint,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=other_boxes,
                blocked_edges=state.edge_closed,
                respect_arm_turn=respect_arm_turn,
                respect_door_width=respect_door_width,
                margin=layout.robot.margin,
                gentle=gentle,
            )
            if moved is not None:
                break
        if moved is None:
            return None
        acts, state = moved
        has_more = (g_idx + 1 < len(box_goals)) or bool(robot_goals)
        if has_more and respect_blockers:
            acts, state = _retreat_after_drop(acts, state, other_boxes)
        plan.extend(acts)

    for atom in robot_goals:
        occupied = {state.obj_at[b.name] for b in layout.state.boxes} if respect_blockers else set()
        d_acts, state = _open_needed_doors(
            layout,
            adj,
            state,
            [atom.waypoint],
            no_turn=no_turn,
            no_turn_arm=no_turn_arm,
            respect_arm_turn=respect_arm_turn,
            blocked_wps=occupied,
        )
        plan.extend(d_acts)
        moved = _move_robot_only(
            adj,
            state,
            atom.waypoint,
            no_turn=no_turn,
            no_turn_arm=no_turn_arm,
            blocked_wps=occupied,
            blocked_edges=state.edge_closed,
            respect_arm_turn=respect_arm_turn,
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
    respect_fragile: bool = True,
    respect_surfaces: bool = True,
) -> list[list[str]] | None:
    """Generate a PDDL plan under the chosen physical awareness knobs."""
    problem = layout_to_symbolic(layout)
    adj = _build_adj(layout)
    state = initial_state(problem)
    no_turn = set(layout.no_turn)
    no_turn_arm = set(layout.no_turn_arm)
    prefix: list[list[str]] = []

    box_goals = [a for a in layout.goal.atoms if a.kind == "box_at"]
    robot_goals = [a for a in layout.goal.atoms if a.kind == "robot_at"]
    goal_wps = {a.waypoint for a in layout.goal.atoms}

    # 1. Clear any doorway blocker if respect_blockers is on and it isn't itself a box_goal
    goal_box_names = {a.object for a in box_goals}
    if respect_blockers:
        for b in layout.state.boxes:
            if b.blocking and b.name not in goal_box_names:
                b_wp = state.obj_at[b.name]
                d_acts, state = _open_needed_doors(
                    layout, adj, state, [b_wp],
                    no_turn=no_turn, no_turn_arm=no_turn_arm,
                    respect_arm_turn=respect_arm_turn, blocked_wps=set(),
                )
                prefix.extend(d_acts)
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
                    respect_fragile=respect_fragile,
                    mode=mode,
                )
                if cleared is not None:
                    acts, state = cleared
                    prefix.extend(acts)

    # 2. Relocate each goal box (trying box-goal permutations when multiple boxes exist) + robot goals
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
            respect_fragile=respect_fragile,
            respect_surfaces=respect_surfaces,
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
    """Purely symbolic baseline: ignores blockers, no_turn_arm, narrow doors, fragility, and floor friction."""
    plan = solve_symbolic(
        layout,
        mode="grasp",
        respect_arm_turn=False,
        respect_blockers=False,
        respect_door_width=False,
        respect_fragile=False,
        respect_surfaces=False,
    )
    if plan is None:
        plan = solve_symbolic(
            layout,
            mode="push",
            respect_arm_turn=False,
            respect_blockers=False,
            respect_door_width=False,
            respect_fragile=False,
            respect_surfaces=False,
        )
    return plan or []


def candidate_plans(layout: Layout) -> list[tuple[str, list[list[str]]]]:
    """Generate deduplicated candidate PDDL plans covering both physics-aware and naive strategies."""
    specs = [
        ("auto_full", dict(mode="auto", respect_arm_turn=True, respect_blockers=True, respect_door_width=True, respect_fragile=True, respect_surfaces=True)),
        ("grasp_safe", dict(mode="grasp", respect_arm_turn=True, respect_blockers=True, respect_door_width=True)),
        ("grasp_gentle_safe", dict(mode="grasp-gentle", respect_arm_turn=True, respect_blockers=True, respect_door_width=True)),
        ("push_safe", dict(mode="push", respect_arm_turn=True, respect_blockers=True, respect_door_width=True)),
        ("push_gentle_safe", dict(mode="push-gentle", respect_arm_turn=True, respect_blockers=True, respect_door_width=True)),
        ("grasp_naive", dict(mode="grasp", respect_arm_turn=False, respect_blockers=False, respect_door_width=False, respect_fragile=False, respect_surfaces=False)),
        ("push_naive", dict(mode="push", respect_arm_turn=False, respect_blockers=False, respect_door_width=False, respect_fragile=False, respect_surfaces=False)),
        ("grasp_no_arm_check", dict(mode="grasp", respect_arm_turn=False, respect_blockers=True, respect_door_width=False)),
        ("push_no_arm_check", dict(mode="push", respect_arm_turn=False, respect_blockers=True, respect_door_width=False)),
    ]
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
        elif op in ("push", "push-gentle") and len(act) == 5:
            obj, start, end, h = act[1], act[2], act[3], act[4]
            j = i + 1
            while (
                j < len(plan)
                and plan[j][0] == op
                and len(plan[j]) == 5
                and plan[j][1] == obj
                and plan[j][4] == h
                and plan[j][2] == end
            ):
                end = plan[j][3]
                j += 1
            cnt = j - i
            phases.append(f"{op} {obj} {start}->{end} ({h}" + (f" x{cnt})" if cnt > 1 else ")"))
            i = j
        elif op == "turn" and len(act) == 4:
            phases.append(f"turn {act[1]} ({act[2]}->{act[3]})")
            i += 1
        elif op == "move-arm" and len(act) == 3:
            phases.append(f"arm {act[1]}->{act[2]}")
            i += 1
        elif op in ("grasp", "grasp-gentle") and len(act) == 3:
            phases.append(f"{op} {act[1]}@{act[2]}")
            i += 1
        elif op in ("press-button", "open-door") and len(act) == 4:
            phases.append(f"{op} {act[1]}@{act[2]}")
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
