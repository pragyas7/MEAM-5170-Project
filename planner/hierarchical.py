"""Hierarchical CoT TAMP planner that compiles macro-skills into `domain.pddl` and verifies in MuJoCo.

Why hierarchical?
- Flat 15-step waypoint PDDL exceeds a 3B LLM's multi-hop graph-tracking capacity (0% zero-shot / 7.5% SFT PDDL valid).
- Here the LLM performs the core TAMP reasoning in ~350 tokens:
    1. Blocker detection & off-path parking (`clear-blocker`)
    2. Physics-aware manipulation mode selection (`grasp-move` vs. `push-move`) under hidden mass/friction/fragility/alcove physics
    3. Multi-object sequencing (`multi_relocate`) and return goals (`relocate_return`)
- Each macro-skill compiles deterministically into low-level `domain.pddl` actions
  (`turn`, `drive-forward`, `drive-backward`, `move-arm`, `grasp`, `push`, `open-hand`, `close-hand`),
  which are validated by `planner/validator.py` and executed in 3D MuJoCo (`sim/verifier.py`).
"""
from __future__ import annotations

import copy
import itertools
import math
import re
import time

from env.models import BoxState, Layout
from env.pddl import layout_to_symbolic
from planner.symbolic import (
    _build_adj,
    _move_robot_only,
    _retreat_after_drop,
    _surface_between,
    _transport_box_grasp,
    _transport_box_push,
)
from planner.validator import initial_state, validate_plan
from sim.config import SimConfig
from sim.verifier import RolloutResult, verify_plan_mujoco

MACRO_SIGNATURES: dict[str, int] = {
    "clear-blocker": 3,        # (clear-blocker <box> <target_wp> <grasp|push|gentle-grasp|gentle-push>)
    "grasp-move": 2,           # (grasp-move <box> <target_wp>)
    "gentle-grasp-move": 2,    # (gentle-grasp-move <box> <target_wp>)
    "push-move": 2,            # (push-move <box> <target_wp>)
    "gentle-push-move": 2,     # (gentle-push-move <box> <target_wp>)
    "unlock-door": 1,          # (unlock-door <door>)
    "open-door": 1,            # (open-door <door>)
    "go-to": 1,                # (go-to <target_wp>)
}

SYSTEM_PROMPT_HIER = """You are a hierarchical TAMP task planner for a 3D wheeled mobile manipulator with an extendable gripper arm.
Think concisely in <reasoning>...</reasoning>, then output a high-level skill plan in <plan>...</plan>.
Each skill compiles into low-level PDDL motion primitives and is executed in MuJoCo physics.

Allowed skills (one per line inside <plan>...</plan>, lowercase):
- (unlock-door <door>)                             drive to <door>'s button and press it to unlock the door
- (open-door <door>)                               push an unlocked closed <door> open before driving/carrying through it
- (clear-blocker <box> <target_wp> <grasp|push|gentle-grasp|gentle-push>)  move a doorway-blocking box to an off-path parking waypoint
- (grasp-move <box> <target_wp>)                   grasp and carry/pull <box> to <target_wp> (required for alcoves, slippery boxes, or carpet zones)
- (gentle-grasp-move <box> <target_wp>)            low-force, slower grasp and carry (required for fragile boxes)
- (push-move <box> <target_wp>)                    push <box> along the floor to <target_wp> (useful when box is too heavy to lift)
- (gentle-push-move <box> <target_wp>)             low-force, slower push (prevents overshoot on low-friction ice patches)
- (go-to <target_wp>)                              drive robot (arm stowed) to <target_wp>

Important:
- Doors marked LOCKED & CLOSED cannot be crossed until you first (unlock-door <door>) and then (open-door <door>).
- Pass the DOOR name (e.g., d0, d1) to (unlock-door <door>) and (open-door <door>), never the button waypoint (d0_btn) and never an already open door.
- Blocked doorways cannot be crossed until the blocking box is moved to a clear off-path leaf parking spot (not the goal waypoint).
- Fragile boxes break under normal fast forces; use (gentle-grasp-move ...) or gentle mode.
- High-friction carpet patches stall pushing (grasping is mandatory); low-friction ice patches cause fast pushes to slide past targets.
- If Goal has multiple parts joined by AND (e.g., two boxes, or a box AND robot return), you MUST include a skill for EVERY goal atom in sequence.
- Use ONLY exact box names from Boxes: (never surface zones like fr0 or waypoint names) and exact target waypoints from Goal:.
- Exact robot push force, gripper payload mass, floor friction mu_floor, and doorway widths are hidden physical limits enforced by MuJoCo.
- Output ONLY <reasoning>...</reasoning> followed by <plan>...</plan>."""

FEWSHOT_HIER = [
    (
        """Scene:
Rooms: r0, r1, r2. Doorways: d0 (r0--r1, BLOCKED by box0 at d0_m); d1 (r1--r2, open).
Surface zones: none.
No-turn waypoints: none.
Off-path parking spots (leaf): s0 (spot, in r0), s1 (spot, in r1).
Other waypoints: r0_c (room-center, in r0), r1_c (room-center, in r1), r2_c (room-center, in r2).
Boxes:
- box0: at d0_m (door-mid) [labels: fragile] (blocking d0)
Robot: at r0_c
Goal: robot at r2_c""",
        """<reasoning>
1. Goal is robot at r2_c, but d0 is blocked by box0 at d0_m.
2. box0 is fragile, so fast grasp or push would damage it; clear box0 using gentle-grasp to off-path leaf spot s0.
3. Once d0 is open, drive robot to r2_c.
</reasoning>
<plan>
(clear-blocker box0 s0 gentle-grasp)
(go-to r2_c)
</plan>""",
    ),
    (
        """Scene:
Rooms: r0, r1. Doorways: d0 (r0--r1, LOCKED & CLOSED, button at d0_btn).
Surface zones: fr0 (carpet in r1, covers: s1).
No-turn waypoints: a0 (in r0).
Off-path parking spots (leaf): s0 (spot, in r0), s1 (spot, in r1), z1 (zone, in r1).
Other waypoints: r0_c (room-center, in r0), r1_c (room-center, in r1).
Boxes:
- box0: at s1 (spot) [labels: standard]
Robot: at r0_c
Goal: box0 at z1""",
        """<reasoning>
1. d0 is LOCKED & CLOSED, so unlock d0 (at button d0_btn) and push d0 open before crossing into r1.
2. box0 sits on high-friction carpet (fr0), where pushing stalls; use grasp-move to carry box0 to goal z1.
</reasoning>
<plan>
(unlock-door d0)
(open-door d0)
(grasp-move box0 z1)
</plan>""",
    ),
    (
        """Scene:
Rooms: r0, r1. Doorways: d0 (r0--r1, open).
Surface zones: none.
No-turn waypoints: a0 (in r0).
Off-path parking spots (leaf): s0 (spot, in r0), s2 (spot, in r1).
Other waypoints: r0_c (room-center, in r0), r1_c (room-center, in r1).
Boxes:
- box0: at a0 (alcove) [labels: light]
Robot: at r1_c
Goal: box0 at s2 AND robot at r1_c""",
        """<reasoning>
1. box0 is inside tight no-turn alcove a0, so use grasp-move to pull it out and carry it to goal s2.
2. Goal also requires robot at r1_c, so drive back to r1_c.
</reasoning>
<plan>
(grasp-move box0 s2)
(go-to r1_c)
</plan>""",
    ),
]

_MACRO_RE = re.compile(r"^\(\s*([a-z0-9_-]+)((?:\s+[a-z0-9_-]+)*)\s*\)$")


def render_compact_scene(layout: Layout) -> str:
    """Compact (~160-token) hidden-physics scene description for hierarchical CoT planning."""
    sym = layout_to_symbolic(layout)
    box_at = {o.name: o.loc for o in sym.objects}
    blocking_by_door = {b.blocking: b.name for b in layout.state.boxes if b.blocking}

    door_parts = []
    for d in layout.doorways:
        if d.name in blocking_by_door:
            bn = blocking_by_door[d.name]
            door_parts.append(f"{d.name} ({d.room_a}--{d.room_b}, BLOCKED by {bn} at {box_at[bn]})")
        elif d.has_door:
            door_parts.append(f"{d.name} ({d.room_a}--{d.room_b}, LOCKED & CLOSED, button at {d.button_wp})")
        else:
            door_parts.append(f"{d.name} ({d.room_a}--{d.room_b}, open)")

    wp_map = {w.name: w for w in layout.waypoints}
    nt_str = ", ".join(f"{n} (in {wp_map[n].room})" if wp_map[n].room else n for n in sorted(set(layout.no_turn)))
    if not nt_str:
        nt_str = "none"

    surf_parts = []
    for fr in sym.floor_regions:
        wps_txt = ", ".join(fr.waypoints) if fr.waypoints else "none"
        surf_parts.append(f"{fr.name} ({fr.surface} in {fr.room}, covers: {wps_txt})")
    surf_str = "; ".join(surf_parts) if surf_parts else "none"

    goal_wps = {a.waypoint for a in layout.goal.atoms}
    adj = _build_adj(layout)
    leaf_spots = [
        f"{w.name} ({w.kind}, in {w.room})"
        for w in layout.waypoints
        if w.kind in ("spot", "zone") and w.name not in goal_wps and len(adj[w.name]) <= 1
    ]
    other_spots = [
        f"{w.name} ({w.kind}, in {w.room})"
        for w in layout.waypoints
        if w.kind in ("spot", "zone", "room-center")
        and w.name not in goal_wps
        and not (w.kind in ("spot", "zone") and len(adj[w.name]) <= 1)
    ]
    all_spots = (leaf_spots + other_spots)[:10]
    lines = [
        "Scene:",
        f"Rooms: {', '.join(layout.room_names())}. Doorways: {'; '.join(door_parts)}.",
        f"Surface zones: {surf_str}.",
        f"No-turn waypoints: {nt_str}.",
        f"Off-path parking spots (leaf): {', '.join(leaf_spots) if leaf_spots else 'none'}.",
        f"Other waypoints: {', '.join(other_spots[:8]) if other_spots else ', '.join(all_spots)}.",
        "Boxes:",
    ]
    for b, o in zip(layout.state.boxes, sym.objects):
        lbl = ", ".join(o.labels) if o.labels else "standard"
        blk = f" (blocking {b.blocking})" if b.blocking else ""
        loc_kind = wp_map[o.loc].kind
        lines.append(f"- {b.name}: at {o.loc} ({loc_kind}) [labels: {lbl}]{blk}")
    lines.append(f"Robot: at {sym.robot_loc}")
    lines.append(f"Goal: {layout.goal.text()}")
    return "\n".join(lines)


def build_hier_messages(
    layout: Layout,
    *,
    history: list[dict] | None = None,
    fewshot: bool = True,
) -> tuple[str, list[dict]]:
    parts: list[str] = []
    if fewshot:
        for ex_in, ex_out in FEWSHOT_HIER:
            parts.append(f"## Example\n{ex_in}\n\n{ex_out}")
    parts.append(f"## Task\n{render_compact_scene(layout)}\n\nWrite <reasoning> and <plan> now.")
    msgs = [{"role": "user", "content": "\n\n".join(parts)}]
    for h in history or []:
        msgs.append({"role": "assistant", "content": h["response"]})
        msgs.append(
            {
                "role": "user",
                "content": (
                    f"Executing that plan in MuJoCo failed:\n{h['feedback']}\n\n"
                    "Adapt your plan using the MuJoCo feedback (e.g., gentle-grasp-move/gentle-push-move for fragile boxes or ice, "
                    "grasp-move on carpet, push-move when too heavy to lift, unlock-door then open-door for locked doors, or clear blockers first). "
                    "Revise <reasoning> and output a corrected <plan>."
                ),
            }
        )
    return SYSTEM_PROMPT_HIER, msgs


def _clean_macro_line(raw: str) -> str:
    cleaned = re.sub(r"<!--.*?-->", "", raw)
    cleaned = re.sub(r"(?:<!--|//).*$", "", cleaned)
    cleaned = re.split(r"[;#%]", cleaned, maxsplit=1)[0]
    line = re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", cleaned).strip().strip("`").lower()
    if line.startswith("(") and ")" in line:
        close_idx = line.index(")")
        tail = line[close_idx + 1 :].strip()
        if tail and "(" not in tail and ")" not in tail:
            line = line[: close_idx + 1]
    return line


def parse_macro_response(text: str) -> dict:
    reasoning = re.findall(r"<reasoning>(.*?)</reasoning>", text, re.S | re.I)
    # Match innermost <plan>...</plan> blocks so stray <plan> mentions in reasoning never poison parsing
    blocks = re.findall(r"<plan>((?:(?!</?plan>).)*)</plan>", text, re.S | re.I)
    if not blocks:
        # Fallback 1: take content after the LAST <plan> tag up to end of string (or </plan>)
        low = text.lower()
        idx = low.rfind("<plan>")
        if idx != -1:
            tail = text[idx + len("<plan>") :]
            end_idx = tail.lower().find("</plan>")
            blocks = [tail[:end_idx] if end_idx != -1 else tail]
        else:
            # Fallback 2: recover bare valid skill lines after </reasoning> when <plan> tags are omitted
            r_end = low.rfind("</reasoning>")
            search_txt = text[r_end + len("</reasoning>") :] if r_end != -1 else text
            recovered = []
            for raw in search_txt.splitlines():
                line = _clean_macro_line(raw)
                m = _MACRO_RE.match(line)
                if m and m.group(1).replace("_", "-") in MACRO_SIGNATURES:
                    recovered.append(line)
            if recovered:
                blocks = ["\n".join(recovered)]
    plan: list[list[str]] = []
    errors: list[str] = []
    if not blocks:
        return {"reasoning": reasoning[-1].strip() if reasoning else "", "plan": [], "parse_errors": ["no <plan> block"]}
    for raw in blocks[-1].splitlines():
        if raw.strip().startswith("```"):
            continue
        line = _clean_macro_line(raw)
        if not line or line in ("<plan>", "</plan>", "<reasoning>", "</reasoning>"):
            continue
        m = _MACRO_RE.match(line)
        if not m:
            errors.append(f"unparseable line: {raw.strip()!r}")
            continue
        name = m.group(1).replace("_", "-")
        args = m.group(2).split()
        if name not in MACRO_SIGNATURES:
            errors.append(f"unknown skill: {name}")
            continue
        if name in ("grasp-move", "gentle-grasp-move", "push-move", "gentle-push-move") and len(args) == 3:
            mode_tok = args[2].replace("_", "-")
            if mode_tok in ("grasp", "push", "gentle-grasp", "gentle-push", "gentle"):
                if mode_tok.startswith("gentle") and not name.startswith("gentle-"):
                    name = f"gentle-{name}"
                args = args[:2]
        if len(args) != MACRO_SIGNATURES[name]:
            errors.append(f"{name} takes {MACRO_SIGNATURES[name]} args, got {len(args)}")
            continue
        if name == "clear-blocker":
            mode = args[2].replace("_", "-")
            if mode.endswith("-move"):
                mode = mode[: -len("-move")]
            if mode not in ("grasp", "push", "gentle-grasp", "gentle-push"):
                errors.append(f"clear-blocker mode must be grasp, push, gentle-grasp, or gentle-push, got {args[2]!r}")
                continue
            args[2] = mode
        plan.append([name, *args])
    return {
        "reasoning": reasoning[-1].strip() if reasoning else "",
        "plan": plan,
        "parse_errors": errors,
    }


def compile_macro_plan(layout: Layout, macro_plan: list[list[str]]) -> tuple[list[list[str]] | None, str | None]:
    """Compile a high-level macro-skill plan into exact low-level `domain.pddl` actions."""
    sym = layout_to_symbolic(layout)
    adj = _build_adj(layout)
    state = initial_state(sym)
    no_turn = set(layout.no_turn)
    no_turn_arm = set(layout.no_turn_arm)
    wp_names = {w.name for w in layout.waypoints}
    box_map: dict[str, BoxState] = {b.name: b for b in layout.state.boxes}
    door_map = {d.name: d for d in layout.doorways}
    pddl_plan: list[list[str]] = []

    def _door_block_err(step_idx: int) -> str | None:
        if state.locked_doors:
            return f"door_locked: Step {step_idx} blocked by locked door(s) {sorted(state.locked_doors)}; call (unlock-door <door>) then (open-door <door>)."
        if state.closed_doors:
            return f"door_closed: Step {step_idx} blocked by closed door(s) {sorted(state.closed_doors)}; call (open-door <door>)."
        return None

    for idx, skill in enumerate(macro_plan):
        name, args = skill[0], skill[1:]
        if name == "unlock-door":
            dname = args[0]
            if dname.endswith("_btn") and dname[:-4] in door_map:
                dname = dname[:-4]
            if dname not in door_map:
                return None, f"Step {idx}: unknown door {dname}"
            d = door_map[dname]
            if not d.has_door or dname not in state.locked_doors:
                continue
            assert d.button_wp and d.button_heading
            occupied = {state.obj_at[k] for k in box_map if state.obj_at[k] != d.button_wp}
            res = _move_robot_only(
                adj, state, d.button_wp,
                no_turn=no_turn, no_turn_arm=no_turn_arm,
                blocked_wps=occupied, blocked_edges=state.edge_closed,
                respect_arm_turn=True, target_heading=d.button_heading, end_arm="stowed",
            )
            if res is None:
                res = _move_robot_only(
                    adj, state, d.button_wp,
                    no_turn=no_turn, no_turn_arm=no_turn_arm,
                    blocked_wps=set(), blocked_edges=state.edge_closed,
                    respect_arm_turn=True, target_heading=d.button_heading, end_arm="stowed",
                )
            if res is None:
                return None, _door_block_err(idx) or f"Step {idx}: cannot reach button for {dname}"
            acts, state = res
            if not state.hand_open:
                acts.append(["open-hand"])
                state.hand_open = True
                state.gentle_carry = False
                state.holding.clear()
            acts.append(["press-button", dname, d.button_wp, d.button_heading])
            state.locked_doors.discard(dname)
            pddl_plan.extend(acts)

        elif name == "open-door":
            dname = args[0]
            if dname.endswith("_btn") and dname[:-4] in door_map:
                dname = dname[:-4]
            if dname not in door_map:
                return None, f"Step {idx}: unknown doorway {dname}"
            if not door_map[dname].has_door:
                continue
            if dname in state.locked_doors:
                return None, f"door_locked: Step {idx} cannot open locked door {dname}; run (unlock-door {dname}) first."
            if dname not in state.closed_doors:
                continue
            d = door_map[dname]
            ha = "east" if d.axis == "x" else "north"
            hb = "west" if ha == "east" else "south"
            best_mv = None
            for ap_wp, ap_h in ((f"{dname}_a", ha), (f"{dname}_b", hb)):
                occupied = {state.obj_at[k] for k in box_map if state.obj_at[k] != ap_wp}
                mv = _move_robot_only(
                    adj, state, ap_wp,
                    no_turn=no_turn, no_turn_arm=no_turn_arm,
                    blocked_wps=occupied, blocked_edges=state.edge_closed,
                    respect_arm_turn=True, target_heading=ap_h, end_arm="stowed",
                )
                if mv is not None and (best_mv is None or len(mv[0]) < best_mv[0]):
                    best_mv = (len(mv[0]), mv[0], mv[1], ap_wp, ap_h)
            if best_mv is None:
                return None, _door_block_err(idx) or f"Step {idx}: cannot reach approach for {dname}"
            _, acts, state, ap_wp, ap_h = best_mv
            if not state.hand_open:
                acts.append(["open-hand"])
                state.hand_open = True
                state.gentle_carry = False
                state.holding.clear()
            acts.append(["open-door", dname, ap_wp, ap_h])
            state.closed_doors.discard(dname)
            mid_wp = f"{dname}_m"
            state.edge_closed = {(u, v) for (u, v) in state.edge_closed if u != mid_wp and v != mid_wp}
            pddl_plan.extend(acts)

        elif name == "clear-blocker":
            bname, dst, mode = args
            if bname not in box_map:
                return None, f"Step {idx}: unknown box {bname}"
            if dst not in wp_names:
                return None, f"Step {idx}: unknown waypoint {dst}"
            box = box_map[bname]
            other_boxes = {state.obj_at[k] for k in box_map if k != bname}
            fn = _transport_box_push if mode in ("push", "gentle-push") else _transport_box_grasp
            gentle = mode.startswith("gentle-")
            res = fn(
                adj,
                state,
                box,
                dst,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=other_boxes,
                blocked_edges=state.edge_closed,
                respect_arm_turn=True,
                respect_door_width=False,
                margin=layout.robot.margin,
                gentle=gentle,
            )
            if res is None:
                return None, _door_block_err(idx) or f"Step {idx}: cannot compile ({name} {bname} {dst} {mode}) — unreachable or no-turn conflict"
            acts, state = res
            if idx + 1 < len(macro_plan):
                acts, state = _retreat_after_drop(acts, state, other_boxes | {dst})
            pddl_plan.extend(acts)

        elif name in ("grasp-move", "gentle-grasp-move", "push-move", "gentle-push-move"):
            bname, dst = args
            if bname not in box_map:
                return None, f"Step {idx}: unknown box {bname}"
            if dst not in wp_names:
                return None, f"Step {idx}: unknown waypoint {dst}"
            box = box_map[bname]
            other_boxes = {state.obj_at[k] for k in box_map if k != bname}
            fn = _transport_box_grasp if "grasp" in name else _transport_box_push
            gentle = name.startswith("gentle-")
            # Try physics-safe door width first, then fall back so MuJoCo catches narrow doors cleanly!
            res = fn(
                adj,
                state,
                box,
                dst,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=other_boxes,
                blocked_edges=state.edge_closed,
                respect_arm_turn=True,
                respect_door_width=True,
                margin=layout.robot.margin,
                gentle=gentle,
            )
            if res is None:
                res = fn(
                    adj,
                    state,
                    box,
                    dst,
                    no_turn=no_turn,
                    no_turn_arm=no_turn_arm,
                    blocked_wps=other_boxes,
                    blocked_edges=state.edge_closed,
                    respect_arm_turn=True,
                    respect_door_width=False,
                    margin=layout.robot.margin,
                    gentle=gentle,
                )
            if res is None:
                return None, _door_block_err(idx) or f"Step {idx}: cannot compile ({name} {bname} {dst}) — blocked or no-turn conflict"
            acts, state = res
            if idx + 1 < len(macro_plan):
                acts, state = _retreat_after_drop(acts, state, other_boxes | {dst})
            pddl_plan.extend(acts)

        elif name == "go-to":
            dst = args[0]
            if dst not in wp_names:
                return None, f"Step {idx}: unknown waypoint {dst}"
            # Avoid boxes that are already resting off-path or placed at goals; fall back to
            # ignoring boxes if a doorway blocker wasn't cleared so MuJoCo exposes `box_collision`.
            occupied = {state.obj_at[k] for k in box_map if state.obj_at[k] != dst}
            res = _move_robot_only(
                adj,
                state,
                dst,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=occupied,
                blocked_edges=state.edge_closed,
                respect_arm_turn=True,
            )
            if res is None:
                res = _move_robot_only(
                    adj,
                    state,
                    dst,
                    no_turn=no_turn,
                    no_turn_arm=no_turn_arm,
                    blocked_wps=set(),
                    blocked_edges=state.edge_closed,
                    respect_arm_turn=True,
                )
            if res is None:
                return None, _door_block_err(idx) or f"Step {idx}: cannot compile (go-to {dst})"
            acts, state = res
            pddl_plan.extend(acts)
        else:
            return None, f"Step {idx}: unknown skill {name}"

    val = validate_plan(sym, pddl_plan)
    if not val.ok:
        return pddl_plan, val.message
    return pddl_plan, None


def verify_macro_plan(
    layout: Layout,
    macro_plan: list[list[str]],
    sim_cfg: SimConfig | None = None,
) -> RolloutResult:
    t0 = time.perf_counter()
    pddl_plan, err = compile_macro_plan(layout, macro_plan)
    if pddl_plan is None or err is not None:
        reason = "pddl_invalid"
        if err and err.startswith("door_locked:"):
            reason = "door_locked"
        elif err and err.startswith("door_closed:"):
            reason = "door_closed"
        elif err and "goals not reached" in err:
            reason = "goal_not_reached"
        return RolloutResult(
            success=False,
            pddl_valid=False,
            failure_reason=reason,
            failed_step=0,
            message=err or "compile failed",
            wall_time=time.perf_counter() - t0,
            plan_length=len(macro_plan),
            plan=macro_plan,
        )
    res = verify_plan_mujoco(layout, pddl_plan, sim_cfg)
    res.wall_time = time.perf_counter() - t0
    return res


def candidate_macro_plans(layout: Layout) -> list[tuple[str, list[list[str]]]]:
    """Generate diverse candidate macro-skill plans (grasp vs push, blocker parking options)."""
    wp_map = {w.name: w for w in layout.waypoints}
    box_goals = [a for a in layout.goal.atoms if a.kind == "box_at"]
    robot_goals = [a for a in layout.goal.atoms if a.kind == "robot_at"]
    goal_wps = {a.waypoint for a in layout.goal.atoms}
    goal_box_names = {a.object for a in box_goals}

    blockers = [b for b in layout.state.boxes if b.blocking and b.name not in goal_box_names]
    out: list[tuple[str, list[list[str]]]] = []
    seen: set[str] = set()

    def _add(tag: str, mp: list[list[str]]) -> None:
        key = "\n".join(" ".join(x) for x in mp)
        if key not in seen:
            seen.add(key)
            out.append((tag, mp))

    # Candidate parking spots for any blocker (prefer leaf/degree-1 spots so blockers never sit on a bridge)
    park_choices: list[str] = []
    if blockers:
        adj_blk = _build_adj(layout)
        b0 = blockers[0]
        b_wp = min(layout.waypoints, key=lambda w: math.hypot(w.x - b0.pose.x, w.y - b0.pose.y))
        cands = [
            w.name
            for w in layout.waypoints
            if w.name != b_wp.name and w.kind in ("spot", "zone", "room-center") and w.name not in goal_wps
        ]
        kind_rank = {"spot": 0, "zone": 0, "room-center": 1}
        cands.sort(
            key=lambda n: (
                0 if len(adj_blk[n]) <= 1 else 1,
                kind_rank.get(wp_map[n].kind, 2),
                math.hypot(wp_map[n].x - b_wp.x, wp_map[n].y - b_wp.y),
            )
        )
        park_choices = cands[:4]

    # Compute minimal door unlock + open sequence needed for task reachability.
    # When a doorway blocker exists, only open doors needed to reach the blocker BEFORE clear-blocker,
    # and open any remaining doors AFTER clear-blocker so we never drive through an uncleared blocker.
    def _door_seq_for(targets: set[str], already_open: set[str], extra_banned: set[str] | None = None) -> tuple[list[list[str]], set[str]]:
        if not any(d.has_door for d in layout.doorways):
            return [], set(already_open)
        from collections import deque

        adj_all = _build_adj(layout)
        sym_init = layout_to_symbolic(layout)
        robot_start = sym_init.robot_loc
        closed_mids = {f"{d.name}_m": d for d in layout.doorways if d.has_door}
        opened = set(already_open)
        seq: list[list[str]] = []
        extra_banned = extra_banned or set()
        for _ in range(len(closed_mids) + 1):
            banned = {m for m, d in closed_mids.items() if d.name not in opened} | extra_banned
            seen_wps = {robot_start}
            q = deque([robot_start])
            while q:
                u = q.popleft()
                for nb, _, _, _ in adj_all[u]:
                    if nb not in seen_wps and nb not in banned:
                        seen_wps.add(nb)
                        q.append(nb)
            missing = [w for w in targets if w not in seen_wps]
            if not missing:
                break
            progressed = False
            cand_doors: list[str] = []
            for tgt in missing:
                prev_m: dict[str, str | None] = {robot_start: None}
                q2 = deque([robot_start])
                while q2:
                    u = q2.popleft()
                    if u == tgt:
                        break
                    for nb, _, _, _ in adj_all[u]:
                        if nb not in prev_m and nb not in extra_banned:
                            prev_m[nb] = u
                            q2.append(nb)
                cur = tgt
                while cur is not None:
                    if cur in closed_mids and closed_mids[cur].name not in opened:
                        dn = closed_mids[cur].name
                        if dn not in cand_doors:
                            cand_doors.append(dn)
                    cur = prev_m.get(cur)
            for d in layout.doorways:
                if d.has_door and d.name not in opened and d.name not in cand_doors:
                    cand_doors.append(d.name)
            for dn in cand_doors:
                d_obj = layout.doorway(dn)
                if d_obj.button_wp in seen_wps:
                    seq.append(["unlock-door", dn])
                    seq.append(["open-door", dn])
                    opened.add(dn)
                    progressed = True
                    break
            if not progressed:
                break
        return seq, opened

    sym_init = layout_to_symbolic(layout)
    needed_wps = {o.loc for o in sym_init.objects} | goal_wps
    # Build prefix choices (including a naive no-clear prefix for DPO/repair negatives!)
    prefixes: list[tuple[str, list[list[str]]]] = []
    if blockers:
        b0 = blockers[0]
        b0_wp = min(layout.waypoints, key=lambda w: math.hypot(w.x - b0.pose.x, w.y - b0.pose.y)).name
        pre_doors, opened_pre = _door_seq_for({b0_wp}, set(), extra_banned=set())
        post_doors, _ = _door_seq_for(needed_wps, opened_pre, extra_banned=set())
        b0_modes = ["gentle-grasp", "grasp", "gentle-push", "push"] if b0.fragile else ["grasp", "gentle-push", "push"]
        for dst in park_choices[:4]:
            for bm in b0_modes:
                prefixes.append((f"clear_{bm}_{dst}", [*pre_doors, ["clear-blocker", b0.name, dst, bm], *post_doors]))
        all_doors, _ = _door_seq_for(needed_wps, set())
        prefixes.append(("naive_noclear", all_doors))
    else:
        all_doors, _ = _door_seq_for(needed_wps, set())
        prefixes.append(("", all_doors))

    # Build transport orderings & targeted mode combinations for goal boxes (up to 2 boxes)
    goal_orders = list(itertools.permutations(box_goals)) if len(box_goals) == 2 else [tuple(box_goals)]
    box_map = {b.name: b for b in layout.state.boxes}
    box_loc = {b.name: min(layout.waypoints, key=lambda w: math.hypot(w.x - b.pose.x, w.y - b.pose.y)).name for b in layout.state.boxes}

    def _box_skills(atom) -> list[str]:
        b = box_map[atom.object]
        surfs = _surface_between(layout, box_loc[b.name], atom.waypoint)
        if b.fragile:
            opts = ["gentle-grasp-move", "grasp-move"]
            req_f = b.mu * b.mass * 9.81
            f_lim = b.fragile_max_force if b.fragile_max_force is not None else 4.0
            if b.mu < 0.25 or "ice" in surfs or req_f <= f_lim:
                opts.append("gentle-push-move")
            return opts
        if "ice" in surfs:
            return ["grasp-move", "gentle-push-move", "push-move"]
        return ["grasp-move", "push-move"]

    for ptag, pref in prefixes:
        for oidx, ordered_goals in enumerate(goal_orders):
            per_box_opts = [_box_skills(a) for a in ordered_goals]
            for modes in itertools.product(*per_box_opts):
                mp = list(pref)
                for atom, m in zip(ordered_goals, modes):
                    assert atom.object is not None
                    mp.append([m, atom.object, atom.waypoint])
                for atom in robot_goals:
                    mp.append(["go-to", atom.waypoint])
                mtag = "_".join(m.replace("-move", "") for m in modes) if modes else "nav"
                otag = f"ord{oidx}_" if len(goal_orders) > 1 else ""
                tag = f"{ptag}_{otag}{mtag}".strip("_")
                _add(tag, mp)

    # Also emit negative door-omission candidates (for Turn-2 MuJoCo-feedback repair & DPO training; skipped by oracle)
    if all_doors:
        first_tail: list[list[str]] = []
        if blockers:
            b0 = blockers[0]
            dst0 = park_choices[0] if park_choices else f"{b0.blocking}_a"
            bm0 = "gentle-grasp" if b0.fragile else "grasp"
            first_tail.append(["clear-blocker", b0.name, dst0, bm0])
        for atom in box_goals:
            assert atom.object is not None
            first_tail.append([_box_skills(atom)[0], atom.object, atom.waypoint])
        for atom in robot_goals:
            first_tail.append(["go-to", atom.waypoint])
        _add("naive_nodoor", list(first_tail))
        only_unlock = [s for s in all_doors if s[0] != "open-door"]
        if only_unlock:
            _add("naive_closed", [*only_unlock, *first_tail])

    return out


def repair_plan_to_cot(
    layout: Layout,
    failure_reason: str,
    macro_plan: list[list[str]],
    *,
    cost: float | None = None,
    feedback_msg: str | None = None,
) -> str:
    """Render a Turn-2 repair `<reasoning>...</reasoning>\\n<plan>...</plan>` trace conditioned on MuJoCo feedback."""
    fb_detail = f" ({feedback_msg.strip()})" if feedback_msg else ""
    lines = ["<reasoning>", f"1. MuJoCo feedback reported `{failure_reason}`{fb_detail}."]
    if failure_reason == "grasp_too_heavy":
        lines.append("2. Adaptation: the box exceeds gripper payload capacity; switch from grasp to push (or gentle-push-move on ice).")
    elif failure_reason == "fragile_damage":
        lines.append("2. Adaptation: normal fast force exceeded the fragile box limit; switch to gentle-grasp-move / gentle-grasp (or gentle-push-move).")
    elif failure_reason == "slip_drift":
        lines.append("2. Adaptation: fast pushing slid past the target on low-friction ice/slippery floor; switch to gentle-push-move or grasp-move.")
    elif failure_reason == "push_force_exceeded":
        lines.append("2. Adaptation: pushing stalled on high-friction carpet or heavy load; switch to grasp-move (or gentle-grasp-move if fragile).")
    elif failure_reason == "door_locked":
        lines.append("2. Adaptation: the doorway is locked; insert (unlock-door <door>) at its button then (open-door <door>) before crossing.")
    elif failure_reason == "door_closed":
        lines.append("2. Adaptation: the unlocked doorway is still closed; insert (open-door <door>) to push it open before crossing.")
    elif failure_reason == "box_collision":
        lines.append("2. Adaptation: a blocking box obstructed the path; clear the blocker to an off-path leaf parking spot first.")
    elif failure_reason in ("wall_collision", "doorway_collision", "infeasible_dynamics", "arm_collision"):
        lines.append("2. Adaptation: trajectory collided with geometry; switch manipulation mode, use gentle mode, or choose a safer off-path parking spot.")
    elif failure_reason == "goal_not_reached":
        lines.append("2. Adaptation: previous plan left a goal atom unsatisfied; output skills covering EVERY goal atom in Goal.")
    else:
        lines.append("2. Adaptation: revise the skill sequence to satisfy all geometric and physical constraints.")
    step = 3
    for skill in macro_plan:
        name, args = skill[0], skill[1:]
        if name == "unlock-door":
            lines.append(f"{step}. Press unlock button for door {args[0]}.")
        elif name == "open-door":
            lines.append(f"{step}. Push unlocked door {args[0]} open.")
        elif name == "clear-blocker":
            lines.append(f"{step}. Clear {args[0]} to {args[1]} via {args[2]}.")
        elif name in ("grasp-move", "gentle-grasp-move"):
            lines.append(f"{step}. Transport {args[0]} to {args[1]} via {name}.")
        elif name in ("push-move", "gentle-push-move"):
            lines.append(f"{step}. Transport {args[0]} to {args[1]} via {name}.")
        elif name == "go-to":
            lines.append(f"{step}. Drive robot to {args[0]}.")
        step += 1
    lines.append(f"{step}. Revised plan satisfies all goals.")
    lines.append("</reasoning>")
    lines.append("<plan>")
    for skill in macro_plan:
        lines.append("(" + " ".join(skill) + ")")
    lines.append("</plan>")
    return "\n".join(lines)


def macro_plan_to_cot(layout: Layout, macro_plan: list[list[str]], *, cost: float | None = None) -> str:
    """Render a compact, faithful `<reasoning>...</reasoning>\\n<plan>...</plan>` trace for SFT/DPO."""
    lines = ["<reasoning>", f"1. Goal: {layout.goal.text()}."]
    step = 2
    box_map = {b.name: b for b in layout.state.boxes}
    for skill in macro_plan:
        name, args = skill[0], skill[1:]
        if name == "unlock-door":
            lines.append(f"{step}. Unlock door {args[0]} by pressing its button.")
        elif name == "open-door":
            lines.append(f"{step}. Push unlocked door {args[0]} open.")
        elif name == "clear-blocker":
            bname, dst, mode = args
            lbls = "/".join(box_map[bname].labels) or "standard"
            lines.append(f"{step}. Doorway is blocked by {bname} ({lbls}); clear it to {dst} using {mode}.")
        elif name in ("grasp-move", "gentle-grasp-move"):
            bname, dst = args
            lbls = "/".join(box_map[bname].labels) or "standard"
            lines.append(f"{step}. Transport {bname} ({lbls}) to {dst} via {name} (safe for alcoves/fragile/slippery/carpet).")
        elif name in ("push-move", "gentle-push-move"):
            bname, dst = args
            lbls = "/".join(box_map[bname].labels) or "standard"
            lines.append(f"{step}. Transport {bname} ({lbls}) to {dst} via {name} (avoids payload limit; gentle prevents ice overshoot).")
        elif name == "go-to":
            lines.append(f"{step}. Navigate robot (arm stowed) to {args[0]}.")
        step += 1
    lines.append(f"{step}. Check: all goals satisfied.")
    lines.append("</reasoning>")
    lines.append("<plan>")
    for skill in macro_plan:
        lines.append("(" + " ".join(skill) + ")")
    lines.append("</plan>")
    return "\n".join(lines)


def _grounding_hint(layout: Layout, failure_reason: str | None) -> str:
    """Short non-leaky reminder of public scene symbols when a plan misnames entities or misses goals."""
    parts: list[str] = []
    if failure_reason in ("pddl_invalid", "malformed_plan"):
        parts.append("Boxes: " + ", ".join(b.name for b in layout.state.boxes))
        locked = [f"{d.name} (button {d.button_wp})" for d in layout.doorways if d.has_door]
        parts.append("Locked doors: " + (", ".join(locked) if locked else "none"))
        adj = _build_adj(layout)
        goal_wps = {a.waypoint for a in layout.goal.atoms}
        leaves = [w.name for w in layout.waypoints if w.kind in ("spot", "zone") and w.name not in goal_wps and len(adj[w.name]) <= 1]
        if leaves:
            parts.append("Off-path leaf spots: " + ", ".join(leaves[:6]))
        parts.append("Goal: " + layout.goal.text())
    elif failure_reason in ("door_locked", "door_closed"):
        locked = [f"{d.name} (button {d.button_wp})" for d in layout.doorways if d.has_door]
        if locked:
            parts.append("Locked/closed doors: " + ", ".join(locked))
    elif failure_reason == "goal_not_reached":
        parts.append("Required Goal: " + layout.goal.text())
    return ("\nScene check: " + " | ".join(parts)) if parts else ""


def _attempt_feedback(layout: Layout, res: RolloutResult, *, repeated: bool = False) -> str:
    if res.failure_reason == "malformed_plan":
        return f"{res.message}{_grounding_hint(layout, 'malformed_plan')}"
    macro_txt = "\n".join("(" + " ".join(s) + ")" for s in res.plan)
    fb = f"Failed macro plan:\n{macro_txt}\n{res.feedback_text()}{_grounding_hint(layout, res.failure_reason)}"
    if repeated:
        fb += (
            f"\nWARNING: You repeated the exact same plan that failed with `{res.failure_reason}`. "
            "You MUST adapt your plan according to the Hint above (e.g., gentle-grasp-move / gentle-push-move, unlock-door + open-door, grasp-move <-> push-move, or a different parking spot)."
        )
    return fb


def run_hier_llm(
    client,
    layout: Layout,
    *,
    K: int = 1,
    fewshot: bool = True,
    sim_cfg: SimConfig | None = None,
    seed_attempt: RolloutResult | None = None,
) -> RolloutResult:
    """Run 1-shot or K-round MuJoCo-feedback hierarchical CoT LLM planning."""
    history: list[dict] = []
    seen_plans: set[str] = set()
    t0 = time.perf_counter()
    total_sim_calls = 0
    last_res: RolloutResult | None = None
    best_valid: RolloutResult | None = None
    repeat_count = 0
    start_attempt = 1

    if seed_attempt is not None:
        seeded = copy.deepcopy(seed_attempt)
        if seeded.success or max(1, K) <= 1:
            return seeded
        total_sim_calls = seeded.sim_calls
        last_res = seeded
        if seeded.pddl_valid:
            best_valid = seeded
        if seeded.failure_reason != "malformed_plan" and seeded.plan:
            seen_plans.add("\n".join(" ".join(s) for s in seeded.plan))
        history.append({"response": seeded.raw_response, "feedback": _attempt_feedback(layout, seeded)})
        start_attempt = 2

    seed_wall = seed_attempt.wall_time if seed_attempt is not None else 0.0

    for attempt in range(start_attempt, max(1, K) + 1):
        system, msgs = build_hier_messages(layout, history=history if history else None, fewshot=fewshot)
        # If greedy decoding repeated a failed plan on the previous round, nudge temperature
        # so the model explores an alternative skill/parking spot rather than looping identically.
        if repeat_count > 0:
            try:
                raw, _ = client.complete(system, msgs, temperature=0.35)
            except TypeError:
                raw, _ = client.complete(system, msgs)
        else:
            raw, _ = client.complete(system, msgs)
        parsed = parse_macro_response(raw)
        if parsed["parse_errors"] or not parsed["plan"]:
            err_msg = "; ".join(parsed["parse_errors"]) if parsed["parse_errors"] else "empty <plan>"
            last_res = RolloutResult(
                success=False,
                pddl_valid=False,
                failure_reason="malformed_plan",
                failed_step=0,
                message=f"Parse error: {err_msg}",
                wall_time=seed_wall + (time.perf_counter() - t0),
                sim_calls=total_sim_calls,
                plan_length=len(parsed["plan"]),
                attempts=attempt,
                plan=parsed["plan"],
                raw_response=raw,
            )
            history.append(
                {
                    "response": raw,
                    "feedback": _attempt_feedback(layout, last_res),
                }
            )
            continue

        plan_key = "\n".join(" ".join(s) for s in parsed["plan"])
        repeated = plan_key in seen_plans
        seen_plans.add(plan_key)
        if repeated:
            repeat_count += 1

        res = verify_macro_plan(layout, parsed["plan"], sim_cfg)
        total_sim_calls += res.sim_calls
        res.attempts = attempt
        res.sim_calls = total_sim_calls
        res.wall_time = seed_wall + (time.perf_counter() - t0)
        res.raw_response = raw
        last_res = res
        if res.pddl_valid and best_valid is None:
            best_valid = res
        if res.success:
            return res

        history.append({"response": raw, "feedback": _attempt_feedback(layout, res, repeated=repeated)})

    out = best_valid or last_res
    assert out is not None
    out.attempts = max(1, K)
    out.sim_calls = total_sim_calls
    out.wall_time = seed_wall + (time.perf_counter() - t0)
    return out
