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
    _transport_box_grasp,
    _transport_box_push,
)
from planner.validator import initial_state, validate_plan
from sim.config import SimConfig
from sim.verifier import RolloutResult, verify_plan_mujoco

MACRO_SIGNATURES: dict[str, int] = {
    "clear-blocker": 3,   # (clear-blocker <box> <target_wp> <grasp|push>)
    "grasp-move": 2,      # (grasp-move <box> <target_wp>)
    "push-move": 2,       # (push-move <box> <target_wp>)
    "go-to": 1,           # (go-to <target_wp>)
}

SYSTEM_PROMPT_HIER = """You are a hierarchical TAMP task planner for a 3D wheeled mobile manipulator with an extendable gripper arm.
Think concisely in <reasoning>...</reasoning>, then output a high-level skill plan in <plan>...</plan>.
Each skill compiles into low-level PDDL motion primitives and is executed in MuJoCo physics.

Allowed skills (one per line inside <plan>...</plan>, lowercase):
- (clear-blocker <box> <target_wp> <grasp|push>)  move a doorway-blocking box to an off-path parking waypoint
- (grasp-move <box> <target_wp>)                  grasp and carry/pull <box> to <target_wp> (required for alcoves, fragile, or slippery boxes)
- (push-move <box> <target_wp>)                   push <box> along the floor to <target_wp> (useful when box is too heavy to lift with the gripper)
- (go-to <target_wp>)                             drive robot (arm stowed) to <target_wp>

Important:
- Blocked doorways cannot be crossed until the blocking box is moved to a clear off-path leaf parking spot (not the goal waypoint).
- If Goal has multiple parts joined by AND (e.g., two boxes, or a box AND robot return), you MUST include a skill for EVERY goal atom in sequence.
- Exact robot push force, gripper payload mass, and doorway widths are hidden physical limits enforced by MuJoCo.
- Output ONLY <reasoning>...</reasoning> followed by <plan>...</plan>."""

FEWSHOT_HIER = [
    (
        """Scene:
Rooms: r0, r1. Doorways: d0 (r0--r1, BLOCKED by box0 at d0_m).
No-turn alcoves: a0.
Parking spots: s0 (in r0), z0 (in r1).
Boxes:
- box0: at d0_m [labels: fragile] (blocking d0)
Robot: at r0_c
Goal: robot at r1_c""",
        """<reasoning>
1. Goal is robot at r1_c, but d0 is blocked by box0 at d0_m.
2. box0 is fragile, so pushing could damage it; clear box0 using grasp to off-path parking spot s0.
3. Once d0 is open, drive robot to r1_c.
</reasoning>
<plan>
(clear-blocker box0 s0 grasp)
(go-to r1_c)
</plan>""",
    ),
    (
        """Scene:
Rooms: r0, r1. Doorways: d0 (r0--r1, open).
No-turn alcoves: a0 (in r0).
Parking spots: s0 (in r0), z0 (in r1).
Boxes:
- box0: at a0 [labels: light]
Robot: at r1_c
Goal: box0 at z0 AND robot at r1_c""",
        """<reasoning>
1. box0 is inside tight no-turn alcove a0, so we must use grasp-move to pull it out and carry it to z0.
2. Then move robot back to r1_c.
</reasoning>
<plan>
(grasp-move box0 z0)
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
        else:
            door_parts.append(f"{d.name} ({d.room_a}--{d.room_b}, open)")

    wp_map = {w.name: w for w in layout.waypoints}
    nt_str = ", ".join(f"{n} (in {wp_map[n].room})" if wp_map[n].room else n for n in sorted(set(layout.no_turn)))
    if not nt_str:
        nt_str = "none"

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
                    "Revise your <reasoning> (e.g., switch push-move <-> grasp-move, clear blockers first, or pick a different parking spot) "
                    "and output a corrected <plan>."
                ),
            }
        )
    return SYSTEM_PROMPT_HIER, msgs


def parse_macro_response(text: str) -> dict:
    reasoning = re.findall(r"<reasoning>(.*?)</reasoning>", text, re.S | re.I)
    # Match innermost <plan>...</plan> blocks so stray <plan> mentions in reasoning never poison parsing
    blocks = re.findall(r"<plan>((?:(?!</?plan>).)*)</plan>", text, re.S | re.I)
    if not blocks:
        # Fallback: take content after the LAST <plan> tag up to end of string (or </plan>)
        low = text.lower()
        idx = low.rfind("<plan>")
        if idx != -1:
            tail = text[idx + len("<plan>") :]
            end_idx = tail.lower().find("</plan>")
            blocks = [tail[:end_idx] if end_idx != -1 else tail]
    plan: list[list[str]] = []
    errors: list[str] = []
    if not blocks:
        return {"reasoning": reasoning[-1].strip() if reasoning else "", "plan": [], "parse_errors": ["no <plan> block"]}
    for raw in blocks[-1].splitlines():
        if raw.strip().startswith("```"):
            continue
        line = re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", raw.split(";")[0]).strip().strip("`").lower()
        if not line or line in ("<plan>", "</plan>", "<reasoning>", "</reasoning>"):
            continue
        m = _MACRO_RE.match(line)
        if not m:
            errors.append(f"unparseable line: {raw.strip()!r}")
            continue
        name, args = m.group(1), m.group(2).split()
        if name not in MACRO_SIGNATURES:
            errors.append(f"unknown skill: {name}")
            continue
        if len(args) != MACRO_SIGNATURES[name]:
            errors.append(f"{name} takes {MACRO_SIGNATURES[name]} args, got {len(args)}")
            continue
        if name == "clear-blocker" and args[2] not in ("grasp", "push"):
            errors.append(f"clear-blocker mode must be grasp or push, got {args[2]!r}")
            continue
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
    pddl_plan: list[list[str]] = []

    for idx, skill in enumerate(macro_plan):
        name, args = skill[0], skill[1:]
        if name == "clear-blocker":
            bname, dst, mode = args
            if bname not in box_map:
                return None, f"Step {idx}: unknown box {bname}"
            if dst not in wp_names:
                return None, f"Step {idx}: unknown waypoint {dst}"
            box = box_map[bname]
            other_boxes = {state.obj_at[k] for k in box_map if k != bname}
            fn = _transport_box_push if mode == "push" else _transport_box_grasp
            res = fn(
                adj,
                state,
                box,
                dst,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=other_boxes,
                respect_arm_turn=True,
                respect_door_width=False,
                margin=layout.robot.margin,
            )
            if res is None:
                return None, f"Step {idx}: cannot compile ({name} {bname} {dst} {mode}) — unreachable or no-turn conflict"
            acts, state = res
            if idx + 1 < len(macro_plan):
                acts, state = _retreat_after_drop(acts, state, other_boxes | {dst})
            pddl_plan.extend(acts)

        elif name in ("grasp-move", "push-move"):
            bname, dst = args
            if bname not in box_map:
                return None, f"Step {idx}: unknown box {bname}"
            if dst not in wp_names:
                return None, f"Step {idx}: unknown waypoint {dst}"
            box = box_map[bname]
            other_boxes = {state.obj_at[k] for k in box_map if k != bname}
            fn = _transport_box_grasp if name == "grasp-move" else _transport_box_push
            # Try physics-safe door width first, then fall back so MuJoCo catches narrow doors cleanly!
            res = fn(
                adj,
                state,
                box,
                dst,
                no_turn=no_turn,
                no_turn_arm=no_turn_arm,
                blocked_wps=other_boxes,
                respect_arm_turn=True,
                respect_door_width=True,
                margin=layout.robot.margin,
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
                    respect_arm_turn=True,
                    respect_door_width=False,
                    margin=layout.robot.margin,
                )
            if res is None:
                return None, f"Step {idx}: cannot compile ({name} {bname} {dst}) — blocked or no-turn conflict"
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
                    respect_arm_turn=True,
                )
            if res is None:
                return None, f"Step {idx}: cannot compile (go-to {dst})"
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
        return RolloutResult(
            success=False,
            pddl_valid=False,
            failure_reason="pddl_invalid" if err and "goals not reached" not in err else "goal_not_reached",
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

    # Build prefix choices (including a naive no-clear prefix for DPO/repair negatives!)
    prefixes: list[tuple[str, list[list[str]]]] = []
    if blockers:
        b0 = blockers[0]
        for dst in park_choices[:4]:
            prefixes.append((f"clear_grasp_{dst}", [["clear-blocker", b0.name, dst, "grasp"]]))
            prefixes.append((f"clear_push_{dst}", [["clear-blocker", b0.name, dst, "push"]]))
        prefixes.append(("naive_noclear", []))
    else:
        prefixes.append(("", []))

    # Build transport orderings & mode combinations for goal boxes (up to 2 boxes)
    goal_orders = list(itertools.permutations(box_goals)) if len(box_goals) == 2 else [tuple(box_goals)]
    mode_combos = list(itertools.product(["grasp-move", "push-move"], repeat=len(box_goals)))

    for ptag, pref in prefixes:
        for oidx, ordered_goals in enumerate(goal_orders):
            for modes in mode_combos:
                mp = list(pref)
                for atom, m in zip(ordered_goals, modes):
                    assert atom.object is not None
                    mp.append([m, atom.object, atom.waypoint])
                for atom in robot_goals:
                    mp.append(["go-to", atom.waypoint])
                mtag = "_".join(m.split("-")[0] for m in modes) if modes else "nav"
                otag = f"ord{oidx}_" if len(goal_orders) > 1 else ""
                tag = f"{ptag}_{otag}{mtag}".strip("_")
                _add(tag, mp)

    return out


def repair_plan_to_cot(
    layout: Layout,
    failure_reason: str,
    macro_plan: list[list[str]],
    *,
    cost: float | None = None,
) -> str:
    """Render a Turn-2 repair `<reasoning>...</reasoning>\\n<plan>...</plan>` trace conditioned on MuJoCo feedback."""
    lines = ["<reasoning>", f"1. Previous plan failed in MuJoCo with `{failure_reason}`."]
    if failure_reason == "grasp_too_heavy":
        lines.append("2. The box exceeds gripper payload capacity; switch from grasp to push.")
    elif failure_reason in ("fragile_damage", "slip_drift", "push_force_exceeded"):
        lines.append("2. Pushing failed physical constraints; switch from push to grasp.")
    elif failure_reason == "box_collision":
        lines.append("2. A blocking box obstructed the path; clear the blocker to an off-path parking spot first.")
    elif failure_reason in ("wall_collision", "doorway_collision", "infeasible_dynamics", "arm_collision"):
        lines.append("2. Trajectory collided with geometry; switch manipulation mode or choose a safer off-path parking spot.")
    elif failure_reason == "goal_not_reached":
        lines.append("2. Previous plan left a goal atom unsatisfied; output skills covering EVERY goal atom in Goal.")
    else:
        lines.append("2. Revise the skill sequence to satisfy all geometric and physical constraints.")
    step = 3
    for skill in macro_plan:
        name, args = skill[0], skill[1:]
        if name == "clear-blocker":
            lines.append(f"{step}. Clear {args[0]} to {args[1]} via {args[2]}.")
        elif name == "grasp-move":
            lines.append(f"{step}. Transport {args[0]} to {args[1]} via grasp-move.")
        elif name == "push-move":
            lines.append(f"{step}. Transport {args[0]} to {args[1]} via push-move.")
        elif name == "go-to":
            lines.append(f"{step}. Drive robot to {args[0]}.")
        step += 1
    if cost is not None:
        lines.append(f"{step}. Revised plan is MuJoCo-verified (cost={cost:.1f}).")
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
        if name == "clear-blocker":
            bname, dst, mode = args
            lbls = "/".join(box_map[bname].labels) or "standard"
            lines.append(f"{step}. Doorway is blocked by {bname} ({lbls}); clear it to {dst} using {mode}.")
        elif name == "grasp-move":
            bname, dst = args
            lbls = "/".join(box_map[bname].labels) or "standard"
            lines.append(f"{step}. Transport {bname} ({lbls}) to {dst} via grasp-move (safe for alcoves/fragile/slippery/high-friction).")
        elif name == "push-move":
            bname, dst = args
            lbls = "/".join(box_map[bname].labels) or "standard"
            lines.append(f"{step}. Transport {bname} ({lbls}) to {dst} via push-move (avoids gripper payload limit).")
        elif name == "go-to":
            lines.append(f"{step}. Navigate robot (arm stowed) to {args[0]}.")
        step += 1
    if cost is not None:
        lines.append(f"{step}. All goals satisfied and MuJoCo-verified (cost={cost:.1f}).")
    else:
        lines.append(f"{step}. Check: all goals satisfied.")
    lines.append("</reasoning>")
    lines.append("<plan>")
    for skill in macro_plan:
        lines.append("(" + " ".join(skill) + ")")
    lines.append("</plan>")
    return "\n".join(lines)


def run_hier_llm(
    client,
    layout: Layout,
    *,
    K: int = 1,
    fewshot: bool = True,
    sim_cfg: SimConfig | None = None,
) -> RolloutResult:
    """Run 1-shot or K-round MuJoCo-feedback hierarchical CoT LLM planning."""
    history: list[dict] = []
    seen_plans: set[str] = set()
    t0 = time.perf_counter()
    total_sim_calls = 0
    last_res: RolloutResult | None = None
    best_valid: RolloutResult | None = None
    repeat_count = 0

    for attempt in range(1, max(1, K) + 1):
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
                wall_time=time.perf_counter() - t0,
                sim_calls=total_sim_calls,
                plan_length=len(parsed["plan"]),
                attempts=attempt,
                plan=parsed["plan"],
                raw_response=raw,
            )
            history.append({"response": raw, "feedback": last_res.message})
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
        res.wall_time = time.perf_counter() - t0
        res.raw_response = raw
        last_res = res
        if res.pddl_valid and best_valid is None:
            best_valid = res
        if res.success:
            return res

        macro_txt = "\n".join("(" + " ".join(s) + ")" for s in parsed["plan"])
        fb = f"Failed macro plan:\n{macro_txt}\n{res.feedback_text()}"
        if repeated:
            fb += "\nWARNING: You repeated the exact same failed plan. Change the manipulation mode (grasp-move <-> push-move) or choose a different leaf parking waypoint."
        history.append({"response": raw, "feedback": fb})

    out = best_valid or last_res
    assert out is not None
    out.attempts = max(1, K)
    out.sim_calls = total_sim_calls
    out.wall_time = time.perf_counter() - t0
    return out
