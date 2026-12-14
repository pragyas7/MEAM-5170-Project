"""Tests for MuJoCo MJCF generation, real physics execution, and hidden-physics failure detection."""
from __future__ import annotations

import mujoco

from env.layout_generator import generate_layout, load_split
from env.models import RobotSpec
from planner.symbolic import candidate_plans, naive_plan
from sim.mjcf import build_mjcf
from sim.verifier import verify_plan_mujoco


def test_mjcf_compiles_and_steps_cleanly():
    lay = generate_layout(0, 42, "relocate")
    xml = build_mjcf(lay)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(20):
        mujoco.mj_step(m, d)
    assert d.time > 0.15


def test_blocked_door_naive_fails_in_mujoco_and_oracle_succeeds():
    lays = [lay for lay in load_split("test_id", 16) if lay.family == "blocked_door"]
    found_contrast = False
    for lay in lays:
        rn = verify_plan_mujoco(lay, naive_plan(lay))
        assert rn.pddl_valid  # PDDL thinks driving through the blocker is valid!
        if rn.success:
            continue
        assert rn.failure_reason == "box_collision"
        for _, plan in candidate_plans(lay):
            ro = verify_plan_mujoco(lay, plan)
            if ro.success:
                found_contrast = True
                break
        if found_contrast:
            break
    assert found_contrast, "Expected blocked_door where naive crashes in MuJoCo and oracle succeeds"


def test_hidden_push_force_and_grasp_mass_limits_trigger():
    lay = generate_layout(0, 42, "relocate")
    # Make box0 heavy & high-friction and tighten robot limits
    lay.state.boxes[0].mass = 6.5
    lay.state.boxes[0].mu = 0.85
    lay.robot = RobotSpec(max_push_force=10.0, max_grasp_mass=3.0)
    plan = naive_plan(lay)
    res = verify_plan_mujoco(lay, plan)
    assert not res.success
    assert res.failure_reason in ("grasp_too_heavy", "push_force_exceeded", "box_collision", "wall_collision")


def test_fragile_object_requires_gentle_slower_low_force():
    lay = generate_layout(0, 42, "relocate")
    b = lay.state.boxes[0]
    b.mass = 2.0
    b.mu = 0.55
    b.fragile = False
    b.fragile_max_force = None

    from planner.hierarchical import verify_macro_plan

    dst = lay.goal.atoms[0].waypoint
    door_prefix = []
    for d in lay.doorways:
        if d.has_door:
            door_prefix.extend([["unlock-door", d.name], ["open-door", d.name]])

    res_fast_ref = verify_macro_plan(lay, [*door_prefix, ["grasp-move", b.name, dst]])
    assert res_fast_ref.success, res_fast_ref.message

    b.fragile = True
    b.fragile_max_force = 4.2
    res_fast_frag = verify_macro_plan(lay, [*door_prefix, ["grasp-move", b.name, dst]])
    assert not res_fast_frag.success
    assert res_fast_frag.failure_reason == "fragile_damage"

    res_push_frag = verify_macro_plan(lay, [*door_prefix, ["push-move", b.name, dst]])
    assert not res_push_frag.success
    assert res_push_frag.failure_reason == "fragile_damage"

    res_gentle = verify_macro_plan(lay, [*door_prefix, ["gentle-grasp-move", b.name, dst]])
    assert res_gentle.success, res_gentle.message
    assert res_gentle.sim_time > res_fast_ref.sim_time


def test_locked_door_button_and_open_door_physics():
    from planner.hierarchical import candidate_macro_plans, verify_macro_plan

    lays = load_split("test_id", 12)
    lay = next(l for l in lays if any(d.has_door for d in l.doorways))
    locked_door = next(d for d in lay.doorways if d.has_door)

    nodoor = next(mp for tag, mp in candidate_macro_plans(lay) if tag == "naive_nodoor")
    res_locked = verify_macro_plan(lay, nodoor)
    assert not res_locked.success
    assert res_locked.failure_reason == "door_locked"

    closed_only = next(mp for tag, mp in candidate_macro_plans(lay) if tag == "naive_closed")
    res_closed = verify_macro_plan(lay, closed_only)
    assert not res_closed.success
    assert res_closed.failure_reason == "door_closed"

    # Unlocking + opening succeeds
    ok = False
    for tag, mp in candidate_macro_plans(lay):
        if tag.startswith("naive_"):
            continue
        if ["unlock-door", locked_door.name] in mp and ["open-door", locked_door.name] in mp:
            if verify_macro_plan(lay, mp).success:
                ok = True
                break
    assert ok, f"Expected locked-door layout {lay.id} to succeed with unlock-door + open-door"


def test_floor_regions_ice_overshoot_and_carpet_stall():
    from env.models import FloorRegion
    from planner.hierarchical import verify_macro_plan

    # Pick a room & axis-aligned spot/zone from a generated layout
    lay = generate_layout(0, 77, "relocate")
    r0, dst_wp = None, None
    for rm in lay.rooms:
        cands = [
            w
            for w in lay.waypoints
            if w.room == rm.name
            and w.kind in ("spot", "zone")
            and (abs(w.y - rm.center[1]) < 0.1 or abs(w.x - rm.center[0]) < 0.1)
        ]
        if cands:
            r0, dst_wp = rm, cands[0]
            break
    assert r0 is not None and dst_wp is not None, "Expected axis-aligned spot/zone in layout"
    b = lay.state.boxes[0]
    b.fragile = False
    b.fragile_max_force = None
    b.mass = 3.0
    b.mu = 0.55

    rc_wp = lay.waypoint(f"{r0.name}_c")
    # Face robot directly toward dst_wp
    import math

    th0 = math.atan2(dst_wp.y - rc_wp.y, dst_wp.x - rc_wp.x)
    lay.state.robot.x, lay.state.robot.y, lay.state.robot.theta = rc_wp.x, rc_wp.y, th0
    b.pose.x, b.pose.y, b.pose.theta = rc_wp.x, rc_wp.y, 0.0
    lay.goal.atoms = [lay.goal.atoms[0].model_copy(update={"waypoint": dst_wp.name, "object": b.name})]

    # 1. Ice patch covering both rc_wp and dst_wp -> fast push overshoots (slip_drift), gentle-push & grasp succeed
    lay.floor_regions = [
        FloorRegion(name="fr_ice", room=r0.name, surface="ice", mu_floor=0.025, x=r0.x + 0.1, y=r0.y + 0.1, w=r0.w - 0.2, h=r0.h - 0.2)
    ]
    res_fast_ice = verify_macro_plan(lay, [["push-move", b.name, dst_wp.name]])
    assert not res_fast_ice.success
    assert res_fast_ice.failure_reason == "slip_drift"
    res_gentle_ice = verify_macro_plan(lay, [["gentle-push-move", b.name, dst_wp.name]])
    assert res_gentle_ice.success, res_gentle_ice.message

    # 2. Carpet patch -> push stalls completely (push_force_exceeded), grasp is mandatory and succeeds
    lay.floor_regions = [
        FloorRegion(name="fr_carpet", room=r0.name, surface="carpet", mu_floor=3.0, x=r0.x + 0.1, y=r0.y + 0.1, w=r0.w - 0.2, h=r0.h - 0.2)
    ]
    res_push_carpet = verify_macro_plan(lay, [["push-move", b.name, dst_wp.name]])
    assert not res_push_carpet.success
    assert res_push_carpet.failure_reason == "push_force_exceeded"
    res_grasp_carpet = verify_macro_plan(lay, [["grasp-move", b.name, dst_wp.name]])
    assert res_grasp_carpet.success, res_grasp_carpet.message
