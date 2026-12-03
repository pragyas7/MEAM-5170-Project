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


def test_hinged_door_opens_and_succeeds_in_mujoco():
    from planner.symbolic import solve_symbolic

    for idx in range(4):
        lay = generate_layout(idx, 77, "hinged_door")
        plan = solve_symbolic(lay)
        assert plan is not None
        res = verify_plan_mujoco(lay, plan)
        assert res.success, f"hinged_door idx={idx} failed: {res.failure_reason}: {res.message}"
