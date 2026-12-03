"""Tests for geometry, OccupancyGrid, layout_generator, PDDL serialization, and with_robot()."""
from __future__ import annotations

from env.geometry import HEADING_ANGLE, HEADING_VEC, OPPOSITE, OccupancyGrid
from env.layout_generator import FAMILIES, GenConfig, generate_layout, load_split, with_robot
from env.models import RobotSpec
from env.pddl import layout_to_symbolic, scenario_record


def test_occupancy_grid_carve_and_turn():
    g = OccupancyGrid(4.0, 4.0, res=0.05)
    assert not g.is_free(1.0, 1.0)
    g.carve(0.5, 0.5, 2.0, 2.0)
    assert g.is_free(1.5, 1.5)
    assert g.can_turn(1.5, 1.5, length=0.50, width=0.40, margin=0.03)
    # Narrow 0.60 m corridor: can fit straight along x, cannot turn 360 in place
    g2 = OccupancyGrid(4.0, 4.0, res=0.05)
    g2.carve(0.5, 1.5, 2.0, 0.60)
    assert not g2.sweep_collides((1.0, 1.8), (2.0, 1.8), HEADING_ANGLE["east"], 0.50, 0.40, 0.03)
    assert not g2.can_turn(1.5, 1.8, 0.50, 0.40, 0.03)
    w = g2.min_width_along((1.0, 1.8), (2.0, 1.8), "east")
    assert 0.50 <= w <= 0.70


def test_all_five_families_generate_deterministically():
    for idx, fam in enumerate(FAMILIES):
        a = generate_layout(idx, 123, fam)
        b = generate_layout(idx, 123, fam)
        assert a.model_dump() == b.model_dump()
        assert a.n_rooms >= 2
        assert len(a.waypoints) >= a.n_rooms
        assert len(a.edges) >= 1
        assert len(a.goal.atoms) >= 1


def test_pddl_hides_physics_and_renders_valid_problem():
    lay = generate_layout(0, 42, "no_turn")
    sym = layout_to_symbolic(lay)
    pddl = sym.render_pddl()
    desc = sym.render_description()
    assert "(define (problem " in pddl
    assert "(:domain mobile-grasp-push)" in pddl
    assert "(opposite north south)" in pddl
    assert "Waypoints:" in desc and "Goal:" in desc
    # Hidden fields must not leak into PDDL text
    assert "max_push_force" not in pddl
    assert "no_turn_arm" not in pddl


def test_with_robot_expands_no_turn_arm_for_longer_arm():
    lays = load_split("test_id", 6)
    tight = RobotSpec(length=0.50, width=0.46, arm_extra=0.38, max_push_force=16.0, max_grasp_mass=3.8)
    grew = False
    for lay in lays:
        shifted = with_robot(lay, tight)
        assert shifted.robot.arm_extra == 0.38
        if len(shifted.no_turn_arm) > len(lay.no_turn_arm):
            grew = True
    assert grew


def test_scenario_record_matches_generate_plans_schema():
    lay = generate_layout(0, 7, "blocked_door")
    sc = scenario_record(lay)
    for key in ("id", "family", "description", "pddl_problem", "symbolic", "layout"):
        assert key in sc
    assert set(OPPOSITE.keys()) == set(HEADING_VEC.keys())


def test_stratified_room_variety_and_no_initial_overlap():
    for split in ("test_id", "test_ood"):
        lays = load_split(split, 16)
        combos_by_fam: dict[str, set[tuple[bool, bool]]] = {}
        for lay in lays:
            r_wp = min(lay.waypoints, key=lambda w: (w.x - lay.state.robot.x) ** 2 + (w.y - lay.state.robot.y) ** 2)
            box_goals = {g.object: g.waypoint for g in lay.goal.atoms if g.kind == "box_at"}
            for b in lay.state.boxes:
                b_wp = min(lay.waypoints, key=lambda w: (w.x - b.pose.x) ** 2 + (w.y - b.pose.y) ** 2)
                assert b_wp.name != r_wp.name, f"{lay.id}: robot spawned on {b.name} at {b_wp.name}"
                if lay.family != "multi_relocate" and b.name in box_goals:
                    g_wp = lay.waypoint(box_goals[b.name])
                    combos_by_fam.setdefault(lay.family, set()).add(
                        (b_wp.room == r_wp.room, b_wp.room == g_wp.room)
                    )
        for fam, combos in combos_by_fam.items():
            assert combos == {(True, True), (True, False), (False, True), (False, False)}, (
                f"{split}/{fam} missing room-variety combos: {combos}"
            )


def test_hinged_door_option_disabled_by_default_and_opt_in_works():
    default_lays = load_split("test_id", 16)
    assert all(lay.family != "hinged_door" for lay in default_lays)
    assert all(not d.hinged for lay in default_lays for d in lay.doorways)

    lay = generate_layout(0, 77, "hinged_door")
    assert lay.n_boxes == 0
    assert any(d.hinged and not d.door_open for d in lay.doorways)
    sym = layout_to_symbolic(lay)
    assert sym.doors
    assert "(door-closed " in sym.render_pddl()
    assert "Hinged doors:" in sym.render_description()
