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


def test_doors_buttons_and_floor_regions_across_split():
    lays = load_split("test_id", 16)
    has_door_count = sum(1 for l in lays for d in l.doorways if d.has_door)
    no_door_count = sum(1 for l in lays for d in l.doorways if not d.has_door)
    assert has_door_count >= 1 and no_door_count >= 1, "Some doorways should have buttons/doors, not all"
    assert any(fr.surface == "ice" and fr.mu_floor < 0.08 for l in lays for fr in l.floor_regions)
    assert any(fr.surface == "carpet" and fr.mu_floor >= 2.4 for l in lays for fr in l.floor_regions)
    assert any(b.fragile for l in lays for b in l.state.boxes)
