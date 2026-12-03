"""Tests for the PDDL validator, CoT parser, symbolic search, and FEWSHOT examples."""
from __future__ import annotations

from env.layout_generator import FAMILIES, generate_layout
from env.pddl import layout_to_symbolic
from planner.generate_plans import FEWSHOT, build_messages, parse_response
from planner.symbolic import candidate_plans, naive_plan, plan_to_cot, solve_symbolic
from planner.validator import validate_plan


def test_fewshot_examples_parse_and_validate_cleanly():
    for sym, text in FEWSHOT:
        parsed = parse_response(text)
        assert not parsed["parse_errors"], parsed["parse_errors"]
        assert parsed["reasoning"]
        res = validate_plan(sym, parsed["plan"])
        assert res.ok, res.message
        assert res.goal_satisfied


def test_validator_rejects_bad_preconditions_and_no_turn():
    sym, _ = FEWSHOT[0]
    # Turning at a no-turn waypoint must fail
    bad = [
        ["turn", "r1_c", "east", "north"],
        ["drive-forward", "r1_c", "a0_m", "north"],
        ["drive-forward", "a0_m", "a0", "north"],
        ["turn", "a0", "north", "south"],
    ]
    res = validate_plan(sym, bad)
    assert not res.ok
    assert res.error == "pddl_invalid"
    assert res.failed_step == 3
    assert "no-turn" in res.message


def test_symbolic_planners_produce_valid_pddl_and_parseable_cot():
    for idx, fam in enumerate(FAMILIES):
        lay = generate_layout(idx, 99, fam)
        sym = layout_to_symbolic(lay)
        np_ = naive_plan(lay)
        assert validate_plan(sym, np_).ok
        op = solve_symbolic(lay)
        assert op is not None
        assert validate_plan(sym, op).ok
        cot = plan_to_cot(sym, op)
        parsed = parse_response(cot)
        assert not parsed["parse_errors"]
        assert parsed["plan"] == op
        assert len(candidate_plans(lay)) >= 1


def test_build_messages_supports_feedback_history():
    lay = generate_layout(0, 5, "relocate")
    from env.pddl import scenario_record

    sc = scenario_record(lay)
    system, msgs = build_messages(
        sc,
        history=[{"response": "<plan>(open-hand)</plan>", "feedback": "Step 0 invalid"}],
        fewshot=False,
        physics_hint=True,
    )
    assert "real physical robot" in system
    assert len(msgs) == 3
    assert msgs[1]["role"] == "assistant"
    assert "Executing that plan failed" in msgs[2]["content"]


def test_hinged_door_pddl_validation_and_symbolic_plan():
    lay = generate_layout(0, 77, "hinged_door")
    sym = layout_to_symbolic(lay)
    op = solve_symbolic(lay)
    assert op is not None
    assert any(act[0] == "open-door" for act in op)
    res = validate_plan(sym, op)
    assert res.ok and res.goal_satisfied, res.message
    cot = plan_to_cot(sym, op)
    assert not parse_response(cot)["parse_errors"]
    # Dropping open-door must fail symbolic validation
    without_open = [act for act in op if act[0] != "open-door"]
    bad = validate_plan(sym, without_open)
    assert not bad.ok
    assert bad.error == "pddl_invalid"


def test_validator_provides_rich_state_and_edge_feedback():
    sym, _ = FEWSHOT[0]
    bad = [["turn", "r1_c", "east", "north"], ["drive-backward", "r1_c", "d0_b", "north"]]
    res = validate_plan(sym, bad)
    assert not res.ok
    assert "State before step:" in res.message
    assert "Outgoing edges from r1_c:" in res.message
    assert "drive-backward takes 4 args" in res.message
    # Render description includes per-waypoint directed neighbors
    desc = sym.render_description()
    assert "Edges (directed neighbors per waypoint):" in desc
    assert "west->d0_b" in desc
