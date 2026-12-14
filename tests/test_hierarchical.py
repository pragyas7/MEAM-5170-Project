"""Tests for hierarchical CoT planning, parser robustness, repair loop, and MuJoCo physics reliability."""
from __future__ import annotations

import json
from pathlib import Path

from data.generate import generate_hierarchical_dataset
from env.layout_generator import load_split, with_robot
from eval.metrics import mcnemar_exact_p, wilson_ci
from planner.generate_plans import OpenAICompatClient, parse_response
from planner.hierarchical import (
    FEWSHOT_HIER,
    candidate_macro_plans,
    compile_macro_plan,
    macro_plan_to_cot,
    parse_macro_response,
    render_compact_scene,
    run_hier_llm,
    verify_macro_plan,
)
from sim.config import load_robot_config


class _ScriptedClient:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, system: str, messages: list[dict], *, temperature: float | None = None) -> tuple[str, dict]:
        idx = min(len(self.calls), len(self.responses) - 1)
        self.calls.append({"messages": messages, "temperature": temperature})
        return self.responses[idx], {"input_tokens": 50, "output_tokens": 30}


def test_parsers_handle_stray_plan_tags_and_fences():
    tricky = (
        "<reasoning>\nI will write a <plan> with grasp-move.\n</reasoning>\n"
        "<plan>\n```pddl\n(grasp-move box0 z0)\n(go-to r1_c)\n```\n</plan>"
    )
    parsed = parse_macro_response(tricky)
    assert not parsed["parse_errors"], parsed["parse_errors"]
    assert parsed["plan"] == [["grasp-move", "box0", "z0"], ["go-to", "r1_c"]]

    tricky_flat = "<reasoning>Output inside <plan></reasoning><plan>\n(open-hand)\n</plan>"
    parsed_flat = parse_response(tricky_flat)
    assert not parsed_flat["parse_errors"], parsed_flat["parse_errors"]
    assert parsed_flat["plan"] == [["open-hand"]]


def test_compact_scene_hides_physics_and_lists_leaf_spots():
    lay = load_split("test_id", 4)[3]  # blocked_door
    txt = render_compact_scene(lay)
    assert "Off-path parking spots (leaf):" in txt
    assert "max_push_force" not in txt
    assert "max_grasp_mass" not in txt


def test_hier_repair_recovers_and_preserves_pddl_valid_and_bumps_temp():
    lays = load_split("test_id", 8)
    target, good_mp = None, None
    for lay in lays:
        for tag, mp in candidate_macro_plans(lay):
            if tag.startswith("naive_"):
                continue
            if verify_macro_plan(lay, mp).success:
                target, good_mp = lay, mp
                break
        if target is not None:
            break
    assert target is not None and good_mp is not None
    good_cot = macro_plan_to_cot(target, good_mp)

    # 1. Recovers after a malformed attempt
    c1 = _ScriptedClient(["<reasoning>oops</reasoning><plan>(bad-skill x)</plan>", good_cot])
    res = run_hier_llm(c1, target, K=3, fewshot=False)
    assert res.success, res.message
    assert res.attempts == 2

    # 2. If all attempts fail, bumps temperature on repeated plan and preserves earlier PDDL-valid attempt
    lay_blk = next(l for l in lays if l.family == "blocked_door")
    bad_noclear = "<reasoning>direct</reasoning>\n<plan>\n(go-to " + lay_blk.goal.atoms[0].waypoint + ")\n</plan>"
    c2 = _ScriptedClient([bad_noclear, bad_noclear, "no plan tags at all"])
    res2 = run_hier_llm(c2, lay_blk, K=3, fewshot=False)
    assert not res2.success
    assert res2.pddl_valid  # Preserved from attempt 1 instead of being overwritten by attempt 3 malformed_plan
    assert c2.calls[2]["temperature"] is not None and c2.calls[2]["temperature"] > 0.0

    # 3. Seeded K=3 repair produces identical outcome to unseeded K=3 while skipping attempt-1 LLM call
    c_unseeded = _ScriptedClient(["<reasoning>oops</reasoning><plan>(bad-skill x)</plan>", good_cot])
    res_unseeded = run_hier_llm(c_unseeded, target, K=3, fewshot=False)
    c_k1 = _ScriptedClient(["<reasoning>oops</reasoning><plan>(bad-skill x)</plan>"])
    res_k1 = run_hier_llm(c_k1, target, K=1, fewshot=False)
    c_seeded = _ScriptedClient([good_cot])
    res_seeded = run_hier_llm(c_seeded, target, K=3, fewshot=False, seed_attempt=res_k1)
    assert res_seeded.success == res_unseeded.success
    assert res_seeded.plan == res_unseeded.plan
    assert res_seeded.attempts == res_unseeded.attempts == 2
    assert len(c_seeded.calls) == 1


def test_hierarchical_dataset_generation_and_physics_solvability(tmp_path: Path):
    rb_A = load_robot_config("configs/robot_default.json")
    rb_B = load_robot_config("configs/robot_tight.json")

    out = tmp_path / "hier_mini.labeled.jsonl"
    summary = generate_hierarchical_dataset("train", 8, out, robot=rb_A, progress_every=0)
    assert summary["feasible_layouts"] >= 6, summary
    assert summary["turn1_examples"] >= 6
    sft_rows = [json.loads(l) for l in Path(summary["files"]["sft"]).read_text().splitlines() if l.strip()]
    assert any(r["turn"] == 1 for r in sft_rows)

    # Verify Config B (Pusher) solvability via with_robot() is high (no impossible heavy+fragile boxes)
    base = load_split("test_id", 8, robot=rb_A)
    shifted = [with_robot(l, rb_B) for l in base]
    ok_b = 0
    for lay in shifted:
        for tag, mp in candidate_macro_plans(lay):
            if tag.startswith("naive_"):
                continue
            if verify_macro_plan(lay, mp).success:
                ok_b += 1
                break
    assert ok_b >= 6, f"Expected >=6/8 Config B layouts solvable, got {ok_b}/8"


def test_openai_reasoning_model_detection():
    assert OpenAICompatClient._is_reasoning_model("o3-mini")
    assert OpenAICompatClient._is_reasoning_model("openai/gpt-5")
    assert not OpenAICompatClient._is_reasoning_model("gpt-4o")


def test_wilson_ci_and_mcnemar_exact_p():
    lo, hi = wilson_ci(52, 64)
    assert 0.69 <= lo <= 0.72 and 0.88 <= hi <= 0.90
    assert wilson_ci(0, 0) == (0.0, 0.0)

    recs_a = [{"id": f"x{i}", "success": i < 12} for i in range(15)]
    recs_b = [{"id": f"x{i}", "success": i < 2} for i in range(15)]
    st = mcnemar_exact_p(recs_a, recs_b)
    assert st["n_paired"] == 15 and st["a_only"] == 10 and st["b_only"] == 0
    assert st["p_value"] < 0.005


def test_hierarchical_dataset_synthesizes_goal_not_reached_repairs(tmp_path: Path):
    rb_A = load_robot_config("configs/robot_default.json")
    out = tmp_path / "gnr.labeled.jsonl"
    summary = generate_hierarchical_dataset("train", 16, out, robot=rb_A, progress_every=0)
    assert summary["repair_reasons"].get("goal_not_reached", 0) >= 1, summary
    assert summary["repair_reasons"].get("fragile_damage", 0) >= 1, summary
    assert summary["repair_reasons"].get("door_locked", 0) >= 1, summary
    assert summary["repair_reasons"].get("push_force_exceeded", 0) >= 1, summary


def test_hier_llm_adapts_across_door_and_fragile_mujoco_feedback():
    lays = load_split("test_id", 12)
    # Pick a layout with a locked door AND a fragile box (e.g. relocate_return_20000_0001)
    lay = next(l for l in lays if any(d.has_door for d in l.doorways) and any(b.fragile for b in l.state.boxes))
    good_mp = None
    for tag, mp in candidate_macro_plans(lay):
        if tag.startswith("naive_"):
            continue
        if verify_macro_plan(lay, mp).success:
            good_mp = mp
            break
    assert good_mp is not None
    nodoor_mp = next(mp for tag, mp in candidate_macro_plans(lay) if tag == "naive_nodoor")
    fast_frag_mp = [
        ["grasp-move", *sk[1:]] if sk[0] == "gentle-grasp-move" else sk
        for sk in good_mp
    ]

    client = _ScriptedClient(
        [
            macro_plan_to_cot(lay, nodoor_mp),
            macro_plan_to_cot(lay, fast_frag_mp),
            macro_plan_to_cot(lay, good_mp),
        ]
    )
    res = run_hier_llm(client, lay, K=3, fewshot=False)
    assert res.success, res.message
    assert res.attempts == 3
    assert "door_locked" in client.calls[1]["messages"][-1]["content"]
    assert "fragile_damage" in client.calls[2]["messages"][-1]["content"]


def test_macro_parser_strips_inline_comments_and_cot_omits_cost():
    raw = (
        "<reasoning>\nPlan it.\n</reasoning>\n"
        "<plan>\n"
        "(unlock-door d0) % unlock first\n"
        "(open-door d0) # push open\n"
        "(grasp-move box0 z0) -> deliver\n"
        "</plan>"
    )
    parsed = parse_macro_response(raw)
    assert not parsed["parse_errors"], parsed["parse_errors"]
    assert parsed["plan"] == [["unlock-door", "d0"], ["open-door", "d0"], ["grasp-move", "box0", "z0"]]

    lay = load_split("test_id", 1)[0]
    cot_with_cost = macro_plan_to_cot(lay, [["go-to", "r0_c"]], cost=42.5)
    cot_no_cost = macro_plan_to_cot(lay, [["go-to", "r0_c"]], cost=None)
    assert cot_with_cost == cot_no_cost
    assert "cost=" not in cot_with_cost


def test_hierarchical_dataset_emits_turn2_dpo_pairs(tmp_path: Path):
    rb_A = load_robot_config("configs/robot_default.json")
    out = tmp_path / "dpo_t2.labeled.jsonl"
    summary = generate_hierarchical_dataset("train", 16, out, robot=rb_A, progress_every=0)
    assert summary["fewshot"] is True
    sft_rows = [json.loads(l) for l in Path(summary["files"]["sft"]).read_text().splitlines() if l.strip()]
    assert "## Example" in sft_rows[0]["messages"][1]["content"]
    dpo_rows = [json.loads(l) for l in Path(summary["files"]["dpo"]).read_text().splitlines() if l.strip()]
    assert any(r.get("turn") == 1 for r in dpo_rows)
    assert any(r.get("turn") == 2 for r in dpo_rows)
    assert "## Example" in dpo_rows[0]["prompt"][1]["content"]


def test_hier_fewshot_and_parser_compiler_robustness():
    for ex_in, ex_out in FEWSHOT_HIER:
        assert "Off-path parking spots (leaf):" in ex_in
        assert "Surface zones:" in ex_in
        parsed = parse_macro_response(ex_out)
        assert not parsed["parse_errors"], parsed["parse_errors"]
        assert parsed["reasoning"] and parsed["plan"]

    # Mode aliases, HTML/slash comments, redundant 3rd mode arg, and missing <plan> tag recovery
    tricky = (
        "<reasoning>\nClear blocker then carry gently.\n</reasoning>\n"
        "(clear-blocker box0 s0 gentle-grasp-move) <!-- move out of way\n"
        "(grasp_move box0 s2 gentle_grasp) // upgrade to gentle\n"
    )
    parsed = parse_macro_response(tricky)
    assert not parsed["parse_errors"], parsed["parse_errors"]
    assert parsed["plan"] == [
        ["clear-blocker", "box0", "s0", "gentle-grasp"],
        ["gentle-grasp-move", "box0", "s2"],
    ]

    # Button suffix normalization & safe no-op on already-open door
    lays = load_split("test_id", 12)
    lay_door = next(l for l in lays if any(d.has_door for d in l.doorways) and any(not d.has_door for d in l.doorways))
    locked_d = next(d.name for d in lay_door.doorways if d.has_door)
    open_d = next(d.name for d in lay_door.doorways if not d.has_door)
    good_mp = next(
        mp for tag, mp in candidate_macro_plans(lay_door)
        if not tag.startswith("naive_") and verify_macro_plan(lay_door, mp).success
    )
    noisy_mp = [
        ["unlock-door", f"{locked_d}_btn"] if sk == ["unlock-door", locked_d] else sk
        for sk in good_mp
    ]
    noisy_mp = [["unlock-door", open_d], ["open-door", open_d], *noisy_mp]
    pddl, err = compile_macro_plan(lay_door, noisy_mp)
    assert err is None and pddl is not None

    # Grounded scene check on pddl_invalid feedback
    bad_client = _ScriptedClient(["<reasoning>x</reasoning><plan>(grasp-move fr0 z0)</plan>", macro_plan_to_cot(lay_door, good_mp)])
    res = run_hier_llm(bad_client, lay_door, K=2, fewshot=True)
    assert res.success
    assert "Scene check:" in bad_client.calls[1]["messages"][-1]["content"]
    assert "Boxes:" in bad_client.calls[1]["messages"][-1]["content"]


