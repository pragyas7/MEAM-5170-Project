"""Tests for hierarchical CoT planning, parser robustness, repair loop, and MuJoCo physics reliability."""
from __future__ import annotations

import json
from pathlib import Path

from data.generate import generate_hierarchical_dataset
from env.layout_generator import load_split, with_robot
from eval.metrics import mcnemar_exact_p, wilson_ci
from planner.generate_plans import OpenAICompatClient, parse_response
from planner.hierarchical import (
    candidate_macro_plans,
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
            if tag.startswith("naive_noclear"):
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
            if tag.startswith("naive_noclear"):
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
    summary = generate_hierarchical_dataset("train", 8, out, robot=rb_A, progress_every=0)
    assert summary["repair_reasons"].get("goal_not_reached", 0) >= 1, summary

