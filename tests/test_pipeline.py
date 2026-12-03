"""End-to-end tests: CoT dataset generation, LLM repair loop, E3 shift runner, and 3D render."""
from __future__ import annotations

import json
from pathlib import Path

from data.generate import generate_dataset
from env.layout_generator import load_split
from env.pddl import layout_to_symbolic
from eval.runner import run_experiment
from planner.repair import run_llm_with_repair
from planner.symbolic import candidate_plans, plan_to_cot
from sim.render import render_snapshot
from sim.verifier import verify_plan_mujoco


class _FakeCoTClient:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = 0

    def complete(self, system: str, messages: list[dict]) -> tuple[str, dict]:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx], {"input_tokens": 100, "output_tokens": 50}


def test_repair_loop_recovers_after_failed_attempt():
    lays = load_split("test_id", 8)
    target = None
    good_plan = None
    for lay in lays:
        for _, p in candidate_plans(lay):
            if verify_plan_mujoco(lay, p).success:
                target, good_plan = lay, p
                break
        if target is not None:
            break
    assert target is not None and good_plan is not None
    sym = layout_to_symbolic(target)
    good_cot = plan_to_cot(sym, good_plan)
    client = _FakeCoTClient(["<reasoning>bad</reasoning><plan>(open-hand)</plan>", good_cot])
    res = run_llm_with_repair(client, target, verify_plan_mujoco, K=3, fewshot=False)
    assert res.success, res.message
    assert res.attempts == 2
    assert client.calls == 2


def test_dataset_generation_writes_sft_and_dpo(tmp_path: Path):
    out = tmp_path / "mini.labeled.jsonl"
    summary = generate_dataset("train", 6, out, symbolic_n=6, progress_every=0)
    assert summary["layouts"] == 6
    assert summary["sft_examples"] >= 6
    sft_rows = [json.loads(l) for l in Path(summary["files"]["sft"]).read_text().splitlines() if l.strip()]
    assert [m["role"] for m in sft_rows[0]["messages"]] == ["system", "user", "assistant"]
    assert "<reasoning>" in sft_rows[0]["messages"][-1]["content"]
    assert "<plan>" in sft_rows[0]["messages"][-1]["content"]
    assert any(len(r["messages"]) == 5 for r in sft_rows), "Expected multi-turn repair SFT rows"
    assert any(r.get("tag", "").endswith("_renamed") or r.get("tag") == "symbolic_stage0" for r in sft_rows)


def test_e3_shift_experiment_and_3d_render(tmp_path: Path):
    spec = {
        "name": "E3_smoke",
        "split": "test_id",
        "n": 2,
        "planners": ["naive", "oracle", "tuned_A"],
        "output_dir": str(tmp_path / "e3"),
        "robot_configs": {
            "A": "configs/robot_default.json",
            "B": "configs/robot_tight.json",
        },
        "adapters": {"tuned_A": str(tmp_path / "missing_adapter")},
    }
    out = run_experiment(spec)
    assert len(out["runs"]) == 2
    assert (tmp_path / "e3" / "shift.json").exists()
    assert (tmp_path / "e3" / "shift.png").exists()
    assert any(s["planner"] == "tuned_A" for s in out["runs"][0]["metrics"]["skipped_planners"])

    img = render_snapshot(load_split("test_id", 1)[0], tmp_path / "snap.png", width=320, height=240)
    assert img.exists() and img.stat().st_size > 1000
