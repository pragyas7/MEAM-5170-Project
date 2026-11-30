"""Tests for Dubins turning-radius paths, dataset generation, and adapter runner wiring."""

from __future__ import annotations

import json
from pathlib import Path

from data.generate import generate
from env.fixtures import two_room_layout
from eval.runner import _adapter_for, run_experiment, run_one
from opt.config import OptimizerConfig
from opt.dynamics import controls_respect_bounds
from opt.paths import time_parameterize
from planner.prompt import SYSTEM_PROMPT
from planner.schema import plan_to_json
from planner.symbolic import symbolic_plan


class _FakeClient:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0

    def complete(self, prompt: str, temperature: float = 0.0) -> str:
        self.calls += 1
        return self.reply


def test_dubins_min_turn_radius_respects_bounds():
    traj = time_parameterize(
        [(0.0, 0.0), (2.0, 1.5)],
        start_theta=2.4,
        v_max=0.6,
        w_max=0.8,
        min_turn_radius=0.35,
        final_theta=0.0,
    )
    assert traj is not None
    assert controls_respect_bounds(
        traj["v"],
        traj["omega"],
        v_min=0.0,
        v_max=0.6,
        w_max=0.8,
        min_turn_radius=0.35,
    )
    assert abs(traj["x"][-1] - 2.0) < 0.05
    assert abs(traj["y"][-1] - 1.5) < 0.05


def test_adapter_resolution_supports_repair_suffix():
    spec = {"adapters": {"tuned_A": "runs/sft_A", "tuned_B": "runs/sft_B"}}
    assert _adapter_for("tuned_A", spec) == "runs/sft_A"
    assert _adapter_for("tuned_A_repair", spec) == "runs/sft_A"
    assert _adapter_for("tuned_B_repair", spec) == "runs/sft_B"
    assert _adapter_for("tuned_missing", spec) is None


def test_run_one_dispatches_tuned_and_tuned_repair():
    layout = two_room_layout(box_in_room=True, goal="push")
    good_json = plan_to_json(symbolic_plan(layout))
    cfg = OptimizerConfig(polish=False)

    client = _FakeClient(good_json)
    res = run_one(layout, "tuned_A", cfg, client=client)
    assert res.success, res.message
    assert client.calls == 1

    client_r = _FakeClient(good_json)
    res_r = run_one(layout, "tuned_A_repair", cfg, K=2, client=client_r)
    assert res_r.success, res_r.message
    assert client_r.calls == 1


def test_generate_writes_system_prompt_and_dpo_pairs(tmp_path: Path):
    out = tmp_path / "mini.jsonl"
    summary = generate(
        "train",
        4,
        out,
        candidates=4,
        config=OptimizerConfig(polish=False),
        seed=0,
        progress_every=0,
    )
    assert summary["sft_examples"] >= 1
    sft_rows = [json.loads(line) for line in Path(summary["sft"]).read_text().splitlines() if line.strip()]
    assert sft_rows[0]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert sft_rows[0]["messages"][1]["role"] == "user"
    assert sft_rows[0]["messages"][2]["role"] == "assistant"


def test_shift_experiment_writes_shift_plot_and_skips_missing_adapters(tmp_path: Path):
    spec = {
        "name": "E3_test",
        "split": "test_id",
        "n": 2,
        "planners": ["oracle", "tuned_A"],
        "output_dir": str(tmp_path / "e3"),
        "optimizer_configs": {
            "A": "configs/optimizer_default.json",
            "B": "configs/optimizer_tight.json",
        },
        "adapters": {"tuned_A": str(tmp_path / "nonexistent_adapter")},
    }
    out = run_experiment(spec)
    assert len(out["runs"]) == 2
    assert (tmp_path / "e3" / "shift.json").exists()
    assert (tmp_path / "e3" / "shift.png").exists()
    skipped = out["runs"][0]["metrics"]["skipped_planners"]
    assert any(item["planner"] == "tuned_A" for item in skipped)
