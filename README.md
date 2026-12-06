# Trajectory-Guided Learning for PDDL + MuJoCo Mobile Manipulation TAMP

MEAM 5170 Final Project · Team: Pragya Singh, Vasumathi Venkat.

A language-model task planner writes **Chain-of-Thought PDDL plans** (`<reasoning>...</reasoning><plan>...</plan>`) for a **3D wheeled mobile manipulator** (`domain.pddl`: `turn`, `drive-forward`, `drive-backward`, `move-arm`, `grasp`, `push`, `open-hand`, `close-hand`) navigating multi-room floor plans with doorways, tight alcoves, and boxes.

Crucially, **continuous physics is hidden from the LLM**: exact doorway widths, alcove widths, box sizes/masses/friction, push-force limits, gripper payload limits, and extended-arm turning clearances (`no_turn_arm`) are omitted from the PDDL problem. A **real MuJoCo rigid-body simulation** executes every symbolically valid PDDL plan with differential-drive wheels, telescoping arm, parallel-jaw gripper, and Coulomb floor friction, producing grounded pass/fail labels, failure diagnostics, and trajectory costs. We fine-tune on that MuJoCo feedback via **CoT SFT** and **DPO** (4-bit QLoRA on RTX 3060 12 GB or Apple Silicon MLX).

*(The earlier 2D kinematic disc prototype is preserved on the `legacy-2d` git branch.)*

---

## Research Questions

1. **Q1 (Compositional & Task-Family Generalization — E1 vs. E2):** Does a planner fine-tuned on 2–3 room layouts (`relocate`, `relocate_return`, `no_turn`, `blocked_door`) generalize to larger 4–5 room layouts and the held-out multi-object `multi_relocate` family?
2. **Q2 (Symbolic Task Structure vs. Robot Capability Limits — E3 via `with_robot`):** When we swap the robot's physical spec (`configs/robot_default.json` Lifter: `width=0.40 m, arm_extra=0.30 m, max_grasp=7.0 kg, max_push=30 N` → `configs/robot_tight.json` Pusher: `width=0.44 m, arm_extra=0.34 m, max_grasp=3.5 kg, max_push=48 N`), does fine-tuning transfer symbolic TAMP reasoning or overfit to Config A's physical limits?

---

## Architecture

| Path | Role |
| --- | --- |
| `domain.pddl` | PDDL domain (`mobile-grasp-push`) with `:conditional-effects` & `:negative-preconditions` |
| `env/` | `models.py`, `geometry.py` (`OccupancyGrid`), `layout_generator.py` (`with_robot`), `pddl.py`, `render_2d.py` |
| `planner/` | `validator.py` (exact PDDL validator), `symbolic.py` (graph-search planners & CoT generator), `hierarchical.py` (macro-skill CoT planner & PDDL compiler), `generate_plans.py` (Anthropic/OpenAI/Gemini/OpenRouter/HF/MLX clients), `repair.py` (in-context feedback loop) |
| `sim/` | `mjcf.py` (procedural 3D MuJoCo rooms + wheeled base + telescoping arm + parallel gripper), `controller.py` (closed-loop trajectory tracking & contact/force verification), `verifier.py`, `render.py` (3D GIF/PNG exporter) |
| `data/` | `generate.py` — rolls out candidate plans in MuJoCo to write `.scenarios.jsonl`, `.sft.jsonl`, and `.dpo.jsonl` |
| `train/` | `sft_qlora.py` & `dpo_qlora.py` (RTX 3060 12 GB NF4 QLoRA), `sft_mlx.py` (Apple Silicon MLX QLoRA) |
| `eval/` | `metrics.py` (PDDL-valid vs. MuJoCo-feasible gap, family breakdown), `plots.py`, `runner.py` |
| `configs/` | `robot_default.json`, `robot_tight.json`, `sft_3060_*.json`, `dpo_3060_A.json`, `e1_*.json`, `e2_*.json`, `e3_*.json` |
| `scripts/` | CLI entry points + `run_3060_pipeline.sh` |
| `tests/` | Unit & end-to-end tests across `env`, `planner`, `sim`, `data`, `eval` |

---

## Setup

### Local CPU / Mac (simulation, data generation, tests, rendering)
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -v
```

### CUDA GPU (RTX 3060 12 GB / 3090 / 4090 / A100) — CoT SFT + DPO + Full Eval
```bash
pip install -e '.[cuda,dev]'
bash scripts/run_cuda_pipeline.sh --quick   # ~4 min smoke test
bash scripts/run_cuda_pipeline.sh           # full paper-grade run (E1/E2 n=64, E3 n=48x2)
```
See [GPU_RUNBOOK.md](GPU_RUNBOOK.md) for auto-VRAM selection (4-bit NF4 vs. bf16) and step-by-step CUDA instructions.

### Apple Silicon Mac (optional local MLX fine-tuning)
```bash
uv pip install --python .venv/bin/python -e '.[mlx]'
.venv/bin/python train/sft_mlx.py --config configs/sft_mlx_A.json
```

---

## Key Commands

```bash
# 1. Generate MuJoCo-verified Hierarchical CoT SFT (Turn-1 + Turn-2 Repair) & DPO datasets (runs on CPU!)
.venv/bin/python scripts/generate_data.py --mode hierarchical --split train --n 200 --robot-config configs/robot_default.json --out data/out/train_A.labeled.jsonl
.venv/bin/python scripts/generate_data.py --mode hierarchical --split train --n 240 --robot-config configs/robot_tight.json   --out data/out/train_B.labeled.jsonl

# 2. Dry-run training configs on laptop (verifies JSONL format & token counts)
.venv/bin/python train/sft_qlora.py --config configs/sft_3060_A.json --dry-run
.venv/bin/python train/dpo_qlora.py --config configs/dpo_3060_A.json --dry-run

# 3. Run baseline, local MLX, or frontier LLM experiments (E1, E2, E3)
.venv/bin/python scripts/run_experiment.py configs/e1_id.json --planners naive,oracle
.venv/bin/python scripts/run_experiment.py configs/e2_ood.json --planners naive,oracle --compare results/e1/metrics.json
.venv/bin/python scripts/run_experiment.py configs/e3_shift.json --planners naive,oracle

# 3b. Run frontier LLM evaluation (zero extra installs — set ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY)
export ANTHROPIC_API_KEY=...  # or OPENAI_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY
.venv/bin/python scripts/run_experiment.py configs/e1_frontier.json --provider anthropic --model claude-sonnet-4-20250514
.venv/bin/python scripts/run_experiment.py configs/e2_frontier.json --provider anthropic --model claude-sonnet-4-20250514 --compare results/e1_frontier/metrics.json
.venv/bin/python scripts/run_experiment.py configs/e3_frontier.json --provider anthropic --model claude-sonnet-4-20250514

# 4. Build summary Markdown/LaTeX tables & overview plots
.venv/bin/python scripts/summarize_results.py

# 5. Render 3D MuJoCo demo GIFs & comparison figures
.venv/bin/python scripts/render_demo.py
```
