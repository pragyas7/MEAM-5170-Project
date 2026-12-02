# RTX 3060 (12 GB CUDA) Training & Evaluation Runbook

Everything CPU-runnable (procedural layouts, PDDL validator, 3D MuJoCo simulator & controllers, CoT dataset generator, classical baselines, and 3D demo renderer) runs on any laptop. This runbook runs the full **4-bit NF4 QLoRA CoT SFT + DPO** fine-tuning and **E1 / E2 / E3** evaluation on a single **NVIDIA RTX 3060 (12 GB VRAM)**.

## 1. Install on the RTX 3060 Machine

```bash
git clone <your-repo-url> Final_Proj && cd Final_Proj
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[cuda,dev]'
pytest -v
```

*(Optional: copy pre-generated `data/out/train_A.*` and `data/out/train_B.*` from your Mac via `scp`, or let `run_3060_pipeline.sh` generate them locally in ~2–3 minutes on CPU.)*

## 2. One-Command Full Run

```bash
bash scripts/run_3060_pipeline.sh
```

Expected runtime & VRAM on **RTX 3060 12 GB** (`Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4 QLoRA `r=16`, `bf16`, `paged_adamw_8bit`, gradient checkpointing):
- Peak VRAM: **~5.5–7.5 GB** (comfortable headroom inside 12 GB)
- Dataset generation (`train_A` 200 layouts + `train_B` 240 layouts in MuJoCo): **~2–4 min**
- `runs/sft_3060_A` (300 steps): **~18–25 min**
- `runs/sft_3060_B` (300 steps): **~18–25 min**
- `runs/dpo_3060_A` (150 steps, initialized from `runs/sft_3060_A`): **~15–22 min**
- `E1` (n=40) + `E2` (n=40) + `E3` (n=32 × 2 configs) evaluation: **~25–40 min**

## 3. Step-by-Step Commands

```bash
# Generate MuJoCo-verified CoT SFT & DPO datasets
python scripts/generate_data.py --split train --n 200 --robot-config configs/robot_default.json --out data/out/train_A.labeled.jsonl
python scripts/generate_data.py --split train --n 240 --robot-config configs/robot_tight.json   --out data/out/train_B.labeled.jsonl

# Stage 1: CoT SFT on Config A & Config B
python train/sft_qlora.py --config configs/sft_3060_A.json
python train/sft_qlora.py --config configs/sft_3060_B.json

# Stage 2: DPO on MuJoCo-verified chosen/rejected pairs (Config A)
python train/dpo_qlora.py --config configs/dpo_3060_A.json

# Evaluate Q1 (E1 test-ID vs. E2 test-OOD) & Q2 (E3 capability shift A vs. B)
python scripts/run_experiment.py configs/e1_id.json
python scripts/run_experiment.py configs/e2_ood.json --compare results/e1/metrics.json
python scripts/run_experiment.py configs/e3_shift.json

# Summarize into tables & poster figures + 3D MuJoCo demos
python scripts/summarize_results.py
python scripts/render_demo.py
```

## 4. Optional: Zero-Shot Frontier API Baseline (Claude / GPT)

```bash
export ANTHROPIC_API_KEY=...
python planner/generate_plans.py --scenarios data/out/test_id.scenarios.jsonl --provider anthropic --model claude-sonnet-4-20250514 --out results/claude_baseline.jsonl --limit 40
```
