# CUDA GPU Training & Evaluation Runbook (RTX 3060 / 3090 / 4090 / A100)

Everything CPU-runnable (procedural layouts, PDDL validator, 3D MuJoCo simulator & controllers, CoT dataset generator, classical baselines, and 3D demo renderer) runs on any laptop. This runbook runs the full **Hierarchical CoT SFT + DPO** fine-tuning and **E1 / E2 / E3** evaluation on any NVIDIA CUDA GPU.

Both `train/sft_qlora.py`, `train/dpo_qlora.py`, and `HuggingFaceClient` **auto-detect GPU VRAM**:
- **< 20 GB VRAM** (e.g., RTX 3060 12 GB, T4 16 GB): **4-bit NF4 QLoRA** (`paged_adamw_8bit`, ~6–7.5 GB peak VRAM)
- **>= 20 GB VRAM** (e.g., RTX 3090 / 4090 24 GB, L4 / A10 / A100): **pure bf16 LoRA** (~11–14 GB peak VRAM, ~2× faster)

---

## 1. Setup on the CUDA Machine

```bash
git clone <your-repo-url> Final_Proj && cd Final_Proj
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e '.[cuda,dev]'
pytest -v
```

*(If running on headless Linux without an X display for 3D MuJoCo demo rendering, install `libegl1` or `libosmesa6` and set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.)*

---

## 2. One-Command Run

```bash
# Quick ~4 min end-to-end smoke test (verifies CUDA + SFT + DPO + eval stack)
bash scripts/run_cuda_pipeline.sh --quick

# Full paper-grade run (260 train layouts A & B -> SFT A/B -> DPO A/B -> E1 n=64, E2 n=64, E3 n=48x2)
bash scripts/run_cuda_pipeline.sh
```

Expected wall time for the full run (`Qwen/Qwen2.5-3B-Instruct`, hierarchical CoT ~500 tok):
- Dataset generation (`train_A` + `train_B`, 260 layouts each on CPU): **~3 min**
- Stage-1 SFT (`runs/sft_3060_A` 45 steps + `runs/sft_3060_B` 60 steps): **~3–5 min** on 3090/4090 (**~8–12 min** on 3060)
- Stage-2 DPO (`runs/dpo_3060_A` 45 steps + `runs/dpo_3060_B` 45 steps, dual-adapter frozen SFT reference): **~4–6 min** on 3090/4090 (**~10–14 min** on 3060)
- Evaluation (`E1 n=64`, `E2 n=64`, `E3 n=48×2`, `flat n=32`): **~12–20 min** on 3090/4090 (**~25–35 min** on 3060)

---

## 3. Step-by-Step Commands

```bash
# 1. Generate MuJoCo-verified Hierarchical CoT SFT (Turn-1 + Turn-2 Repair) & DPO pairs
python scripts/generate_data.py --mode hierarchical --split train --n 260 --robot-config configs/robot_default.json --out data/out/train_A.labeled.jsonl
python scripts/generate_data.py --mode hierarchical --split train --n 260 --robot-config configs/robot_tight.json   --out data/out/train_B.labeled.jsonl

# 2. Stage-1 SFT (layout-ID validation split + best-val checkpointing)
python train/sft_qlora.py --config configs/sft_3060_A.json
python train/sft_qlora.py --config configs/sft_3060_B.json

# 3. Stage-2 DPO (initializes policy + frozen reference from Stage-1 SFT adapter at zero extra VRAM)
python train/dpo_qlora.py --config configs/dpo_3060_A.json
python train/dpo_qlora.py --config configs/dpo_3060_B.json

# 4. Evaluate Q1 (E1 test-ID vs. E2 test-OOD) & Q2 (E3 capability shift A vs. B)
python scripts/run_experiment.py configs/e1_id.json
python scripts/run_experiment.py configs/e2_ood.json --compare results/e1_cuda/metrics.json
python scripts/run_experiment.py configs/e3_shift.json

# 5. Summarize into Markdown/LaTeX tables (with 95% Wilson CIs & exact McNemar p-values)
python scripts/summarize_results.py \
  --e1 results/e1_cuda/metrics.json \
  --e2 results/e2_cuda/metrics.json \
  --e3 results/e3_cuda/shift.json \
  --out-dir results/report_cuda
```
