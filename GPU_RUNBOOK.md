# GPU Training & Evaluation Runbook

Everything CPU-runnable (environment, trajectory optimizer, tests, training datasets `data/out/train_A.*` and `data/out/train_B.*`, classical baselines) is already prepared on the Mac. This runbook covers the remaining GPU phase on a single 24 GB CUDA GPU (e.g. L4, A10G, RTX 3090/4090, or A100).

## 1. Sync & Install on the GPU Machine

```bash
git clone <your-repo-url> Final_Proj && cd Final_Proj
# (or scp/rsync Final_Proj including data/out/train_A.* and data/out/train_B.*)
pip install -e '.[train]'
```

*(Make sure `data/out/train_A.sft.jsonl`, `data/out/train_A.dpo.jsonl`, and `data/out/train_B.sft.jsonl` are present—`data/out/` is gitignored if listed in `.gitignore`, so copy it with `scp`/`rsync` or upload to Colab/Drive.)*

## 2. One-Command Full Run

```bash
bash scripts/run_gpu_pipeline.sh
```

Estimated runtime on a 24 GB GPU (Qwen2.5-7B-Instruct, LoRA `r=16`, `bf16`, gradient checkpointing):
- `runs/sft_A` (400 steps): ~20–40 min
- `runs/sft_B` (400 steps): ~20–40 min
- `runs/dpo_A` (200 steps): ~15–30 min
- `E1` + `E2` + `E3` evaluation: ~25–45 min

## 3. Or Run Step-by-Step

```bash
# Train adapters
python train/sft_lora.py --config configs/sft_lora.json        # -> runs/sft_A
python train/sft_lora.py --config configs/sft_lora_B.json      # -> runs/sft_B
python train/dpo_lora.py --config configs/dpo_lora.json        # -> runs/dpo_A

# Evaluate Q1 (ID vs OOD)
python scripts/run_experiment.py configs/e1_test_id.json
python scripts/run_experiment.py configs/e2_test_ood.json --compare results/e1/metrics.json

# Evaluate Q2 (optimizer capability shift: Config A vs Config B)
python scripts/run_experiment.py configs/e3_shift.json
```

## 4. Outputs to Copy Back for Report / Poster

- `results/e1/{metrics.json,records.jsonl,success.png,failures.png}`
- `results/e2/{metrics.json,records.jsonl,success.png,failures.png,id_ood.png}`
- `results/e3/{shift.json,shift.png,A/*,B/*}`
