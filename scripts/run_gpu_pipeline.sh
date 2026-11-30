#!/usr/bin/env bash
# Full GPU training + evaluation pipeline for a 24 GB CUDA machine (Colab / RunPod / cluster).
# Assumes datasets data/out/train_A.{sft,dpo}.jsonl and data/out/train_B.sft.jsonl already exist.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== 1. Check CUDA and dependencies ==="
python -c "import torch, transformers, peft, trl; assert torch.cuda.is_available(), 'CUDA required'; print('GPU:', torch.cuda.get_device_name(0))"

echo "=== 2. Fine-tune SFT on Config A (runs/sft_A) ==="
python train/sft_lora.py --config configs/sft_lora.json

echo "=== 3. Fine-tune SFT on Config B (runs/sft_B) ==="
python train/sft_lora.py --config configs/sft_lora_B.json

echo "=== 4. Fine-tune DPO on Config A (runs/dpo_A) ==="
python train/dpo_lora.py --config configs/dpo_lora.json

echo "=== 5. Run E1 (test-ID) ==="
python scripts/run_experiment.py configs/e1_test_id.json

echo "=== 6. Run E2 (test-OOD) + Q1 ID-vs-OOD plot ==="
python scripts/run_experiment.py configs/e2_test_ood.json --compare results/e1/metrics.json

echo "=== 7. Run E3 (optimizer capability shift A vs B) + Q2 shift plot ==="
python scripts/run_experiment.py configs/e3_shift.json

echo "=== Done! Copy results/ back to your laptop for the report and poster. ==="
