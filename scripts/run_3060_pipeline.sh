#!/usr/bin/env bash
# End-to-end RTX 3060 (12 GB CUDA) training + evaluation pipeline for PDDL + MuJoCo TAMP.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="${PYTHON_BIN:-python}"
fi

echo "=== 1. Verify CUDA GPU & dependencies ==="
"$PY" -c "import torch, mujoco, transformers, peft, trl, bitsandbytes; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0), 'MuJoCo:', mujoco.__version__)"

echo "=== 2. Generate MuJoCo-verified + Stage-0 Symbolic + Repair CoT datasets ==="
if [ ! -f data/out/train_A.sft.jsonl ]; then
  "$PY" scripts/generate_data.py --split train --n 180 --symbolic-n 240 --robot-config configs/robot_default.json --out data/out/train_A.labeled.jsonl
fi
if [ ! -f data/out/train_B.sft.jsonl ]; then
  "$PY" scripts/generate_data.py --split train --n 180 --symbolic-n 120 --robot-config configs/robot_tight.json --out data/out/train_B.labeled.jsonl
fi

echo "=== 3. Stage-1 4-bit QLoRA CoT SFT on Config A (runs/sft_3060_A) ==="
"$PY" train/sft_qlora.py --config configs/sft_3060_A.json

echo "=== 4. Stage-1 4-bit QLoRA CoT SFT on Config B (runs/sft_3060_B) ==="
"$PY" train/sft_qlora.py --config configs/sft_3060_B.json

echo "=== 5. Stage-2 4-bit QLoRA DPO on Config A MuJoCo pairs (runs/dpo_3060_A) ==="
"$PY" train/dpo_qlora.py --config configs/dpo_3060_A.json

echo "=== 6. Run E1 (test-ID), E2 (test-OOD, Q1), and E3 (Capability Shift, Q2) ==="
"$PY" scripts/run_experiment.py configs/e1_id.json
"$PY" scripts/run_experiment.py configs/e2_ood.json --compare results/e1/metrics.json
"$PY" scripts/run_experiment.py configs/e3_shift.json

echo "=== 7. Build summary tables, overview figures, and 3D MuJoCo demos ==="
"$PY" scripts/summarize_results.py --e1 results/e1/metrics.json --e2 results/e2/metrics.json --e3 results/e3/shift.json --out-dir results/report
if [ "$(uname)" = "Linux" ] && [ -z "${DISPLAY:-}" ]; then
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi
"$PY" scripts/render_demo.py --out-dir results/demos

echo "=== Done! All results, figures, and 3D MuJoCo demos are in results/ ==="
