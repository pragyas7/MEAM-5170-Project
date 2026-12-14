#!/usr/bin/env bash
# End-to-end CUDA training (Hierarchical CoT SFT + DPO) & evaluation pipeline.
# Auto-adapts precision to GPU VRAM:
#   - <20 GB VRAM (RTX 3060 12 GB, T4 16 GB): 4-bit NF4 QLoRA
#   - >=20 GB VRAM (RTX 3090/4090 24 GB, L4/A10/A100/H100): pure bf16 LoRA
#
# Usage:
#   bash scripts/run_cuda_pipeline.sh          # Full paper-grade run (E1/E2 n=64, E3 n=48x2)
#   bash scripts/run_cuda_pipeline.sh --quick  # ~4 min smoke test (n=8, short training)
set -euo pipefail

export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
fi

QUICK=0
FORCE_DATA=0
SKIP_SFT=0
for arg in "$@"; do
  case "$arg" in
    --quick) QUICK=1 ;;
    --regen-data) FORCE_DATA=1 ;;
    --skip-sft) SKIP_SFT=1 ;;
    -h|--help)
      echo "Usage: bash scripts/run_cuda_pipeline.sh [--quick] [--regen-data] [--skip-sft]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

echo "=== 1. Verify CUDA GPU & Python dependencies ($PYTHON) ==="
"$PYTHON" - <<'PY'
import sys
missing = []
for pkg in ["torch", "mujoco", "transformers", "peft", "trl", "datasets", "accelerate"]:
    try:
        __import__(pkg)
    except ImportError:
        missing.append(pkg)
if missing:
    print(f"Missing packages: {missing}", file=sys.stderr)
    print("Install with: pip install -e '.[cuda,dev]'", file=sys.stderr)
    sys.exit(1)

import torch, mujoco, transformers, peft, trl
assert torch.cuda.is_available(), "CUDA GPU not detected by PyTorch!"
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
mode = "4-bit NF4 QLoRA" if vram < 20.0 else "bf16 LoRA"
if vram < 20.0:
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        print("bitsandbytes is required on <20 GB GPUs: pip install bitsandbytes", file=sys.stderr)
        sys.exit(1)
print(
    f"GPU: {torch.cuda.get_device_name(0)} ({vram:.1f} GB -> {mode}) | "
    f"torch={torch.__version__} transformers={transformers.__version__} "
    f"peft={peft.__version__} trl={trl.__version__} mujoco={mujoco.__version__}"
)
PY

if [ "$QUICK" -eq 1 ]; then
  N_TRAIN=32
  SFT_A_STEPS=10
  SFT_B_STEPS=10
  DPO_STEPS=8
  N_E1=8
  N_E2=8
  N_E3=8
  N_FLAT=8
  OUT_SUFFIX="_quick"
  echo ">>> Running in --quick smoke-test mode <<<"
else
  N_TRAIN="${N_TRAIN:-400}"
  SFT_A_STEPS="${SFT_A_STEPS:-160}"
  SFT_B_STEPS="${SFT_B_STEPS:-160}"
  DPO_STEPS="${DPO_STEPS:-40}"
  N_E1="${N_E1:-64}"
  N_E2="${N_E2:-64}"
  N_E3="${N_E3:-48}"
  N_FLAT="${N_FLAT:-32}"
  OUT_SUFFIX=""
fi

echo "=== 2. Generate MuJoCo-verified Hierarchical SFT + DPO datasets ==="
if [ "$FORCE_DATA" -eq 1 ] || [ ! -f data/out/train_A.sft.jsonl ] || [ ! -f data/out/train_A.dpo.jsonl ]; then
  "$PYTHON" scripts/generate_data.py --mode hierarchical --split train --n "$N_TRAIN" \
    --robot-config configs/robot_default.json --out data/out/train_A.labeled.jsonl
fi
if [ "$FORCE_DATA" -eq 1 ] || [ ! -f data/out/train_B.sft.jsonl ] || [ ! -f data/out/train_B.dpo.jsonl ]; then
  "$PYTHON" scripts/generate_data.py --mode hierarchical --split train --n "$N_TRAIN" \
    --robot-config configs/robot_tight.json --out data/out/train_B.labeled.jsonl
fi

echo "=== 3. Stage-1 SFT: Config A (runs/sft_3060_A) & Config B (runs/sft_3060_B) ==="
if [ "$SKIP_SFT" -eq 1 ]; then
  echo ">>> Skipping Stage-1 SFT (--skip-sft); using existing runs/sft_3060_A and runs/sft_3060_B <<<"
else
  "$PYTHON" train/sft_qlora.py --config configs/sft_3060_A.json --max-steps "$SFT_A_STEPS"
  "$PYTHON" train/sft_qlora.py --config configs/sft_3060_B.json --max-steps "$SFT_B_STEPS"
fi

echo "=== 4. Stage-2 DPO: Config A (runs/dpo_3060_A) & Config B (runs/dpo_3060_B) ==="
"$PYTHON" train/dpo_qlora.py --config configs/dpo_3060_A.json --max-steps "$DPO_STEPS"
"$PYTHON" train/dpo_qlora.py --config configs/dpo_3060_B.json --max-steps "$DPO_STEPS"

E1_DIR="results/e1_cuda${OUT_SUFFIX}"
E2_DIR="results/e2_cuda${OUT_SUFFIX}"
E3_DIR="results/e3_cuda${OUT_SUFFIX}"
FLAT_DIR="results/e1_flat_cuda${OUT_SUFFIX}"
REP_DIR="results/report_cuda${OUT_SUFFIX}"

echo "=== 5. Run Flat-PDDL Ablation, E1 (ID), E2 (OOD), and E3 (Capability Shift) ==="
"$PYTHON" scripts/run_experiment.py configs/e1_id.json --mode flat --planners llm --n "$N_FLAT" --max-tokens 600 --output-dir "$FLAT_DIR"
"$PYTHON" scripts/run_experiment.py configs/e1_id.json --n "$N_E1" --output-dir "$E1_DIR"
"$PYTHON" scripts/run_experiment.py configs/e2_ood.json --n "$N_E2" --output-dir "$E2_DIR" --compare "${E1_DIR}/metrics.json"
"$PYTHON" scripts/run_experiment.py configs/e3_shift.json --n "$N_E3" --output-dir "$E3_DIR"

echo "=== 6. Build Summary Tables (95% Wilson CIs + Exact McNemar Tests) & Overview Figures ==="
"$PYTHON" scripts/summarize_results.py \
  --e1 "${E1_DIR}/metrics.json" \
  --e2 "${E2_DIR}/metrics.json" \
  --e3 "${E3_DIR}/shift.json" \
  --out-dir "$REP_DIR"
cat "${REP_DIR}/tables.md"

echo "=== 7. Render 3D MuJoCo Demos (headless EGL/OSMesa on Linux) ==="
if [ "$(uname)" = "Linux" ] && [ -z "${DISPLAY:-}" ]; then
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi
"$PYTHON" scripts/render_demo.py --out-dir results/demos || echo "Note: 3D demo render skipped (set MUJOCO_GL=osmesa if headless EGL is unavailable)."

echo "=== DONE! CUDA SFT+DPO results & tables saved in ${REP_DIR}/ ==="
