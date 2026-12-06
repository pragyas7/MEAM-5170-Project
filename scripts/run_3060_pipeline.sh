#!/usr/bin/env bash
# End-to-end RTX 3060 (12 GB CUDA) training + evaluation pipeline (delegates to run_cuda_pipeline.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT/scripts/run_cuda_pipeline.sh" "$@"
