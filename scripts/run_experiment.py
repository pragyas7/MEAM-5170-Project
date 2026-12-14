#!/usr/bin/env python3
"""Run an E1 (test-ID), E2 (test-OOD), or E3 (capability shift) experiment from JSON config."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.plots import plot_id_ood  # noqa: E402
from eval.runner import load_spec, run_experiment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a configured PDDL + MuJoCo TAMP experiment")
    ap.add_argument("config", help="Path to experiment JSON (e.g. configs/e1_id.json)")
    ap.add_argument("--n", type=int, default=None, help="Override layout count")
    ap.add_argument("--planners", default=None, help="Comma-separated planner override")
    ap.add_argument("--provider", default=None, help="Override LLM provider (anthropic|openai|gemini|openrouter|mlx|hf)")
    ap.add_argument("--model", default=None, help="Override LLM model ID")
    ap.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL")
    ap.add_argument("--mode", choices=["hierarchical", "flat"], default=None, help="Override planner_mode")
    ap.add_argument("--K", type=int, default=None, help="Override max repair rounds")
    ap.add_argument("--seed", type=int, default=None, help="Override split base seed")
    ap.add_argument("--max-tokens", type=int, default=None, help="Override max completion tokens")
    ap.add_argument("--output-dir", default=None, help="Override output directory")
    ap.add_argument("--compare", default=None, help="Path to E1 metrics.json to emit Q1 id_ood.png")
    args = ap.parse_args()

    spec = load_spec(args.config)
    if args.n is not None:
        spec["n"] = args.n
    if args.planners:
        spec["planners"] = [p.strip() for p in args.planners.split(",") if p.strip()]
    if args.provider:
        spec["llm_provider"] = args.provider
    if args.model:
        spec["model"] = args.model
    if args.base_url:
        spec["base_url"] = args.base_url
    if args.mode:
        spec["planner_mode"] = args.mode
    if args.K is not None:
        spec["K"] = args.K
    if args.seed is not None:
        spec["seed"] = args.seed
    if args.max_tokens is not None:
        spec["max_tokens"] = args.max_tokens
    if args.output_dir:
        spec["output_dir"] = args.output_dir

    summary = run_experiment(spec)
    if args.compare and "planners" in summary:
        id_summary = json.loads(Path(args.compare).read_text())
        out_dir = Path(spec.get("output_dir", "results/exp"))
        plot_id_ood(id_summary, summary, out_dir / "id_ood.png")
        print(f"Wrote Q1 comparison plot: {out_dir / 'id_ood.png'}")


if __name__ == "__main__":
    main()
