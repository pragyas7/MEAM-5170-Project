#!/usr/bin/env python3
"""Generate MuJoCo-verified CoT SFT and DPO training datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate import generate_dataset  # noqa: E402
from sim.config import load_robot_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Label layouts in MuJoCo for CoT SFT & DPO training")
    ap.add_argument("--split", default="train", choices=["train", "test_id", "test_ood"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--robot-config", default="configs/robot_default.json")
    ap.add_argument("--out", default="data/out/train_A.labeled.jsonl")
    ap.add_argument("--reveal-narrow", action="store_true")
    ap.add_argument("--symbolic-n", type=int, default=0, help="Extra Stage-0 symbolic+repair layouts (no MuJoCo)")
    ap.add_argument("--no-augment", action="store_true", help="Disable renamed-graph & repair SFT augmentations")
    ap.add_argument("--progress-every", type=int, default=20)
    args = ap.parse_args()

    robot = load_robot_config(args.robot_config)
    summary = generate_dataset(
        args.split,
        args.n,
        args.out,
        robot=robot,
        reveal_narrow=args.reveal_narrow,
        augment=not args.no_augment,
        symbolic_n=args.symbolic_n,
        progress_every=args.progress_every,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
