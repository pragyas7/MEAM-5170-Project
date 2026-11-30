"""Local Apple Silicon (Metal) QLoRA SFT via mlx-lm.

Reads the exact `.sft.jsonl` files written by `scripts/generate_data.py`,
splits them into MLX's `{train,valid}.jsonl` format, and runs `mlx_lm lora`
with `--mask-prompt` so loss is computed only on the assistant's JSON plan.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path


def prepare_mlx_split(sft_jsonl: Path, work_dir: Path, *, val_frac: float = 0.05, seed: int = 0) -> tuple[int, int]:
    rows = []
    with sft_jsonl.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "messages" in rec:
                rows.append({"messages": rec["messages"]})
            else:
                rows.append(
                    {
                        "messages": [
                            {"role": "user", "content": rec["prompt"]},
                            {"role": "assistant", "content": rec["completion"]},
                        ]
                    }
                )
    if not rows:
        raise SystemExit(f"Empty SFT file: {sft_jsonl}")
    rng = random.Random(seed)
    rng.shuffle(rows)
    n_val = max(4, int(round(len(rows) * val_frac)))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / "train.jsonl").open("w") as handle:
        for row in train_rows:
            handle.write(json.dumps(row) + "\n")
    with (work_dir / "valid.jsonl").open("w") as handle:
        for row in val_rows:
            handle.write(json.dumps(row) + "\n")
    return len(train_rows), len(val_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apple Silicon MLX QLoRA SFT for the TAMP planner")
    parser.add_argument("--config", default="configs/sft_mlx_A.json")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    if args.data:
        cfg["data_path"] = args.data
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.iters is not None:
        cfg["iters"] = args.iters

    data_path = Path(cfg["data_path"])
    work_dir = Path(cfg.get("work_dir", f"data/out/mlx_{Path(cfg['output_dir']).name}"))
    n_train, n_val = prepare_mlx_split(data_path, work_dir, seed=int(cfg.get("seed", 0)))
    print(f"Prepared MLX split in {work_dir}: train={n_train}, valid={n_val}")

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        cfg["model"],
        "--train",
        "--data",
        str(work_dir),
        "--fine-tune-type",
        "lora",
        "--mask-prompt",
        "--num-layers",
        str(int(cfg.get("num_layers", 16))),
        "--batch-size",
        str(int(cfg.get("batch_size", 1))),
        "--grad-accumulation-steps",
        str(int(cfg.get("grad_accum", 4))),
        "--iters",
        str(int(cfg.get("iters", 250))),
        "--learning-rate",
        str(float(cfg.get("learning_rate", 1e-4))),
        "--max-seq-length",
        str(int(cfg.get("max_length", 1536))),
        "--adapter-path",
        str(cfg["output_dir"]),
        "--steps-per-report",
        str(int(cfg.get("steps_per_report", 25))),
        "--steps-per-eval",
        str(int(cfg.get("steps_per_eval", 100))),
        "--save-every",
        str(int(cfg.get("save_every", 125))),
        "--val-batches",
        str(int(cfg.get("val_batches", 10))),
        "--seed",
        str(int(cfg.get("seed", 0))),
    ]
    if cfg.get("grad_checkpoint", True):
        cmd.append("--grad-checkpoint")
    print("Command:", " ".join(cmd))
    if args.dry_run:
        print("dry-run ok")
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
