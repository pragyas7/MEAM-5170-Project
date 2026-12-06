#!/usr/bin/env python3
"""Local Apple Silicon (Metal) QLoRA CoT SFT trainer via mlx-lm."""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path


def prepare_mlx_split(sft_jsonl: Path, work_dir: Path, *, val_frac: float = 0.08, seed: int = 0) -> tuple[int, int]:
    raw_rows = []
    with sft_jsonl.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_rows.append(json.loads(line))
    if not raw_rows:
        raise SystemExit(f"Empty SFT file: {sft_jsonl}")
    rng = random.Random(seed)
    # Split by layout `id` when present so duplicated Turn-1 rows never leak into valid.jsonl
    if all("id" in r for r in raw_rows):
        ids = sorted({r["id"] for r in raw_rows})
        rng.shuffle(ids)
        n_val_ids = max(4, int(round(len(ids) * val_frac)))
        val_ids = set(ids[:n_val_ids])
        train_rows = [{"messages": r["messages"]} for r in raw_rows if r["id"] not in val_ids]
        val_rows = [{"messages": r["messages"]} for r in raw_rows if r["id"] in val_ids]
        rng.shuffle(train_rows)
    else:
        rows = [{"messages": r["messages"]} for r in raw_rows]
        rng.shuffle(rows)
        n_val = max(4, int(round(len(rows) * val_frac)))
        val_rows = rows[:n_val]
        train_rows = rows[n_val:]
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / "train.jsonl").open("w") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with (work_dir / "valid.jsonl").open("w") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")
    return len(train_rows), len(val_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Apple Silicon MLX QLoRA CoT SFT trainer")
    ap.add_argument("--config", default="configs/sft_mlx_A.json")
    ap.add_argument("--data", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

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
        str(int(cfg.get("max_length", 2560))),
        "--adapter-path",
        str(cfg["output_dir"]),
        "--steps-per-report",
        str(int(cfg.get("steps_per_report", 25))),
        "--steps-per-eval",
        str(int(cfg.get("steps_per_eval", 125))),
        "--save-every",
        str(int(cfg.get("save_every", 125))),
        "--val-batches",
        str(int(cfg.get("val_batches", 8))),
        "--seed",
        str(int(cfg.get("seed", 0))),
    ]
    if cfg.get("grad_checkpoint", True):
        cmd.append("--grad-checkpoint")
    print("Command:", " ".join(cmd))
    if args.dry_run:
        print("Dry-run OK")
        return

    # Stream output live while tracking validation losses at each saved checkpoint
    val_by_iter: dict[int, float] = {}
    saved_by_iter: dict[int, str] = {}
    re_ansi = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
    re_val = re.compile(r"^\s*(\d+)\s+val\s+([0-9.]+)")
    re_save = re.compile(r"save\s+(\S+\.safetensors)")
    re_iter_ckpt = re.compile(r"(\d+)_adapters\.safetensors$")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        clean = re_ansi.sub("", line)
        m_val = re_val.search(clean)
        if m_val:
            val_by_iter[int(m_val.group(1))] = float(m_val.group(2))
        m_save = re_save.search(clean)
        if m_save:
            fname = Path(m_save.group(1)).name
            m_it = re_iter_ckpt.search(fname)
            if m_it:
                saved_by_iter[int(m_it.group(1))] = fname
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

    # Automatically promote the saved checkpoint with the lowest validation loss
    out_dir = Path(cfg["output_dir"])
    scored = [(val_by_iter[it], it, fname) for it, fname in saved_by_iter.items() if it in val_by_iter]
    summary = {"val_by_iter": val_by_iter, "saved_by_iter": saved_by_iter}
    if scored:
        scored.sort(key=lambda x: x[0])
        best_val, best_it, best_fname = scored[0]
        src_ckpt = out_dir / best_fname
        dst_ckpt = out_dir / "adapters.safetensors"
        if src_ckpt.exists():
            shutil.copy2(src_ckpt, dst_ckpt)
            print(f"Selected best checkpoint: iter={best_it} (val_loss={best_val:.4f}) -> {dst_ckpt}", flush=True)
            summary["best_iter"] = best_it
            summary["best_val_loss"] = best_val
            summary["best_checkpoint"] = best_fname
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
