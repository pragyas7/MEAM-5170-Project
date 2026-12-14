#!/usr/bin/env python3
"""CUDA QLoRA / bf16 LoRA DPO trainer on MuJoCo-verified chosen/rejected CoT pairs.

Reads `*.dpo.jsonl` (`{"prompt": [...], "chosen": [...], "rejected": [...]}`) and runs
`trl.DPOTrainer`, initializing both the trainable policy (`default`) and frozen reference
policy (`reference`) from the Stage-1 SFT LoRA adapter (`init_adapter`) at zero extra VRAM.
- Automatically selects 4-bit NF4 QLoRA (<20 GB VRAM) or bf16 LoRA (>=20 GB VRAM) when
  `"load_in_4bit": "auto"`.
- Supports `--dry-run` on CPU/Mac to verify configs and dataset pairs.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"Empty DPO dataset: {path}")
    return rows


def _split_by_layout_id(rows: list[dict], *, val_frac: float = 0.10, seed: int = 0) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    if all("id" in r for r in rows) and len({r["id"] for r in rows}) >= 10:
        ids = sorted({r["id"] for r in rows})
        rng.shuffle(ids)
        n_val = max(4, int(round(len(ids) * val_frac)))
        val_ids = set(ids[:n_val])
        train_rows = [r for r in rows if r["id"] not in val_ids]
        val_rows = [r for r in rows if r["id"] in val_ids]
        rng.shuffle(train_rows)
        return train_rows, val_rows
    shuffled = list(rows)
    rng.shuffle(shuffled)
    n_val = max(4, int(round(len(shuffled) * val_frac)))
    return shuffled[n_val:], shuffled[:n_val]


def _resolve_4bit(cfg_val, torch_mod) -> bool:
    if isinstance(cfg_val, bool):
        return cfg_val
    if str(cfg_val).lower() == "auto":
        vram_gb = torch_mod.cuda.get_device_properties(0).total_memory / (1024**3)
        return vram_gb < 20.0
    return True


def _filter_kwargs(cls_or_fn, kwargs: dict) -> dict:
    sig = inspect.signature(cls_or_fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def main() -> None:
    ap = argparse.ArgumentParser(description="CUDA QLoRA/bf16 DPO trainer on MuJoCo preference pairs")
    ap.add_argument("--config", default="configs/dpo_3060_A.json")
    ap.add_argument("--data", default=None)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--load-in-4bit", choices=["auto", "true", "false"], default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    if args.data:
        cfg["data_path"] = args.data
    if args.init_adapter:
        cfg["init_adapter"] = args.init_adapter
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.load_in_4bit is not None:
        cfg["load_in_4bit"] = {"auto": "auto", "true": True, "false": False}[args.load_in_4bit]

    data_path = Path(cfg["data_path"])
    rows = _load_rows(data_path)
    print(
        f"DPO config={args.config} model={cfg['model']} init_adapter={cfg.get('init_adapter')} "
        f"pairs={len(rows)} beta={cfg.get('beta', 0.1)} max_steps={cfg.get('max_steps')} out={cfg['output_dir']}"
    )
    if args.dry_run:
        r0 = rows[0]
        print(
            f"Dry-run OK: rejected_reason={r0.get('rejected_reason')}, "
            f"chosen_len={len(r0['chosen'][0]['content'])}, rejected_len={len(r0['rejected'][0]['content'])}"
        )
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for train/dpo_qlora.py.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_4bit = _resolve_4bit(cfg.get("load_in_4bit", "auto"), torch)
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | mode={'4-bit NF4 QLoRA' if use_4bit else 'bf16 LoRA'} | bf16={use_bf16}")

    init_adapter = cfg.get("init_adapter")
    has_init = bool(init_adapter and Path(init_adapter).exists())
    tok_src = init_adapter if (has_init and (Path(init_adapter) / "tokenizer_config.json").exists()) else cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = None
    if use_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model_kwargs: dict = {"device_map": "auto"}
    if quant_cfg is not None:
        model_kwargs["quantization_config"] = quant_cfg
    else:
        model_kwargs["torch_dtype"] = compute_dtype

    base = AutoModelForCausalLM.from_pretrained(cfg["model"], **model_kwargs)
    if quant_cfg is not None:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base.config.use_cache = False

    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    dual_adapter = False
    if has_init:
        print(f"Initializing DPO policy + frozen reference from SFT adapter: {init_adapter}")
        model = PeftModel.from_pretrained(base, init_adapter, adapter_name="default", is_trainable=True)
        if "model_adapter_name" in dpo_params and "ref_adapter_name" in dpo_params:
            model.load_adapter(init_adapter, adapter_name="reference", is_trainable=False)
            model.set_adapter("default")
            dual_adapter = True
        peft_cfg = None
    else:
        model = base
        peft_cfg = LoraConfig(
            r=int(cfg.get("lora_r", 16)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            target_modules=cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
            bias="none",
            task_type="CAUSAL_LM",
        )

    # Render prompt/chosen/rejected strings via tokenizer chat template, splitting by layout id
    train_rows, val_rows = _split_by_layout_id(
        rows,
        val_frac=float(cfg.get("val_frac", 0.10)),
        seed=int(cfg.get("seed", 0)),
    )

    def _to_dataset(split_rows: list[dict]) -> Dataset:
        formatted = []
        for r in split_rows:
            p_txt = tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            c_txt = r["chosen"][0]["content"]
            rej_txt = r["rejected"][0]["content"]
            formatted.append({"prompt": p_txt, "chosen": c_txt, "rejected": rej_txt})
        return Dataset.from_list(formatted)

    train_ds = _to_dataset(train_rows)
    val_ds = _to_dataset(val_rows)

    max_steps = int(cfg.get("max_steps", 60))
    eval_steps = int(cfg.get("eval_steps", cfg.get("save_steps", max(20, max_steps // 2))))
    dpo_kwargs: dict = {
        "output_dir": cfg["output_dir"],
        "per_device_train_batch_size": int(cfg.get("batch_size", 1)),
        "per_device_eval_batch_size": int(cfg.get("batch_size", 1)),
        "gradient_accumulation_steps": int(cfg.get("grad_accum", 8)),
        "learning_rate": float(cfg.get("learning_rate", 5e-5)),
        "beta": float(cfg.get("beta", 0.1)),
        "max_steps": max_steps,
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.10)),
        "lr_scheduler_type": "cosine",
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "save_steps": eval_steps,
        "eval_steps": eval_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(cfg.get("max_grad_norm", 1.0)),
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": "paged_adamw_8bit" if quant_cfg else "adamw_torch",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_length": int(cfg.get("max_length", 1536)),
        "max_prompt_length": int(cfg.get("max_prompt_length", 1024)),
        "seed": int(cfg.get("seed", 0)),
        "report_to": "none",
    }
    if "eval_strategy" in dpo_params:
        dpo_kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in dpo_params:
        dpo_kwargs["evaluation_strategy"] = "steps"
    if cfg.get("rpo_alpha") is not None and "rpo_alpha" in dpo_params:
        dpo_kwargs["rpo_alpha"] = float(cfg["rpo_alpha"])
    if "use_logits_to_keep" in dpo_params:
        dpo_kwargs["use_logits_to_keep"] = bool(cfg.get("use_logits_to_keep", True))
    if "precompute_ref_log_probs" in dpo_params:
        dpo_kwargs["precompute_ref_log_probs"] = bool(cfg.get("precompute_ref_log_probs", False))
    if dual_adapter:
        dpo_kwargs["model_adapter_name"] = "default"
        dpo_kwargs["ref_adapter_name"] = "reference"

    dpo_args = DPOConfig(**_filter_kwargs(DPOConfig.__init__, dpo_kwargs))

    trainer_kwargs: dict = {
        "model": model,
        "ref_model": None,
        "args": dpo_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": peft_cfg,
    }
    tr_params = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in tr_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in tr_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**_filter_kwargs(DPOTrainer.__init__, trainer_kwargs))
    trainer.train()

    best_ckpt = getattr(trainer.state, "best_model_checkpoint", None)
    eval_metrics = None
    if best_ckpt and Path(best_ckpt).name == f"checkpoint-{max_steps}":
        for entry in reversed(trainer.state.log_history):
            if "eval_loss" in entry:
                eval_metrics = {k: v for k, v in entry.items() if k.startswith("eval_") or k == "epoch"}
                break
    if eval_metrics is None:
        eval_metrics = trainer.evaluate()
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # Remove the frozen reference adapter before saving so `out/` contains a standard top-level LoRA adapter
    if dual_adapter:
        trainer.model.set_adapter("default")
        trainer.model.delete_adapter("reference")
    trainer.model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "training_summary.json").write_text(
        json.dumps(
            {
                "config": args.config,
                "model": cfg["model"],
                "init_adapter": init_adapter,
                "dual_adapter_ref": dual_adapter,
                "gpu": gpu_name,
                "load_in_4bit": use_4bit,
                "train_pairs": len(train_rows),
                "val_pairs": len(val_rows),
                "max_steps": max_steps,
                "best_metric": getattr(trainer.state, "best_metric", None),
                "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
                "final_eval": eval_metrics,
            },
            indent=2,
        )
    )
    print(f"Saved DPO adapter to {out} (eval={eval_metrics})")


if __name__ == "__main__":
    main()
