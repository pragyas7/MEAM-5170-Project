#!/usr/bin/env python3
"""4-bit NF4 QLoRA DPO trainer on MuJoCo-verified chosen/rejected CoT pairs (RTX 3060 12 GB ready).

Reads `*.dpo.jsonl` (`{"prompt": [...], "chosen": [...], "rejected": [...]}`) and runs
`trl.DPOTrainer`, optionally initializing from the Stage-1 SFT LoRA adapter (`init_adapter`).
"""
from __future__ import annotations

import argparse
import json
import os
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


def main() -> None:
    ap = argparse.ArgumentParser(description="4-bit QLoRA DPO trainer on MuJoCo preference pairs")
    ap.add_argument("--config", default="configs/dpo_3060_A.json")
    ap.add_argument("--data", default=None)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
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

    data_path = Path(cfg["data_path"])
    rows = _load_rows(data_path)
    print(
        f"DPO config={args.config} model={cfg['model']} init_adapter={cfg.get('init_adapter')} "
        f"pairs={len(rows)} beta={cfg.get('beta', 0.1)} out={cfg['output_dir']}"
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
    torch.backends.cuda.matmul.allow_tf32 = True

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    init_adapter = cfg.get("init_adapter")
    tokenizer = AutoTokenizer.from_pretrained(init_adapter if (init_adapter and Path(init_adapter).exists()) else cfg["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = None
    if cfg.get("load_in_4bit", True):
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"],
        quantization_config=quant_cfg,
        torch_dtype=None if quant_cfg else compute_dtype,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if quant_cfg is not None:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base.config.use_cache = False

    if init_adapter and Path(init_adapter).exists():
        print(f"Initializing DPO policy from SFT adapter: {init_adapter}")
        model = PeftModel.from_pretrained(base, init_adapter, is_trainable=True)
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

    # Render conversational prompt/chosen/rejected strings via tokenizer chat template for maximum TRL version compatibility
    formatted = []
    for r in rows:
        p_txt = tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        c_txt = r["chosen"][0]["content"]
        rej_txt = r["rejected"][0]["content"]
        formatted.append({"prompt": p_txt, "chosen": c_txt, "rejected": rej_txt})
    ds = Dataset.from_list(formatted).shuffle(seed=int(cfg.get("seed", 0)))

    dpo_args = DPOConfig(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=int(cfg.get("batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 8)),
        learning_rate=float(cfg.get("learning_rate", 5e-5)),
        beta=float(cfg.get("beta", 0.1)),
        max_steps=int(cfg.get("max_steps", 100)),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.08)),
        lr_scheduler_type="cosine",
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 50)),
        save_total_limit=2,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="paged_adamw_8bit" if quant_cfg else "adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=int(cfg.get("max_length", 4096)),
        max_prompt_length=int(cfg.get("max_prompt_length", 3072)),
        use_logits_to_keep=True,
        precompute_ref_log_probs=True,
        seed=int(cfg.get("seed", 0)),
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=ds,
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )
    trainer.train()
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"Saved DPO QLoRA adapter to {out}")


if __name__ == "__main__":
    main()
