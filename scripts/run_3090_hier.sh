#!/usr/bin/env bash
# Fast (~12-15 min) RTX 3090 (24 GB bf16) Hierarchical CoT SFT + DPO + E1/E2/E3 pipeline.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== 1. Generate compact MuJoCo-verified Hierarchical CoT datasets (~2.5 min CPU) ==="
python -c "
from pathlib import Path
from scripts.run_mac_suite import generate_hier_dataset
from sim.config import load_robot_config
if not Path('data/out/hier_train_A.sft.jsonl').exists():
    generate_hier_dataset(260, load_robot_config('configs/robot_default.json'), Path('data/out/hier_train_A'), tag='A')
if not Path('data/out/hier_train_B.sft.jsonl').exists():
    generate_hier_dataset(320, load_robot_config('configs/robot_tight.json'), Path('data/out/hier_train_B'), tag='B')
"

echo "=== 2. Stage-1 SFT (prompt-masked bf16 LoRA, ~2 min) ==="
python train/sft_qlora.py --config configs/sft_3090_hier_A.json

echo "=== 3. Stage-2 DPO (MuJoCo chosen vs PDDL-valid/physics-failed pairs, ~3 min) ==="
python train/dpo_qlora.py --config configs/dpo_3090_hier_A.json

echo "=== 4. Evaluate E1 & E2 on tuned_dpo vs tuned_A (~5 min) ==="
python -c "
import json
from pathlib import Path
from env.layout_generator import load_split
from eval.metrics import summarize
from planner.generate_plans import HuggingFaceClient
from planner.hierarchical import run_hier_llm
from sim.config import load_robot_config

rb = load_robot_config('configs/robot_default.json')
for name, split, n in [('E1-3090-DPO', 'test_id', 32), ('E2-3090-DPO', 'test_ood', 32)]:
    lays = load_split(split, n, robot=rb)
    out = {}
    for pname, apath in [('tuned_A_3090', 'runs/sft_3090_hier_A'), ('tuned_dpo_3090', 'runs/dpo_3090_hier_A')]:
        client = HuggingFaceClient('Qwen/Qwen2.5-3B-Instruct', adapter_path=apath, max_tokens=240, temperature=0.0, load_in_4bit=False)
        recs = []
        for i, lay in enumerate(lays):
            r = run_hier_llm(client, lay, K=1, fewshot=False)
            row = r.to_dict(); row.update({'index': i, 'id': lay.id, 'family': lay.family})
            recs.append(row)
            print(f'[{name}] {pname:15s} {i+1:2d}/{n} ok={r.success} pddl={r.pddl_valid} reason={r.failure_reason}', flush=True)
        out[pname] = summarize(recs, name=name, split=split, planner=pname)
        del client
    p = Path(f'results/{name.lower()}_metrics.json'); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(name, {k: round(v['success_rate'], 4) for k, v in out.items()})
"
