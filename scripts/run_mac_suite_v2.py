#!/usr/bin/env python3
"""Upgraded v2 M2 Mac suite: Multi-Turn MuJoCo Repair SFT + Pushable Config B + Search Oracle.

Saves all outputs to `data/out/v2_*`, `runs/mlx_v2_*`, and `results/*_v2` / `results/report_v2/`
so existing `results/report_hier/` remains completely untouched as a fallback.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from env.layout_generator import load_split, with_robot  # noqa: E402
from env.models import Layout, RobotSpec  # noqa: E402
from eval.metrics import summarize  # noqa: E402
from eval.plots import plot_failures, plot_id_ood, plot_planner_bars, plot_shift  # noqa: E402
from planner.generate_plans import MLXClient  # noqa: E402
from planner.hierarchical import (  # noqa: E402
    build_hier_messages,
    candidate_macro_plans,
    macro_plan_to_cot,
    repair_plan_to_cot,
    run_hier_llm,
    verify_macro_plan,
)
from planner.symbolic import naive_plan  # noqa: E402
from sim.config import SimConfig, load_robot_config  # noqa: E402
from sim.verifier import RolloutResult, verify_plan_mujoco  # noqa: E402

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"

REPAIR_PRIORITY = {
    "grasp_too_heavy": 0,
    "wall_collision": 1,
    "doorway_collision": 2,
    "box_collision": 3,
    "fragile_damage": 4,
    "slip_drift": 5,
    "push_force_exceeded": 6,
    "infeasible_dynamics": 7,
    "arm_collision": 8,
}


def generate_v2_dataset(
    n: int,
    robot: RobotSpec,
    out_prefix: Path,
    *,
    tag: str,
    max_repairs_per_layout: int = 2,
) -> dict:
    """Generate Turn-1 optimal + Turn-2 MuJoCo-feedback repair CoT trajectories."""
    t0 = time.perf_counter()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    sft_path = out_prefix.with_suffix(".sft.jsonl")
    layouts = load_split("train", n, robot=robot)
    sim_cfg = SimConfig()

    n_feas = 0
    n_turn1 = 0
    n_turn2 = 0
    mode_counts: Counter[str] = Counter()
    repair_reasons: Counter[str] = Counter()

    with sft_path.open("w") as f_sft:
        for idx, lay in enumerate(layouts):
            sys_p, user_msgs = build_hier_messages(lay, fewshot=False)
            prompt_msgs = [{"role": "system", "content": sys_p}, *user_msgs]

            feas: list[tuple[float, str, list[list[str]]]] = []
            rejs: list[tuple[str, list[list[str]], RolloutResult]] = []
            for ctag, mp in candidate_macro_plans(lay):
                res = verify_macro_plan(lay, mp, sim_cfg)
                if res.success:
                    feas.append((res.total_cost, ctag, mp))
                elif res.pddl_valid and res.failure_reason:
                    rejs.append((ctag, mp, res))

            if feas:
                n_feas += 1
                feas.sort(key=lambda x: x[0])
                best_cost, best_tag, best_mp = feas[0]
                for sk in best_mp:
                    mode_counts[sk[0]] += 1
                chosen_cot = macro_plan_to_cot(lay, best_mp, cost=best_cost)
                # Turn-1 optimal example
                f_sft.write(
                    json.dumps(
                        {
                            "id": lay.id,
                            "family": lay.family,
                            "turn": 1,
                            "tag": best_tag,
                            "cost": round(best_cost, 3),
                            "messages": [*prompt_msgs, {"role": "assistant", "content": chosen_cot}],
                        }
                    )
                    + "\n"
                )
                n_turn1 += 1

                # Turn-2 MuJoCo-feedback repair examples (prioritize diverse physics failure modes)
                rejs.sort(key=lambda x: REPAIR_PRIORITY.get(x[2].failure_reason or "", 99))
                used_reasons: set[str] = set()
                added = 0
                for rtag, bad_mp, bad_res in rejs:
                    if added >= max_repairs_per_layout:
                        break
                    if bad_mp == best_mp:
                        continue
                    reason = bad_res.failure_reason or "physics_fail"
                    if reason in used_reasons:
                        continue
                    used_reasons.add(reason)
                    bad_cot = macro_plan_to_cot(lay, bad_mp)
                    sys_r, repair_msgs = build_hier_messages(
                        lay,
                        history=[{"response": bad_cot, "feedback": bad_res.feedback_text()}],
                        fewshot=False,
                    )
                    fix_cot = repair_plan_to_cot(lay, reason, best_mp, cost=best_cost)
                    f_sft.write(
                        json.dumps(
                            {
                                "id": lay.id,
                                "family": lay.family,
                                "turn": 2,
                                "failed_reason": reason,
                                "tag": f"{rtag}->{best_tag}",
                                "cost": round(best_cost, 3),
                                "messages": [
                                    {"role": "system", "content": sys_r},
                                    *repair_msgs,
                                    {"role": "assistant", "content": fix_cot},
                                ],
                            }
                        )
                        + "\n"
                    )
                    repair_reasons[reason] += 1
                    n_turn2 += 1
                    added += 1

            if (idx + 1) % 60 == 0 or idx + 1 == len(layouts):
                print(
                    f"[v2-data:{tag}] {idx + 1}/{len(layouts)} feas={n_feas} "
                    f"turn1={n_turn1} turn2={n_turn2} modes={dict(mode_counts)} "
                    f"repairs={dict(repair_reasons)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    summary = {
        "tag": tag,
        "layouts": len(layouts),
        "feasible": n_feas,
        "turn1_examples": n_turn1,
        "turn2_repair_examples": n_turn2,
        "total_sft": n_turn1 + n_turn2,
        "mode_counts": dict(mode_counts),
        "repair_reasons": dict(repair_reasons),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }
    out_prefix.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def train_mlx_adapter(sft_jsonl: Path, work_dir: Path, adapter_dir: Path, *, iters: int = 200) -> None:
    rows = [json.loads(l) for l in sft_jsonl.read_text().splitlines() if l.strip()]
    rng = random.Random(0)
    rng.shuffle(rows)
    n_val = max(8, int(round(len(rows) * 0.08)))
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / "valid.jsonl").open("w") as f:
        for r in rows[:n_val]:
            f.write(json.dumps({"messages": r["messages"]}) + "\n")
    with (work_dir / "train.jsonl").open("w") as f:
        for r in rows[n_val:]:
            f.write(json.dumps({"messages": r["messages"]}) + "\n")

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        MODEL,
        "--train",
        "--data",
        str(work_dir),
        "--fine-tune-type",
        "lora",
        "--mask-prompt",
        "--num-layers",
        "16",
        "--batch-size",
        "1",
        "--grad-accumulation-steps",
        "4",
        "--iters",
        str(iters),
        "--learning-rate",
        "1e-4",
        "--max-seq-length",
        "1536",
        "--adapter-path",
        str(adapter_dir),
        "--steps-per-report",
        "25",
        "--steps-per-eval",
        "100",
        "--save-every",
        "100",
        "--val-batches",
        "8",
        "--grad-checkpoint",
        "--seed",
        "0",
    ]
    print(f"Training MLX adapter: {adapter_dir} ({len(rows) - n_val} train / {n_val} val, {iters} iters)", flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})


def _release(client) -> None:
    if client is None:
        return
    del client
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def eval_split(
    name: str,
    split: str,
    layouts: list[Layout],
    robot: RobotSpec,
    planners: list[str],
    adapters: dict[str, str],
    out_dir: Path,
    *,
    K: int = 3,
    config_name: str | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sim_cfg = SimConfig()
    by_planner: dict[str, list[dict]] = {}
    base_client = None
    active_adapter = None
    active_client = None

    try:
        for pname in planners:
            client = None
            if pname.startswith("llm"):
                if base_client is None:
                    base_client = MLXClient(MODEL, max_tokens=260, temperature=0.0)
                client = base_client
            elif pname.startswith("tuned"):
                base_key = pname[: -len("_repair")] if pname.endswith("_repair") else pname
                apath = adapters[base_key]
                if apath != active_adapter:
                    _release(base_client)
                    base_client = None
                    _release(active_client)
                    active_client = MLXClient(MODEL, adapter_path=apath, max_tokens=260, temperature=0.0)
                    active_adapter = apath
                client = active_client

            recs: list[dict] = []
            for idx, lay in enumerate(layouts):
                t0 = time.perf_counter()
                if pname == "naive":
                    res = verify_plan_mujoco(lay, naive_plan(lay), sim_cfg)
                    res.wall_time = time.perf_counter() - t0
                elif pname == "oracle":
                    best: RolloutResult | None = None
                    first_valid: RolloutResult | None = None
                    first: RolloutResult | None = None
                    tot_calls = 0
                    for ci, (ctag, mp) in enumerate(candidate_macro_plans(lay)):
                        if ctag.startswith("naive_noclear"):
                            continue
                        r = verify_macro_plan(lay, mp, sim_cfg)
                        tot_calls += r.sim_calls
                        if first is None:
                            first = r
                        if r.pddl_valid and first_valid is None:
                            first_valid = r
                        if r.success and (best is None or r.total_cost < best.total_cost):
                            best = r
                            best.attempts = ci + 1
                    res = best or first_valid or first
                    assert res is not None
                    res.sim_calls = tot_calls
                    res.wall_time = time.perf_counter() - t0
                elif pname == "llm":
                    res = run_hier_llm(client, lay, K=1, fewshot=True, sim_cfg=sim_cfg)
                elif pname == "llm_repair":
                    res = run_hier_llm(client, lay, K=K, fewshot=True, sim_cfg=sim_cfg)
                elif pname.startswith("tuned"):
                    rounds = K if pname.endswith("_repair") else 1
                    res = run_hier_llm(client, lay, K=rounds, fewshot=False, sim_cfg=sim_cfg)
                else:
                    raise ValueError(pname)

                row = res.to_dict()
                row["index"] = idx
                row["id"] = lay.id
                row["family"] = lay.family
                row["topology"] = lay.topology
                row["n_rooms"] = lay.n_rooms
                recs.append(row)
                has_push = any(a[0] == "push" for a in (res.plan or []))
                print(
                    f"[{name}] {pname:14s} {idx + 1:2d}/{len(layouts)} {lay.id:24s} "
                    f"ok={str(res.success):5s} pddl={str(res.pddl_valid):5s} "
                    f"push={int(has_push)} reason={res.failure_reason} att={res.attempts}",
                    flush=True,
                )
            by_planner[pname] = recs
    finally:
        _release(active_client)
        _release(base_client)

    summary = {
        "name": name,
        "split": split,
        "n": len(layouts),
        "config_name": config_name,
        "robot": robot.model_dump(),
        "llm_configured": True,
        "skipped_planners": [],
        "planners": {p: summarize(r, name=name, split=split, planner=p) for p, r in by_planner.items()},
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "records.jsonl").open("w") as f:
        for p, recs in by_planner.items():
            for row in recs:
                f.write(json.dumps({"planner": p, **row}) + "\n")
    plot_planner_bars(summary, out_dir / "success.png")
    plot_failures(summary, out_dir / "failures.png")
    push_summary = {
        p: sum(1 for r in recs if any(a[0] == "push" for a in (r.get("plan") or [])))
        for p, recs in by_planner.items()
    }
    print(
        f"=== {name} Summary ===",
        json.dumps(
            {k: {"succ": round(v["success_rate"], 4), "push_plans": push_summary[k]} for k, v in summary["planners"].items()},
            indent=2,
        ),
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Upgraded v2 M2 Mac Multi-Turn Repair SFT + 3D MuJoCo suite")
    ap.add_argument("--n-train-a", type=int, default=260)
    ap.add_argument("--n-train-b", type=int, default=300)
    ap.add_argument("--iters-a", type=int, default=200)
    ap.add_argument("--iters-b", type=int, default=200)
    ap.add_argument("--n-e1", type=int, default=32)
    ap.add_argument("--n-e2", type=int, default=32)
    ap.add_argument("--n-e3", type=int, default=24)
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    rb_A = load_robot_config("configs/robot_default.json")
    rb_B = load_robot_config("configs/robot_tight.json")
    sft_A = Path("data/out/v2_train_A.sft.jsonl")
    sft_B = Path("data/out/v2_train_B.sft.jsonl")

    if not args.skip_data:
        print("=== STEP 1: Generate Multi-Turn MuJoCo-Verified Repair Datasets (A & B) ===", flush=True)
        generate_v2_dataset(args.n_train_a, rb_A, Path("data/out/v2_train_A"), tag="A")
        generate_v2_dataset(args.n_train_b, rb_B, Path("data/out/v2_train_B"), tag="B")

    if not args.skip_train:
        print("=== STEP 2: Train Multi-Turn MLX QLoRA Adapters (v2_A & v2_B) ===", flush=True)
        train_mlx_adapter(sft_A, Path("data/out/mlx_v2_A"), Path("runs/mlx_v2_A"), iters=args.iters_a)
        train_mlx_adapter(sft_B, Path("data/out/mlx_v2_B"), Path("runs/mlx_v2_B"), iters=args.iters_b)

    adapters = {"tuned_A": "runs/mlx_v2_A", "tuned_B": "runs/mlx_v2_B"}

    print("=== STEP 3: Evaluate E1 (test-ID) ===", flush=True)
    e1_lays = load_split("test_id", args.n_e1, robot=rb_A)
    e1 = eval_split(
        "E1-v2-MuJoCo",
        "test_id",
        e1_lays,
        rb_A,
        ["naive", "oracle", "llm", "llm_repair", "tuned_A", "tuned_A_repair"],
        adapters,
        Path("results/e1_v2"),
    )

    print("=== STEP 4: Evaluate E2 (test-OOD, Q1) ===", flush=True)
    e2_lays = load_split("test_ood", args.n_e2, robot=rb_A)
    e2 = eval_split(
        "E2-v2-MuJoCo",
        "test_ood",
        e2_lays,
        rb_A,
        ["naive", "oracle", "llm", "llm_repair", "tuned_A", "tuned_A_repair"],
        adapters,
        Path("results/e2_v2"),
    )
    plot_id_ood(e1, e2, Path("results/e2_v2/id_ood.png"))

    print("=== STEP 5: Evaluate E3 (Capability Shift Config A vs B via with_robot, Q2) ===", flush=True)
    e3_base = load_split("test_id", args.n_e3, robot=rb_A)
    e3_planners = ["naive", "oracle", "llm", "tuned_A", "tuned_A_repair", "tuned_B", "tuned_B_repair"]
    e3_A = eval_split("E3-v2-A", "test_id", e3_base, rb_A, e3_planners, adapters, Path("results/e3_v2/A"), config_name="A")
    e3_B_lays = [with_robot(l, rb_B) for l in e3_base]
    e3_B = eval_split("E3-v2-B", "test_id", e3_B_lays, rb_B, e3_planners, adapters, Path("results/e3_v2/B"), config_name="B")
    shift = {"name": "E3-v2-MuJoCo", "runs": [{"config": "A", "metrics": e3_A}, {"config": "B", "metrics": e3_B}]}
    Path("results/e3_v2/shift.json").write_text(json.dumps(shift, indent=2))
    plot_shift(shift, Path("results/e3_v2/shift.png"))

    print("=== STEP 6: Summarize into Tables & Poster Figures ===", flush=True)
    subprocess.run(
        [
            sys.executable,
            "scripts/summarize_results.py",
            "--e1",
            "results/e1_v2/metrics.json",
            "--e2",
            "results/e2_v2/metrics.json",
            "--e3",
            "results/e3_v2/shift.json",
            "--out-dir",
            "results/report_v2",
        ],
        check=True,
    )
    print("=== ALL DONE! Upgraded results in results/report_v2/ ===", flush=True)


if __name__ == "__main__":
    main()
