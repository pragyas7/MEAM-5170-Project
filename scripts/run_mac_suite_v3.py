#!/usr/bin/env python3
"""v3 M2 Mac suite: Vasu a9e887e controller fixes + 70/30 balanced Turn-1/Turn-2 Repair SFT.

Writes exclusively to `data/out/v3_*`, `runs/mlx_v3_*`, `results/*_v3/`, `results/report_v3/`,
and `poster/drop_in_pngs_v3/` so `results/report_v2/` and `poster/drop_in_pngs/` remain untouched.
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

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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
    "box_collision": 1,
    "wall_collision": 2,
    "doorway_collision": 3,
    "fragile_damage": 4,
    "slip_drift": 5,
    "push_force_exceeded": 6,
    "infeasible_dynamics": 7,
    "arm_collision": 8,
}


def generate_v3_dataset(
    n: int,
    robot: RobotSpec,
    out_prefix: Path,
    *,
    tag: str,
    turn1_repeat: int = 2,
    max_repairs_per_layout: int = 1,
) -> dict:
    """Generate ~70% Turn-1 / ~30% Turn-2 balanced MuJoCo-verified SFT dataset."""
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
                t1_row = {
                    "id": lay.id,
                    "family": lay.family,
                    "turn": 1,
                    "tag": best_tag,
                    "cost": round(best_cost, 3),
                    "messages": [*prompt_msgs, {"role": "assistant", "content": chosen_cot}],
                }
                for _ in range(turn1_repeat):
                    f_sft.write(json.dumps(t1_row) + "\n")
                    n_turn1 += 1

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
                    f"[v3-data:{tag}] {idx + 1}/{len(layouts)} feas={n_feas} "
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
        "turn1_fraction": round(n_turn1 / max(1, n_turn1 + n_turn2), 3),
        "mode_counts": dict(mode_counts),
        "repair_reasons": dict(repair_reasons),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }
    out_prefix.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def train_mlx_adapter(sft_jsonl: Path, work_dir: Path, adapter_dir: Path, *, iters: int = 180) -> None:
    rows = [json.loads(l) for l in sft_jsonl.read_text().splitlines() if l.strip()]
    # Split cleanly by layout id so validation has zero layout leakage from duplicated Turn-1 rows
    ids = sorted({r["id"] for r in rows})
    rng = random.Random(0)
    rng.shuffle(ids)
    val_ids = set(ids[: max(8, int(round(len(ids) * 0.08)))])
    train_rows = [r for r in rows if r["id"] not in val_ids]
    val_rows = [r for r in rows if r["id"] in val_ids]
    rng.shuffle(train_rows)

    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / "valid.jsonl").open("w") as f:
        for r in val_rows:
            f.write(json.dumps({"messages": r["messages"]}) + "\n")
    with (work_dir / "train.jsonl").open("w") as f:
        for r in train_rows:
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
        "90",
        "--save-every",
        "90",
        "--val-batches",
        "8",
        "--grad-checkpoint",
        "--seed",
        "0",
    ]
    print(f"Training MLX adapter: {adapter_dir} ({len(train_rows)} train / {len(val_rows)} val, {iters} iters)", flush=True)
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


def export_penn_dropin_pngs(e1: dict, e2: dict, e3: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    NAVY, RED, SLATE, LIGHT, INK = "#011F5B", "#990000", "#94A3B8", "#CBD5E1", "#111827"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "axes.edgecolor": "#CBD5E1", "text.color": INK})

    def style(ax, ymax):
        ax.set_ylim(0, ymax)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=14)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.grid(axis="y", color="#E5E7EB", linewidth=1.2)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{int(round(100 * y))}%"))

    def labels(ax, bars, hi=None, fs=12.0):
        for i, b in enumerate(bars):
            h = b.get_height()
            if h < 0.005:
                continue
            is_hi = hi is not None and i == hi
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.02,
                f"{100 * h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=fs + (1 if is_hi else 0),
                fontweight="bold" if is_hi else "normal",
                color=RED if is_hi else INK,
            )

    w = 0.37
    # 1. Ablation
    e1_v1 = json.loads((ROOT / "results/e1_hier/metrics.json").read_text())
    cats = ["Flat PDDL\n0-shot", "Flat PDDL\nSFT/DPO", "Hier CoT\n0-shot", "Hier CoT\n+ Repair", "Hier SFT\n1-Turn", "Hier SFT\nBalanced\n+Rep (Ours)"]
    pddl = [0.0, 0.075, e1["planners"]["llm"]["pddl_valid_rate"], e1["planners"]["llm_repair"]["pddl_valid_rate"], e1_v1["planners"]["tuned_A"]["pddl_valid_rate"], e1["planners"]["tuned_A_repair"]["pddl_valid_rate"]]
    succ = [0.0, 0.025, e1["planners"]["llm"]["success_rate"], e1["planners"]["llm_repair"]["success_rate"], e1_v1["planners"]["tuned_A"]["success_rate"], e1["planners"]["tuned_A_repair"]["success_rate"]]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=300)
    b1 = ax.bar(x - w / 2, pddl, w, label="PDDL Valid Rate", color=LIGHT, zorder=3)
    b2 = ax.bar(x + w / 2, succ, w, label="3D MuJoCo Success", color=NAVY, zorder=3)
    b2[-1].set_color(RED)
    labels(ax, b1, fs=11.5)
    labels(ax, b2, hi=5, fs=11.5)
    ax.set_xticks(x, cats, fontsize=12.0, fontweight="bold")
    ax.set_title("Ablation: Flat Waypoint PDDL vs. Hierarchical Balanced Multi-Turn SFT (E1)", fontsize=14.0, fontweight="bold", pad=26, color=NAVY)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12), fontsize=13)
    style(ax, 1.16)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Q1 ID vs OOD
    ps = ["naive", "oracle", "llm", "llm_repair", "tuned_A", "tuned_A_repair"]
    xl = ["Naive\nPDDL", "Search\nOracle", "LLM\n0-shot", "LLM\nRepair", "Tuned-A\n1-shot", "Tuned-A\nRepair\n(Ours)"]
    x = np.arange(len(ps))
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=300)
    b1 = ax.bar(x - w / 2, [e1["planners"][p]["success_rate"] for p in ps], w, label="E1: In-Distribution (2–3 rooms, n=32)", color=NAVY, zorder=3)
    b2 = ax.bar(x + w / 2, [e2["planners"][p]["success_rate"] for p in ps], w, label="E2: Unseen OOD (4–5 rooms + 2-box, n=32)", color=RED, zorder=3)
    labels(ax, b1, hi=5, fs=11.5)
    labels(ax, b2, hi=5, fs=11.5)
    ax.set_xticks(x, xl, fontsize=12.5, fontweight="bold")
    ax.set_title("Q1: In-Distribution (E1) vs. Unseen Topology & 2-Box OOD (E2)", fontsize=14.5, fontweight="bold", pad=26, color=NAVY)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12), fontsize=12.5)
    style(ax, 1.05)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_q1_id_ood.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Q2 Shift
    runs = {r["config"]: r["metrics"] for r in e3["runs"]}
    ps3 = ["naive", "oracle", "llm", "tuned_A", "tuned_A_repair", "tuned_B", "tuned_B_repair"]
    xl3 = ["Naive", "Search\nOracle", "LLM\n0-shot", "Tuned-A\n1-shot", "Tuned-A\nRepair", "Tuned-B\n1-shot", "Tuned-B\nRepair\n(Ours)"]
    x = np.arange(len(ps3))
    fig, ax = plt.subplots(figsize=(9.8, 4.6), dpi=300)
    b1 = ax.bar(x - w / 2, [runs["A"]["planners"][p]["success_rate"] for p in ps3], w, label="Config A: Lifter (0.40 m, 7.0 kg grasp, 30 N push)", color=NAVY, zorder=3)
    b2 = ax.bar(x + w / 2, [runs["B"]["planners"][p]["success_rate"] for p in ps3], w, label="Config B: Pusher (0.44 m, 3.5 kg grasp, 48 N push)", color=SLATE, zorder=3)
    b2[4].set_color(RED)
    b2[6].set_color(RED)
    labels(ax, b1, fs=10.8)
    labels(ax, b2, hi=6, fs=10.8)
    ax.set_xticks(x, xl3, fontsize=12, fontweight="bold")
    ax.set_title("Q2: Robot Embodiment Shift via with_robot() (n=24 Paired Layouts)", fontsize=14.5, fontweight="bold", pad=36, color=NAVY)
    ax.legend(frameon=False, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.19), fontsize=12)
    style(ax, 1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_q2_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Exported v3 300-DPI Penn drop-in PNGs to", out_dir, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="v3 Balanced Multi-Turn Repair + Vasu a9e887e Controller Mac suite")
    ap.add_argument("--n-train-a", type=int, default=260)
    ap.add_argument("--n-train-b", type=int, default=300)
    ap.add_argument("--iters-a", type=int, default=180)
    ap.add_argument("--iters-b", type=int, default=180)
    ap.add_argument("--n-e1", type=int, default=32)
    ap.add_argument("--n-e2", type=int, default=32)
    ap.add_argument("--n-e3", type=int, default=24)
    args = ap.parse_args()

    rb_A = load_robot_config("configs/robot_default.json")
    rb_B = load_robot_config("configs/robot_tight.json")
    sft_A = Path("data/out/v3_train_A.sft.jsonl")
    sft_B = Path("data/out/v3_train_B.sft.jsonl")

    print("=== STEP 1: Generate 70/30 Balanced Turn-1/Turn-2 Repair Datasets (A & B) ===", flush=True)
    generate_v3_dataset(args.n_train_a, rb_A, Path("data/out/v3_train_A"), tag="A", turn1_repeat=2, max_repairs_per_layout=1)
    generate_v3_dataset(args.n_train_b, rb_B, Path("data/out/v3_train_B"), tag="B", turn1_repeat=2, max_repairs_per_layout=1)

    print("=== STEP 2: Train Balanced Multi-Turn MLX QLoRA Adapters (v3_A & v3_B) ===", flush=True)
    train_mlx_adapter(sft_A, Path("data/out/mlx_v3_A"), Path("runs/mlx_v3_A"), iters=args.iters_a)
    train_mlx_adapter(sft_B, Path("data/out/mlx_v3_B"), Path("runs/mlx_v3_B"), iters=args.iters_b)

    adapters = {"tuned_A": "runs/mlx_v3_A", "tuned_B": "runs/mlx_v3_B"}

    print("=== STEP 3: Evaluate E1 (test-ID) ===", flush=True)
    e1_lays = load_split("test_id", args.n_e1, robot=rb_A)
    e1 = eval_split("E1-v3-MuJoCo", "test_id", e1_lays, rb_A, ["naive", "oracle", "llm", "llm_repair", "tuned_A", "tuned_A_repair"], adapters, Path("results/e1_v3"))

    print("=== STEP 4: Evaluate E2 (test-OOD, Q1) ===", flush=True)
    e2_lays = load_split("test_ood", args.n_e2, robot=rb_A)
    e2 = eval_split("E2-v3-MuJoCo", "test_ood", e2_lays, rb_A, ["naive", "oracle", "llm", "llm_repair", "tuned_A", "tuned_A_repair"], adapters, Path("results/e2_v3"))
    plot_id_ood(e1, e2, Path("results/e2_v3/id_ood.png"))

    print("=== STEP 5: Evaluate E3 (Capability Shift Config A vs B via with_robot, Q2) ===", flush=True)
    e3_base = load_split("test_id", args.n_e3, robot=rb_A)
    e3_planners = ["naive", "oracle", "llm", "tuned_A", "tuned_A_repair", "tuned_B", "tuned_B_repair"]
    e3_A = eval_split("E3-v3-A", "test_id", e3_base, rb_A, e3_planners, adapters, Path("results/e3_v3/A"), config_name="A")
    e3_B_lays = [with_robot(l, rb_B) for l in e3_base]
    e3_B = eval_split("E3-v3-B", "test_id", e3_B_lays, rb_B, e3_planners, adapters, Path("results/e3_v3/B"), config_name="B")
    shift = {"name": "E3-v3-MuJoCo", "runs": [{"config": "A", "metrics": e3_A}, {"config": "B", "metrics": e3_B}]}
    Path("results/e3_v3/shift.json").write_text(json.dumps(shift, indent=2))
    plot_shift(shift, Path("results/e3_v3/shift.png"))

    print("=== STEP 6: Summarize into Tables & Penn Drop-In PNGs ===", flush=True)
    subprocess.run(
        [
            sys.executable,
            "scripts/summarize_results.py",
            "--e1",
            "results/e1_v3/metrics.json",
            "--e2",
            "results/e2_v3/metrics.json",
            "--e3",
            "results/e3_v3/shift.json",
            "--out-dir",
            "results/report_v3",
        ],
        check=True,
    )
    export_penn_dropin_pngs(e1, e2, shift, Path("poster/drop_in_pngs_v3"))
    print("=== ALL DONE! v3 results in results/report_v3/ and poster/drop_in_pngs_v3/ ===", flush=True)


if __name__ == "__main__":
    main()
