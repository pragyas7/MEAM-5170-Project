"""Generate MuJoCo-verified CoT SFT and DPO training datasets.

For each layout:
1. Build candidate PDDL plans (`candidate_plans(layout)`) spanning physics-aware
   and naive symbolic strategies.
2. Roll out EVERY candidate in MuJoCo (`verify_plan_mujoco`) to obtain ground-truth
   physics feasibility, failure diagnostics, and trajectory cost.
3. Write:
   - `<out>` (`.labeled.jsonl`): all labeled rollouts
   - `<stem>.scenarios.jsonl`: scenario problems compatible with `planner/generate_plans.py`
   - `<stem>.sft.jsonl`: lowest-cost MuJoCo-verified `<reasoning><plan>` traces
   - `<stem>.dpo.jsonl`: `(chosen=MuJoCo-verified, rejected=PDDL-valid but MuJoCo-failed)` pairs
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from env.layout_generator import load_split
from env.models import Layout, RobotSpec
from env.pddl import layout_to_symbolic, scenario_record
from planner.generate_plans import build_messages
from planner.symbolic import candidate_plans, plan_to_cot
from sim.config import SimConfig
from sim.verifier import verify_plan_mujoco


def write_scenarios(
    split: str,
    n: int,
    out_path: str | Path,
    *,
    robot: RobotSpec | None = None,
    families: list[str] | None = None,
    reveal_narrow: bool = False,
) -> list[Layout]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layouts = load_split(split, n, robot=robot, families=families)
    with out_path.open("w") as f:
        for lay in layouts:
            f.write(json.dumps(scenario_record(lay, reveal_narrow=reveal_narrow)) + "\n")
    return layouts


def _strategy_note(tag: str, layout: Layout, cost: float) -> str:
    parts = []
    if any(b.blocking for b in layout.state.boxes):
        parts.append("clear the doorway blocker before passing through")
    if layout.no_turn:
        parts.append(f"avoid turning at no-turn waypoints ({', '.join(layout.no_turn)})")
    if "push" in tag:
        parts.append("align behind the box and push along clear edges, stowing arm before tight turns")
    else:
        parts.append("keep arm stowed while traveling, extend at the box, grasp/carry cleanly, and retreat after release")
    return "; ".join(parts) + f" (MuJoCo verified, cost={cost:.1f})."


def generate_dataset(
    split: str,
    n: int,
    out_path: str | Path,
    *,
    robot: RobotSpec | None = None,
    sim_cfg: SimConfig | None = None,
    families: list[str] | None = None,
    reveal_narrow: bool = False,
    progress_every: int = 20,
) -> dict:
    """Label `n` layouts from `split` in MuJoCo and write labeled, SFT, and DPO JSONL files."""
    t0 = time.perf_counter()
    sim_cfg = sim_cfg or SimConfig()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stem = out_path.with_suffix("")
    sc_path = stem.with_suffix(".scenarios.jsonl")
    sft_path = stem.with_suffix(".sft.jsonl")
    dpo_path = stem.with_suffix(".dpo.jsonl")

    layouts = load_split(split, n, robot=robot, families=families)
    n_labeled = 0
    n_feasible_layouts = 0
    n_sft = 0
    n_dpo = 0
    reject_reasons: Counter[str] = Counter()

    with (
        out_path.open("w") as f_lab,
        sc_path.open("w") as f_sc,
        sft_path.open("w") as f_sft,
        dpo_path.open("w") as f_dpo,
    ):
        for idx, lay in enumerate(layouts):
            sc = scenario_record(lay, reveal_narrow=reveal_narrow)
            f_sc.write(json.dumps(sc) + "\n")
            sym = layout_to_symbolic(lay, reveal_narrow=reveal_narrow)
            system, user_msgs = build_messages(
                sc,
                fewshot=False,
                physics_hint=True,
                include_domain=True,
            )
            prompt_msgs = [{"role": "system", "content": system}, *user_msgs]

            cands = candidate_plans(lay)
            feasible: list[tuple[float, str, list[list[str]], object]] = []
            rejected: list[tuple[str, list[list[str]], object]] = []

            for tag, plan in cands:
                res = verify_plan_mujoco(lay, plan, sim_cfg)
                n_labeled += 1
                rec = {
                    "id": lay.id,
                    "split": split,
                    "family": lay.family,
                    "topology": lay.topology,
                    "n_rooms": lay.n_rooms,
                    "tag": tag,
                    "success": res.success,
                    "pddl_valid": res.pddl_valid,
                    "failure_reason": res.failure_reason,
                    "failed_step": res.failed_step,
                    "message": res.message,
                    "total_cost": round(res.total_cost, 4),
                    "sim_time": round(res.sim_time, 4),
                    "plan_length": res.plan_length,
                    "plan": plan,
                }
                f_lab.write(json.dumps(rec) + "\n")
                if res.success:
                    feasible.append((res.total_cost, tag, plan, res))
                else:
                    if res.failure_reason:
                        reject_reasons[res.failure_reason] += 1
                    if res.pddl_valid:
                        rejected.append((tag, plan, res))

            if feasible:
                n_feasible_layouts += 1
                feasible.sort(key=lambda item: item[0])
                best_cost, best_tag, best_plan, _ = feasible[0]
                chosen_cot = plan_to_cot(sym, best_plan, strategy=_strategy_note(best_tag, lay, best_cost))
                sft_row = {
                    "id": lay.id,
                    "family": lay.family,
                    "tag": best_tag,
                    "cost": round(best_cost, 4),
                    "messages": [*prompt_msgs, {"role": "assistant", "content": chosen_cot}],
                }
                f_sft.write(json.dumps(sft_row) + "\n")
                n_sft += 1

                # Build DPO preference pair: prefer a PDDL-valid MuJoCo-FAILED plan as rejected;
                # otherwise fall back to a strictly higher-cost feasible plan if available.
                rej_plan = None
                rej_reason = None
                if rejected:
                    _, rej_plan, rej_res = rejected[0]
                    rej_reason = rej_res.failure_reason
                elif len(feasible) >= 2 and feasible[-1][0] > best_cost + 1.5:
                    _, _, rej_plan, _ = feasible[-1]
                    rej_reason = "higher_cost"

                if rej_plan is not None:
                    rejected_cot = plan_to_cot(
                        sym,
                        rej_plan,
                        strategy="Follow shortest symbolic path directly without extra clearance or mode adjustments.",
                    )
                    dpo_row = {
                        "id": lay.id,
                        "family": lay.family,
                        "rejected_reason": rej_reason,
                        "prompt": prompt_msgs,
                        "chosen": [{"role": "assistant", "content": chosen_cot}],
                        "rejected": [{"role": "assistant", "content": rejected_cot}],
                    }
                    f_dpo.write(json.dumps(dpo_row) + "\n")
                    n_dpo += 1

            if progress_every > 0 and ((idx + 1) % progress_every == 0 or idx + 1 == len(layouts)):
                elapsed = time.perf_counter() - t0
                print(
                    f"[data:{split}] {idx + 1}/{len(layouts)} "
                    f"feasible={n_feasible_layouts} sft={n_sft} dpo={n_dpo} "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )

    summary = {
        "split": split,
        "layouts": len(layouts),
        "labeled_plans": n_labeled,
        "feasible_layouts": n_feasible_layouts,
        "feasible_rate": round(n_feasible_layouts / max(1, len(layouts)), 4),
        "sft_examples": n_sft,
        "dpo_pairs": n_dpo,
        "reject_reasons": dict(reject_reasons),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "files": {
            "labeled": str(out_path),
            "scenarios": str(sc_path),
            "sft": str(sft_path),
            "dpo": str(dpo_path),
        },
    }
    stem.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary
