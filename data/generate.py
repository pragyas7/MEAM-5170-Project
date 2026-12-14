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
from planner.hierarchical import (
    build_hier_messages,
    candidate_macro_plans,
    macro_plan_to_cot,
    repair_plan_to_cot,
    verify_macro_plan,
)
from planner.symbolic import candidate_plans, plan_to_cot
from sim.config import SimConfig
from sim.verifier import RolloutResult, verify_plan_mujoco

REPAIR_PRIORITY: dict[str, int] = {
    "door_locked": 0,
    "door_closed": 1,
    "fragile_damage": 2,
    "slip_drift": 3,
    "push_force_exceeded": 4,
    "grasp_too_heavy": 5,
    "box_collision": 6,
    "wall_collision": 7,
    "doorway_collision": 8,
    "infeasible_dynamics": 9,
    "arm_collision": 10,
}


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


def generate_hierarchical_dataset(
    split: str,
    n: int,
    out_path: str | Path,
    *,
    robot: RobotSpec | None = None,
    sim_cfg: SimConfig | None = None,
    families: list[str] | None = None,
    fewshot: bool = True,
    turn1_repeat: int = 2,
    max_repairs_per_layout: int = 2,
    progress_every: int = 20,
) -> dict:
    """Generate MuJoCo-verified hierarchical CoT SFT (balanced Turn-1 + Turn-2 repair) and DPO datasets."""
    t0 = time.perf_counter()
    sim_cfg = sim_cfg or SimConfig()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stem = out_path.with_suffix("")
    sft_path = stem.with_suffix(".sft.jsonl")
    dpo_path = stem.with_suffix(".dpo.jsonl")

    layouts = load_split(split, n, robot=robot, families=families)
    n_labeled = 0
    n_feasible = 0
    n_turn1 = 0
    n_turn2 = 0
    n_multi_seen = 0
    n_dpo = 0
    mode_counts: Counter[str] = Counter()
    repair_reasons: Counter[str] = Counter()

    with out_path.open("w") as f_lab, sft_path.open("w") as f_sft, dpo_path.open("w") as f_dpo:
        for idx, lay in enumerate(layouts):
            sys_p, user_msgs = build_hier_messages(lay, fewshot=fewshot)
            prompt_msgs = [{"role": "system", "content": sys_p}, *user_msgs]

            feas: list[tuple[float, str, list[list[str]]]] = []
            rejs: list[tuple[str, list[list[str]], RolloutResult]] = []
            for ctag, mp in candidate_macro_plans(lay):
                res = verify_macro_plan(lay, mp, sim_cfg)
                n_labeled += 1
                f_lab.write(
                    json.dumps(
                        {
                            "id": lay.id,
                            "split": split,
                            "family": lay.family,
                            "tag": ctag,
                            "success": res.success,
                            "pddl_valid": res.pddl_valid,
                            "failure_reason": res.failure_reason,
                            "total_cost": round(res.total_cost, 4),
                            "macro_plan": mp,
                        }
                    )
                    + "\n"
                )
                if res.success:
                    feas.append((res.total_cost, ctag, mp))
                elif res.failure_reason and (res.pddl_valid or res.failure_reason in ("door_locked", "door_closed")):
                    rejs.append((ctag, mp, res))

            if feas:
                n_feasible += 1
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
                    "cost": round(best_cost, 4),
                    "messages": [*prompt_msgs, {"role": "assistant", "content": chosen_cot}],
                }
                for _ in range(max(1, turn1_repeat)):
                    f_sft.write(json.dumps(t1_row) + "\n")
                    n_turn1 += 1

                rejs.sort(key=lambda x: REPAIR_PRIORITY.get(x[2].failure_reason or "", 99))
                wrote_t1_dpo = False
                if rejs:
                    _, dpo_bad_mp, dpo_bad_res = rejs[0]
                    dpo_bad_cot = macro_plan_to_cot(lay, dpo_bad_mp)
                    f_dpo.write(
                        json.dumps(
                            {
                                "id": lay.id,
                                "family": lay.family,
                                "turn": 1,
                                "rejected_reason": dpo_bad_res.failure_reason,
                                "prompt": prompt_msgs,
                                "chosen": [{"role": "assistant", "content": chosen_cot}],
                                "rejected": [{"role": "assistant", "content": dpo_bad_cot}],
                            }
                        )
                        + "\n"
                    )
                    n_dpo += 1
                    wrote_t1_dpo = True

                def _emit_turn2(rtag: str, bad_mp: list[list[str]], bad_res: RolloutResult, reason: str, *, emit_t1_dpo: bool = False, emit_t2_dpo: bool = False) -> tuple[bool, bool]:
                    nonlocal n_turn2, n_dpo
                    bad_cot = macro_plan_to_cot(lay, bad_mp)
                    macro_txt = "\n".join("(" + " ".join(s) + ")" for s in bad_mp)
                    fb = f"Failed macro plan:\n{macro_txt}\n{bad_res.feedback_text()}"
                    sys_r, repair_msgs = build_hier_messages(
                        lay,
                        history=[{"response": bad_cot, "feedback": fb}],
                        fewshot=fewshot,
                    )
                    fix_cot = repair_plan_to_cot(
                        lay,
                        reason,
                        best_mp,
                        cost=best_cost,
                        feedback_msg=bad_res.message,
                    )
                    f_sft.write(
                        json.dumps(
                            {
                                "id": lay.id,
                                "family": lay.family,
                                "turn": 2,
                                "failed_reason": reason,
                                "tag": f"{rtag}->{best_tag}",
                                "cost": round(best_cost, 4),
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
                    wrote_1, wrote_2 = False, False
                    if emit_t1_dpo:
                        f_dpo.write(
                            json.dumps(
                                {
                                    "id": lay.id,
                                    "family": lay.family,
                                    "turn": 1,
                                    "rejected_reason": reason,
                                    "prompt": prompt_msgs,
                                    "chosen": [{"role": "assistant", "content": chosen_cot}],
                                    "rejected": [{"role": "assistant", "content": bad_cot}],
                                }
                            )
                            + "\n"
                        )
                        n_dpo += 1
                        wrote_1 = True
                    elif emit_t2_dpo:
                        f_dpo.write(
                            json.dumps(
                                {
                                    "id": lay.id,
                                    "family": lay.family,
                                    "turn": 2,
                                    "rejected_reason": f"repeat_{reason}",
                                    "prompt": [{"role": "system", "content": sys_r}, *repair_msgs],
                                    "chosen": [{"role": "assistant", "content": fix_cot}],
                                    "rejected": [{"role": "assistant", "content": bad_cot}],
                                }
                            )
                            + "\n"
                        )
                        n_dpo += 1
                        wrote_2 = True
                    return wrote_1, wrote_2

                used_reasons: set[str] = set()
                added = 0
                wrote_t2_dpo = False
                for rtag, bad_mp, bad_res in rejs:
                    if added >= max_repairs_per_layout:
                        break
                    if bad_mp == best_mp:
                        continue
                    reason = bad_res.failure_reason or "physics_fail"
                    if reason in used_reasons:
                        continue
                    used_reasons.add(reason)
                    _, w2 = _emit_turn2(rtag, bad_mp, bad_res, reason, emit_t2_dpo=not wrote_t2_dpo)
                    wrote_t2_dpo = wrote_t2_dpo or w2
                    added += 1

                # Also synthesize a real `goal_not_reached` Turn-2 repair on multi-skill ID layouts
                # (zero OOD leakage: teaches the model to read unsatisfied goal atoms and append missing skills).
                if len(best_mp) >= 2:
                    n_multi_seen += 1
                    trunc_mp = best_mp[:-1]
                    trunc_res = verify_macro_plan(lay, trunc_mp, sim_cfg)
                    if not trunc_res.success and trunc_res.failure_reason == "goal_not_reached":
                        _emit_turn2(
                            "trunc",
                            trunc_mp,
                            trunc_res,
                            "goal_not_reached",
                            emit_t1_dpo=not wrote_t1_dpo,
                            emit_t2_dpo=not wrote_t2_dpo,
                        )

            if progress_every > 0 and ((idx + 1) % progress_every == 0 or idx + 1 == len(layouts)):
                print(
                    f"[hier-data:{split}] {idx + 1}/{len(layouts)} feas={n_feasible} "
                    f"t1={n_turn1} t2={n_turn2} dpo={n_dpo} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    summary = {
        "mode": "hierarchical",
        "split": split,
        "fewshot": fewshot,
        "layouts": len(layouts),
        "labeled_plans": n_labeled,
        "feasible_layouts": n_feasible,
        "feasible_rate": round(n_feasible / max(1, len(layouts)), 4),
        "turn1_examples": n_turn1,
        "turn2_repair_examples": n_turn2,
        "sft_examples": n_turn1 + n_turn2,
        "dpo_pairs": n_dpo,
        "mode_counts": dict(mode_counts),
        "repair_reasons": dict(repair_reasons),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "files": {
            "labeled": str(out_path),
            "sft": str(sft_path),
            "dpo": str(dpo_path),
        },
    }
    stem.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary
