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
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from env.geometry import OPPOSITE
from env.layout_generator import FAMILIES, GenConfig, generate_layout, load_split
from env.models import Layout, RobotSpec
from env.pddl import SymEdge, SymObject, SymWaypoint, SymbolicProblem, layout_to_symbolic, scenario_record
from planner.generate_plans import build_messages
from planner.symbolic import candidate_plans, plan_to_cot, solve_symbolic
from planner.validator import validate_plan
from sim.config import SimConfig
from sim.verifier import verify_plan_mujoco

import random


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


def _prompt_msgs_for_sym(sym: SymbolicProblem, sc_meta: dict) -> list[dict]:
    rec = {
        **sc_meta,
        "description": sym.render_description(),
        "pddl_problem": sym.render_pddl(),
    }
    system, user_msgs = build_messages(
        rec,
        fewshot=False,
        physics_hint=True,
        include_domain=False,
    )
    return [{"role": "system", "content": system}, *user_msgs]


def _augment_renamed_symbolic(
    sym: SymbolicProblem,
    plan: list[list[str]],
    rng: random.Random,
    *,
    tag_idx: int,
) -> tuple[SymbolicProblem, list[list[str]]] | None:
    """Create a graph-isomorphic renamed & edge-shuffled problem + plan (anti-overfitting)."""
    wp_names = [w.name for w in sym.waypoints]
    node_ids = [f"n{i}" for i in range(len(wp_names))]
    rng.shuffle(node_ids)
    wp_map = dict(zip(wp_names, node_ids))
    obj_names = [o.name for o in sym.objects]
    obj_ids = [f"item{i}" for i in range(len(obj_names))] if rng.random() < 0.5 else list(obj_names)
    if obj_ids != obj_names:
        rng.shuffle(obj_ids)
    obj_map = dict(zip(obj_names, obj_ids))

    new_wps = [SymWaypoint(name=wp_map[w.name], desc=w.desc) for w in sym.waypoints]
    rng.shuffle(new_wps)
    new_edges = []
    for e in sym.edges:
        if rng.random() < 0.5:
            new_edges.append(SymEdge(a=wp_map[e.a], b=wp_map[e.b], heading=e.heading, narrow=e.narrow))
        else:
            new_edges.append(SymEdge(a=wp_map[e.b], b=wp_map[e.a], heading=OPPOSITE[e.heading], narrow=e.narrow))
    rng.shuffle(new_edges)
    new_nt = [wp_map[x] for x in sym.no_turn]
    rng.shuffle(new_nt)
    new_objs = [SymObject(name=obj_map[o.name], loc=wp_map[o.loc], labels=list(o.labels)) for o in sym.objects]
    new_goal = [
        ["obj-at", obj_map[g[1]], wp_map[g[2]]] if g[0] == "obj-at" else ["robot-at", wp_map[g[1]]]
        for g in sym.goal
    ]
    new_sym = SymbolicProblem(
        id=f"{sym.id}_aug{tag_idx}",
        waypoints=new_wps,
        edges=new_edges,
        no_turn=new_nt,
        objects=new_objs,
        robot_loc=wp_map[sym.robot_loc],
        heading=sym.heading,
        goal=new_goal,
        reveal_narrow=sym.reveal_narrow,
    )
    new_plan = [[obj_map.get(tok, wp_map.get(tok, tok)) for tok in act] for act in plan]
    if not validate_plan(new_sym, new_plan).ok:
        return None
    return new_sym, new_plan


def _corrupt_plan_for_repair(sym: SymbolicProblem, plan: list[list[str]], rng: random.Random) -> tuple[list[list[str]], str] | None:
    """Inject a realistic 3B LLM PDDL error and return `(bad_plan, feedback_text)`."""
    if len(plan) < 3:
        return None
    modes = []
    bwd_idxs = [i for i, a in enumerate(plan) if a[0] == "drive-backward" and len(a) == 5]
    if bwd_idxs:
        modes.append("bwd_arity")
    turn_idxs = [i for i, a in enumerate(plan) if a[0] == "turn"]
    if turn_idxs:
        modes.append("drop_turn")
    arm_idxs = [i for i, a in enumerate(plan) if a[0] == "move-arm"]
    if arm_idxs:
        modes.append("drop_arm")
    if len(plan) >= 4:
        modes.append("truncate")
    modes.append("wrong_heading")
    rng.shuffle(modes)

    for m in modes:
        bad = [list(a) for a in plan]
        if m == "bwd_arity" and bwd_idxs:
            k = rng.choice(bwd_idxs)
            bad[k] = bad[k][:4]  # classic 3-arg drive-backward error
        elif m == "drop_turn" and turn_idxs:
            del bad[rng.choice(turn_idxs)]
        elif m == "drop_arm" and arm_idxs:
            del bad[rng.choice(arm_idxs)]
        elif m == "truncate":
            bad = bad[: max(1, len(bad) - rng.randint(1, min(3, len(bad) - 1)))]
        elif m == "wrong_heading":
            fwd_idxs = [i for i, a in enumerate(bad) if a[0] == "drive-forward" and len(a) == 4]
            if not fwd_idxs:
                continue
            k = rng.choice(fwd_idxs)
            bad[k][3] = OPPOSITE[bad[k][3]]
        res = validate_plan(sym, bad)
        if not res.ok:
            fb = f"Failure type: {res.error}\nFailed step: {res.failed_step}\nDetails: {res.message}"
            return bad, fb
    return None


def _render_raw_plan_cot(plan: list[list[str]], note: str) -> str:
    body = "\n".join("(" + " ".join(a) + ")" for a in plan)
    return f"<reasoning>\n1. {note}\n</reasoning>\n<plan>\n{body}\n</plan>"


def _process_layout(task: tuple[Layout, str, SimConfig, bool, bool]) -> dict:
    lay, split, sim_cfg, reveal_narrow, augment = task
    rng = random.Random(f"aug-{lay.seed}-{lay.idx}")
    sc = scenario_record(lay, reveal_narrow=reveal_narrow)
    sym = layout_to_symbolic(lay, reveal_narrow=reveal_narrow)
    prompt_msgs = _prompt_msgs_for_sym(sym, sc)

    cands = candidate_plans(lay)
    feasible: list[tuple[float, str, list[list[str]], object]] = []
    rejected: list[tuple[str, list[list[str]], object]] = []
    labeled_recs: list[dict] = []
    reject_reasons: Counter[str] = Counter()

    for tag, plan in cands:
        res = verify_plan_mujoco(lay, plan, sim_cfg)
        labeled_recs.append(
            {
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
        )
        if res.success:
            feasible.append((res.total_cost, tag, plan, res))
        else:
            if res.failure_reason:
                reject_reasons[res.failure_reason] += 1
            if res.pddl_valid:
                rejected.append((tag, plan, res))

    sft_rows: list[dict] = []
    dpo_row = None
    if feasible:
        feasible.sort(key=lambda item: item[0])
        best_cost, best_tag, best_plan, _ = feasible[0]
        chosen_cot = plan_to_cot(sym, best_plan, strategy=_strategy_note(best_tag, lay, best_cost))
        sft_rows.append(
            {
                "id": lay.id,
                "family": lay.family,
                "tag": best_tag,
                "cost": round(best_cost, 4),
                "messages": [*prompt_msgs, {"role": "assistant", "content": chosen_cot}],
            }
        )

        # Renamed & shuffled graph copy to stop waypoint memorization
        if augment:
            aug = _augment_renamed_symbolic(sym, best_plan, rng, tag_idx=0)
            if aug is not None:
                aug_sym, aug_plan = aug
                aug_cot = plan_to_cot(aug_sym, aug_plan, strategy=_strategy_note(best_tag, lay, best_cost))
                sft_rows.append(
                    {
                        "id": aug_sym.id,
                        "family": lay.family,
                        "tag": f"{best_tag}_renamed",
                        "cost": round(best_cost, 4),
                        "messages": [*_prompt_msgs_for_sym(aug_sym, sc), {"role": "assistant", "content": aug_cot}],
                    }
                )

        # Multi-turn MuJoCo physics-feedback repair example
        if augment and rejected:
            _, rej_plan, rej_res = rejected[0]
            rej_cot = plan_to_cot(sym, rej_plan, strategy="Follow shortest symbolic path directly.")
            repair_cot = plan_to_cot(
                sym,
                best_plan,
                strategy=f"Fix {rej_res.failure_reason}: " + _strategy_note(best_tag, lay, best_cost),
            )
            sft_rows.append(
                {
                    "id": f"{lay.id}_repair_mj",
                    "family": lay.family,
                    "tag": "repair_mujoco",
                    "messages": [
                        *prompt_msgs,
                        {"role": "assistant", "content": rej_cot},
                        {"role": "user", "content": f"Executing that plan failed.\n{rej_res.feedback_text()}\n\nRevise your reasoning and output a corrected <plan>."},
                        {"role": "assistant", "content": repair_cot},
                    ],
                }
            )
        elif augment:
            corrupted = _corrupt_plan_for_repair(sym, best_plan, rng)
            if corrupted is not None:
                bad_plan, fb = corrupted
                bad_cot = _render_raw_plan_cot(bad_plan, "Attempt direct execution.")
                repair_cot = plan_to_cot(sym, best_plan, strategy="Fix PDDL error from validator feedback and verify all preconditions.")
                sft_rows.append(
                    {
                        "id": f"{lay.id}_repair_pddl",
                        "family": lay.family,
                        "tag": "repair_pddl",
                        "messages": [
                            *prompt_msgs,
                            {"role": "assistant", "content": bad_cot},
                            {"role": "user", "content": f"Executing that plan failed.\n{fb}\n\nRevise your reasoning and output a corrected <plan>."},
                            {"role": "assistant", "content": repair_cot},
                        ],
                    }
                )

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

    return {
        "sc": sc,
        "labeled": labeled_recs,
        "sft_rows": sft_rows,
        "dpo": dpo_row,
        "reject_reasons": dict(reject_reasons),
    }


def _generate_symbolic_stage0_rows(
    n_symbolic: int,
    *,
    robot: RobotSpec | None,
    reveal_narrow: bool,
) -> list[dict]:
    """Generate cheap Stage-0 graph-renamed symbolic CoT & PDDL-repair rows across 2-5 room layouts."""
    if n_symbolic <= 0:
        return []
    rb = robot or RobotSpec()
    rng = random.Random(50000)
    rows: list[dict] = []
    for i in range(n_symbolic):
        fam = FAMILIES[i % len(FAMILIES)]
        n_lo, n_hi = (4, 5) if (i % 3 == 0 or fam == "multi_relocate") else (2, 3)
        cfg = GenConfig(min_rooms=n_lo, max_rooms=n_hi, narrow_door_p=0.38, max_hops=1, robot=rb)
        lay = generate_layout(i, 50000, fam, cfg, split="symbolic_stage0", variety_idx=i)
        plan = solve_symbolic(lay)
        if not plan:
            continue
        sym = layout_to_symbolic(lay, reveal_narrow=reveal_narrow)
        aug = _augment_renamed_symbolic(sym, plan, rng, tag_idx=i)
        use_sym, use_plan = aug if aug is not None else (sym, plan)
        sc = scenario_record(lay, reveal_narrow=reveal_narrow)
        p_msgs = _prompt_msgs_for_sym(use_sym, sc)
        cot = plan_to_cot(use_sym, use_plan, strategy="Follow exact directed edges and track heading/no-turn preconditions.")
        rows.append({"id": use_sym.id, "family": fam, "tag": "symbolic_stage0", "messages": [*p_msgs, {"role": "assistant", "content": cot}]})
        if i % 2 == 1:
            corrupted = _corrupt_plan_for_repair(use_sym, use_plan, rng)
            if corrupted is not None:
                bad_plan, fb = corrupted
                bad_cot = _render_raw_plan_cot(bad_plan, "Attempt initial plan.")
                rows.append(
                    {
                        "id": f"{use_sym.id}_repair",
                        "family": fam,
                        "tag": "symbolic_repair",
                        "messages": [
                            *p_msgs,
                            {"role": "assistant", "content": bad_cot},
                            {"role": "user", "content": f"Executing that plan failed.\n{fb}\n\nRevise your reasoning and output a corrected <plan>."},
                            {"role": "assistant", "content": cot},
                        ],
                    }
                )
    return rows


def generate_dataset(
    split: str,
    n: int,
    out_path: str | Path,
    *,
    robot: RobotSpec | None = None,
    sim_cfg: SimConfig | None = None,
    families: list[str] | None = None,
    reveal_narrow: bool = False,
    augment: bool = True,
    symbolic_n: int = 0,
    progress_every: int = 20,
    workers: int | None = None,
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
    if workers is None:
        workers = min(8, os.cpu_count() or 1) if len(layouts) >= 8 else 1
    n_labeled = 0
    n_feasible_layouts = 0
    n_sft = 0
    n_dpo = 0
    reject_reasons: Counter[str] = Counter()

    tasks = [(lay, split, sim_cfg, reveal_narrow, augment) for lay in layouts]
    with (
        out_path.open("w") as f_lab,
        sc_path.open("w") as f_sc,
        sft_path.open("w") as f_sft,
        dpo_path.open("w") as f_dpo,
    ):
        def _iter_results():
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    yield from pool.map(_process_layout, tasks)
            else:
                for task in tasks:
                    yield _process_layout(task)

        for idx, item in enumerate(_iter_results()):
            f_sc.write(json.dumps(item["sc"]) + "\n")
            for rec in item["labeled"]:
                f_lab.write(json.dumps(rec) + "\n")
                n_labeled += 1
            reject_reasons.update(item["reject_reasons"])
            if item["sft_rows"]:
                n_feasible_layouts += 1
                for row in item["sft_rows"]:
                    f_sft.write(json.dumps(row) + "\n")
                    n_sft += 1
            if item["dpo"] is not None:
                f_dpo.write(json.dumps(item["dpo"]) + "\n")
                n_dpo += 1
            if progress_every > 0 and ((idx + 1) % progress_every == 0 or idx + 1 == len(layouts)):
                elapsed = time.perf_counter() - t0
                print(
                    f"[data:{split}] {idx + 1}/{len(layouts)} "
                    f"feasible={n_feasible_layouts} sft={n_sft} dpo={n_dpo} "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )

        if symbolic_n > 0:
            sym_rows = _generate_symbolic_stage0_rows(symbolic_n, robot=robot, reveal_narrow=reveal_narrow)
            for row in sym_rows:
                f_sft.write(json.dumps(row) + "\n")
                n_sft += 1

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
