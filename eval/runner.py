"""Experiment runner for E1 (test-ID), E2 (test-OOD), and E3 (robot capability shift).

Planners:
- `naive`: shortest purely symbolic PDDL plan (ignores hidden physics)
- `oracle`: best MuJoCo-verified plan across physics-aware symbolic candidates
- `llm`: zero-shot CoT LLM (few-shot prompted, one shot)
- `llm_repair`: zero-shot CoT LLM with up to `K` rounds of MuJoCo failure feedback
- `tuned_A` / `tuned_B` / `tuned_dpo`: fine-tuned QLoRA/MLX CoT planner
- `tuned_A_repair` / `tuned_dpo_repair`: fine-tuned CoT planner + `K`-round MuJoCo feedback
"""
from __future__ import annotations

import gc
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from env.layout_generator import load_split, with_robot
from env.models import Layout, RobotSpec
from env.pddl import scenario_record
from eval.metrics import summarize
from eval.plots import plot_failures, plot_planner_bars, plot_shift
from planner.generate_plans import LLMError, build_client, build_messages, parse_response
from planner.repair import run_llm_with_repair
from planner.symbolic import candidate_plans, naive_plan
from planner.validator import validate_plan
from sim.config import SimConfig, load_robot_config
from sim.verifier import RolloutResult, verify_plan_mujoco


def _adapter_for(name: str, spec: dict) -> str | None:
    adapters = spec.get("adapters") or {}
    if name in adapters:
        return adapters[name]
    if name.endswith("_repair"):
        base = name[: -len("_repair")]
        if base in adapters:
            return adapters[base]
    return spec.get("adapter")


def _release_client(client) -> None:
    if client is None:
        return
    del client
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def run_one(
    layout: Layout,
    planner: str,
    sim_cfg: SimConfig | None = None,
    *,
    K: int = 3,
    client=None,
    reveal_narrow: bool = False,
) -> RolloutResult:
    sim_cfg = sim_cfg or SimConfig()
    t0 = time.perf_counter()

    if planner == "naive":
        plan = naive_plan(layout)
        res = verify_plan_mujoco(layout, plan, sim_cfg)
        res.wall_time = time.perf_counter() - t0
        return res

    if planner == "oracle":
        cands = candidate_plans(layout)
        best: RolloutResult | None = None
        first: RolloutResult | None = None
        total_calls = 0
        for idx, (_, plan) in enumerate(cands):
            r = verify_plan_mujoco(layout, plan, sim_cfg)
            total_calls += r.sim_calls
            if first is None:
                first = r
            if r.success and (best is None or r.total_cost < best.total_cost):
                best = r
                best.attempts = idx + 1
        out = best or first or RolloutResult(
            success=False,
            pddl_valid=False,
            failure_reason="pddl_invalid",
            message="no symbolic candidates found",
        )
        out.sim_calls = total_calls
        out.wall_time = time.perf_counter() - t0
        return out

    if planner == "llm":
        return run_llm_with_repair(
            client,
            layout,
            lambda lay, p: verify_plan_mujoco(lay, p, sim_cfg),
            K=1,
            fewshot=True,
            physics_hint=True,
            reveal_narrow=reveal_narrow,
        )

    if planner == "llm_repair":
        return run_llm_with_repair(
            client,
            layout,
            lambda lay, p: verify_plan_mujoco(lay, p, sim_cfg),
            K=K,
            fewshot=True,
            physics_hint=True,
            reveal_narrow=reveal_narrow,
        )

    if planner.startswith("tuned"):
        rounds = K if planner.endswith("_repair") else 1
        return run_llm_with_repair(
            client,
            layout,
            lambda lay, p: verify_plan_mujoco(lay, p, sim_cfg),
            K=rounds,
            fewshot=False,  # Matches exact CoT SFT/DPO training prompt!
            physics_hint=True,
            include_domain=False,
            reveal_narrow=reveal_narrow,
        )

    raise ValueError(f"Unknown planner {planner!r}")


def _symbolic_worker(task: tuple[Layout, str, SimConfig]) -> RolloutResult:
    lay, planner, sim_cfg = task
    return run_one(lay, planner, sim_cfg)


def _verify_worker(task: tuple[Layout, list[list[str]], SimConfig]) -> RolloutResult:
    lay, plan, sim_cfg = task
    return verify_plan_mujoco(lay, plan, sim_cfg)


def _run_batched_llm(
    layouts: list[Layout],
    planner: str,
    sim_cfg: SimConfig,
    *,
    K: int,
    client,
    batch_size: int = 4,
    reveal_narrow: bool = False,
) -> list[RolloutResult]:
    """Run up to `K` rounds of batched LLM generation + parallel MuJoCo verification."""
    fewshot = not planner.startswith("tuned")
    include_domain = not planner.startswith("tuned")
    rounds = K if (planner == "llm_repair" or planner.endswith("_repair")) else 1
    scs = [scenario_record(lay, reveal_narrow=reveal_narrow) for lay in layouts]
    syms = [layout_to_symbolic(lay, reveal_narrow=reveal_narrow) for lay in layouts]
    histories: list[list[dict]] = [[] for _ in layouts]
    results: list[RolloutResult | None] = [None] * len(layouts)
    total_sim_calls = [0] * len(layouts)
    t_starts = [time.perf_counter()] * len(layouts)
    active = list(range(len(layouts)))
    cpu_workers = min(8, os.cpu_count() or 1)

    for attempt in range(1, max(1, rounds) + 1):
        if not active:
            break
        system = ""
        msgs_list: list[list[dict]] = []
        for idx in active:
            sys_p, msgs = build_messages(
                scs[idx],
                history=histories[idx] if histories[idx] else None,
                fewshot=fewshot,
                physics_hint=True,
                include_domain=include_domain,
            )
            system = sys_p
            msgs_list.append(msgs)

        cur_bs = batch_size if attempt == 1 else max(1, min(4, batch_size))
        t_gen = time.perf_counter()
        outputs = client.complete_batch(system, msgs_list, batch_size=cur_bs)
        per_item_gen = (time.perf_counter() - t_gen) / max(1, len(active))

        parsed_list = [parse_response(raw) for raw, _ in outputs]
        to_verify: list[tuple[int, str, list[list[str]]]] = []
        next_active: list[int] = []

        for pos, idx in enumerate(active):
            raw, _ = outputs[pos]
            gen = parsed_list[pos]
            if gen["parse_errors"] or not gen["plan"]:
                err_msg = "; ".join(gen["parse_errors"]) if gen["parse_errors"] else "empty <plan> block"
                extra = ""
                if gen["plan"]:
                    v = validate_plan(syms[idx], gen["plan"])
                    if not v.ok:
                        extra = f"\n{v.message}"
                res = RolloutResult(
                    success=False,
                    pddl_valid=False,
                    failure_reason="malformed_plan",
                    failed_step=0,
                    message=f"Parse error: {err_msg}{extra}",
                    total_cost=0.0,
                    sim_time=0.0,
                    wall_time=(time.perf_counter() - t_starts[idx]) if attempt > 1 else per_item_gen,
                    sim_calls=total_sim_calls[idx],
                    plan_length=len(gen["plan"]),
                    attempts=attempt,
                    plan=gen["plan"],
                    raw_response=raw,
                )
                results[idx] = res
                histories[idx].append({"response": raw, "feedback": res.message})
                next_active.append(idx)
            else:
                to_verify.append((idx, raw, gen["plan"]))

        if to_verify:
            tasks = [(layouts[idx], plan, sim_cfg) for idx, _, plan in to_verify]
            if len(tasks) >= 4 and cpu_workers > 1:
                with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
                    verified = list(pool.map(_verify_worker, tasks))
            else:
                verified = [_verify_worker(t) for t in tasks]

            for (idx, raw, _), res in zip(to_verify, verified):
                total_sim_calls[idx] += res.sim_calls
                res.attempts = attempt
                res.sim_calls = total_sim_calls[idx]
                res.wall_time = (time.perf_counter() - t_starts[idx]) if attempt > 1 else (per_item_gen + res.wall_time)
                res.raw_response = raw
                results[idx] = res
                if not res.success:
                    histories[idx].append({"response": raw, "feedback": res.feedback_text()})
                    next_active.append(idx)

        active = next_active

    return [r for r in results if r is not None]


def _run_split(
    spec: dict,
    layouts: list[Layout],
    robot: RobotSpec,
    *,
    tag: str,
    config_name: str | None = None,
) -> dict:
    split = spec["split"]
    n = len(layouts)
    planners = list(spec.get("planners", ["naive", "oracle"]))
    K = int(spec.get("K", 3))
    out_dir = Path(spec.get("output_dir", f"results/{tag}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sim_cfg = SimConfig()

    max_tokens = int(spec.get("max_tokens", 1024))
    base_client = None
    llm_err = None
    any_llm = False
    by_planner: dict[str, list[dict]] = {}
    skipped: list[dict] = []
    active_adapter_path: str | None = None
    active_adapter_client = None

    try:
        for name in planners:
            client = None
            if name.startswith("llm"):
                if llm_err is not None:
                    skipped.append({"planner": name, "reason": llm_err})
                    continue
                if base_client is None:
                    _release_client(active_adapter_client)
                    active_adapter_client = None
                    active_adapter_path = None
                    try:
                        base_client = build_client(
                            spec.get("llm_provider", "auto"),
                            model=spec.get("model"),
                            base_url=spec.get("base_url"),
                            max_tokens=max_tokens,
                        )
                        any_llm = True
                    except LLMError as exc:
                        llm_err = str(exc)
                        skipped.append({"planner": name, "reason": llm_err})
                        continue
                client = base_client
            elif name.startswith("tuned"):
                adapter = _adapter_for(name, spec)
                if not adapter or not Path(adapter).exists():
                    skipped.append({"planner": name, "reason": f"missing adapter {adapter}"})
                    continue
                if adapter != active_adapter_path:
                    if base_client is not None:
                        _release_client(base_client)
                        base_client = None
                    _release_client(active_adapter_client)
                    active_adapter_client = None
                    active_adapter_path = None
                    try:
                        active_adapter_client = build_client(
                            spec.get("tuned_provider", "hf"),
                            model=spec.get("model"),
                            adapter=adapter,
                            max_tokens=max_tokens,
                        )
                        active_adapter_path = adapter
                        any_llm = True
                    except Exception as exc:
                        skipped.append({"planner": name, "reason": str(exc)})
                        continue
                client = active_adapter_client

            records: list[dict] = []
            cpu_workers = min(8, os.cpu_count() or 1)
            if name in ("naive", "oracle") and len(layouts) >= 4 and cpu_workers > 1:
                with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
                    res_list = list(pool.map(_symbolic_worker, [(lay, name, sim_cfg) for lay in layouts]))
            elif client is not None and hasattr(client, "complete_batch"):
                res_list = _run_batched_llm(
                    layouts,
                    name,
                    sim_cfg,
                    K=K,
                    client=client,
                    batch_size=int(spec.get("eval_batch_size", 6)),
                )
            else:
                res_list = [run_one(lay, name, sim_cfg, K=K, client=client) for lay in layouts]

            for idx, (lay, res) in enumerate(zip(layouts, res_list)):
                row = res.to_dict()
                row["index"] = idx
                row["id"] = lay.id
                row["family"] = lay.family
                row["topology"] = lay.topology
                row["n_rooms"] = lay.n_rooms
                records.append(row)
                print(
                    f"[{tag}] {name:14s} {idx + 1:2d}/{n} {lay.id:24s} "
                    f"ok={str(res.success):5s} pddl={str(res.pddl_valid):5s} "
                    f"reason={res.failure_reason} cost={res.total_cost:.1f}",
                    flush=True,
                )
            by_planner[name] = records
    finally:
        _release_client(active_adapter_client)
        _release_client(base_client)

    summary = {
        "name": spec.get("name", tag),
        "split": split,
        "n": n,
        "config_name": config_name,
        "robot": robot.model_dump(),
        "llm_configured": any_llm,
        "skipped_planners": skipped,
        "planners": {
            name: summarize(recs, name=spec.get("name", tag), split=split, planner=name)
            for name, recs in by_planner.items()
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "records.jsonl").open("w") as f:
        for name, recs in by_planner.items():
            for row in recs:
                f.write(json.dumps({"planner": name, **row}) + "\n")
    if summary["planners"]:
        plot_planner_bars(summary, out_dir / "success.png")
        plot_failures(summary, out_dir / "failures.png")
    print(json.dumps({k: round(summary["planners"][k]["success_rate"], 4) for k in summary["planners"]}, indent=2))
    return summary


def run_experiment(spec: dict) -> dict:
    """Run E1/E2 (single robot config) or E3 (multiple robot configs via `with_robot`)."""
    if "robot_configs" in spec:
        return _run_shift(spec)
    robot = load_robot_config(spec.get("robot_config"))
    layouts = load_split(spec["split"], int(spec["n"]), robot=robot)
    return _run_split(spec, layouts, robot, tag=spec.get("name", "exp"))


def _run_shift(spec: dict) -> dict:
    """E3: Re-derive the EXACT SAME layouts under Config A and Config B using `with_robot()`."""
    base_out = Path(spec.get("output_dir", "results/e3"))
    base_out.mkdir(parents=True, exist_ok=True)
    # Generate base layouts once under the first robot config, then apply `with_robot()` for every config!
    cfg_items = list(spec["robot_configs"].items())
    first_robot = load_robot_config(cfg_items[0][1])
    base_layouts = load_split(spec["split"], int(spec["n"]), robot=first_robot)

    out = {"name": spec.get("name", "E3"), "runs": []}
    for cfg_name, cfg_path in cfg_items:
        rb = load_robot_config(cfg_path)
        shifted_layouts = [with_robot(lay, rb) for lay in base_layouts]
        child = dict(spec)
        child.pop("robot_configs", None)
        child["output_dir"] = str(base_out / cfg_name)
        summary = _run_split(
            child,
            shifted_layouts,
            rb,
            tag=f"{spec.get('name', 'E3')}-{cfg_name}",
            config_name=cfg_name,
        )
        out["runs"].append({"config": cfg_name, "metrics": summary})

    (base_out / "shift.json").write_text(json.dumps(out, indent=2))
    plot_shift(out, base_out / "shift.png")
    return out


def load_spec(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
