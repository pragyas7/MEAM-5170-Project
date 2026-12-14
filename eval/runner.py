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
import time
from pathlib import Path

from env.layout_generator import load_split, with_robot
from env.models import Layout, RobotSpec
from eval.metrics import summarize
from eval.plots import plot_failures, plot_planner_bars, plot_shift
from planner.generate_plans import LLMError, build_client
from planner.hierarchical import candidate_macro_plans, run_hier_llm, verify_macro_plan
from planner.repair import run_llm_with_repair
from planner.symbolic import candidate_plans, naive_plan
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
    planner_mode: str = "hierarchical",
    tuned_fewshot: bool = True,
    seed_attempt: RolloutResult | None = None,
) -> RolloutResult:
    sim_cfg = sim_cfg or SimConfig()
    t0 = time.perf_counter()

    if planner == "naive":
        plan = naive_plan(layout)
        res = verify_plan_mujoco(layout, plan, sim_cfg)
        res.wall_time = time.perf_counter() - t0
        return res

    if planner == "oracle":
        best: RolloutResult | None = None
        first_valid: RolloutResult | None = None
        first: RolloutResult | None = None
        total_calls = 0
        if planner_mode == "hierarchical":
            cands = [(tag, mp) for tag, mp in candidate_macro_plans(layout) if not tag.startswith("naive_")]
            for idx, (_, mp) in enumerate(cands):
                r = verify_macro_plan(layout, mp, sim_cfg)
                total_calls += r.sim_calls
                if first is None:
                    first = r
                if r.pddl_valid and first_valid is None:
                    first_valid = r
                if r.success and (best is None or r.total_cost < best.total_cost):
                    best = r
                    best.attempts = idx + 1
        else:
            cands = candidate_plans(layout)
            for idx, (_, plan) in enumerate(cands):
                r = verify_plan_mujoco(layout, plan, sim_cfg)
                total_calls += r.sim_calls
                if first is None:
                    first = r
                if r.pddl_valid and first_valid is None:
                    first_valid = r
                if r.success and (best is None or r.total_cost < best.total_cost):
                    best = r
                    best.attempts = idx + 1
        out = best or first_valid or first or RolloutResult(
            success=False,
            pddl_valid=False,
            failure_reason="pddl_invalid",
            message="no symbolic candidates found",
        )
        out.sim_calls = total_calls
        out.wall_time = time.perf_counter() - t0
        return out

    if planner == "llm":
        if planner_mode == "hierarchical":
            return run_hier_llm(client, layout, K=1, fewshot=True, sim_cfg=sim_cfg)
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
        if planner_mode == "hierarchical":
            return run_hier_llm(client, layout, K=K, fewshot=True, sim_cfg=sim_cfg, seed_attempt=seed_attempt)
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
        if planner_mode == "hierarchical":
            return run_hier_llm(client, layout, K=rounds, fewshot=tuned_fewshot, sim_cfg=sim_cfg, seed_attempt=seed_attempt)
        return run_llm_with_repair(
            client,
            layout,
            lambda lay, p: verify_plan_mujoco(lay, p, sim_cfg),
            K=rounds,
            fewshot=False,  # Matches exact CoT SFT/DPO training prompt!
            physics_hint=True,
            reveal_narrow=reveal_narrow,
        )

    raise ValueError(f"Unknown planner {planner!r}")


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
    planner_mode = str(spec.get("planner_mode", "hierarchical"))
    tuned_fewshot = bool(spec.get("tuned_fewshot", planner_mode == "hierarchical"))
    max_tokens = int(spec.get("max_tokens", 512 if planner_mode == "hierarchical" else 1200))
    temperature = float(spec.get("temperature", 0.0))
    out_dir = Path(spec.get("output_dir", f"results/{tag}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sim_cfg = SimConfig()

    base_client = None
    llm_err = None
    any_llm = False
    if any(p.startswith("llm") for p in planners):
        try:
            base_client = build_client(
                spec.get("llm_provider", "auto"),
                model=spec.get("model"),
                base_url=spec.get("base_url"),
                max_tokens=max_tokens,
                temperature=temperature,
            )
            any_llm = True
        except LLMError as exc:
            llm_err = str(exc)

    by_planner: dict[str, list[dict]] = {}
    k1_cache: dict[tuple[str, str | None], list[RolloutResult]] = {}
    skipped: list[dict] = []
    active_adapter_path: str | None = None
    active_adapter_client = None

    try:
        for name in planners:
            client = None
            adapter: str | None = None
            if name.startswith("llm"):
                if base_client is None:
                    skipped.append({"planner": name, "reason": llm_err})
                    continue
                client = base_client
            elif name.startswith("tuned"):
                adapter = _adapter_for(name, spec)
                if not adapter or not Path(adapter).exists():
                    skipped.append({"planner": name, "reason": f"missing adapter {adapter}"})
                    continue
                if adapter != active_adapter_path:
                    if base_client is not None and not any(p.startswith("llm") for p in planners[planners.index(name) :]):
                        _release_client(base_client)
                        base_client = None
                    _release_client(active_adapter_client)
                    active_adapter_client = None
                    active_adapter_path = None
                    try:
                        active_adapter_client = build_client(
                            spec.get("tuned_provider", "hf"),
                            model=spec.get("tuned_model") or spec.get("model"),
                            adapter=adapter,
                            max_tokens=max_tokens,
                            temperature=temperature,
                        )
                        active_adapter_path = adapter
                        any_llm = True
                    except Exception as exc:
                        skipped.append({"planner": name, "reason": str(exc)})
                        continue
                client = active_adapter_client

            seed_list = None
            if temperature == 0.0 and planner_mode == "hierarchical" and name.endswith("_repair"):
                seed_list = k1_cache.get((name[: -len("_repair")], adapter))

            records: list[dict] = []
            raw_results: list[RolloutResult] = []
            for idx, lay in enumerate(layouts):
                seed_res = seed_list[idx] if seed_list is not None else None
                res = run_one(
                    lay,
                    name,
                    sim_cfg,
                    K=K,
                    client=client,
                    planner_mode=planner_mode,
                    tuned_fewshot=tuned_fewshot,
                    seed_attempt=seed_res,
                )
                raw_results.append(res)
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
            if temperature == 0.0 and planner_mode == "hierarchical" and not name.endswith("_repair"):
                k1_cache[(name, adapter)] = raw_results
            by_planner[name] = records
    finally:
        _release_client(active_adapter_client)
        _release_client(base_client)

    summary = {
        "name": spec.get("name", tag),
        "split": split,
        "n": n,
        "planner_mode": planner_mode,
        "model": spec.get("model"),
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
    layouts = load_split(spec["split"], int(spec["n"]), robot=robot, seed=spec.get("seed"))
    return _run_split(spec, layouts, robot, tag=spec.get("name", "exp"))


def _run_shift(spec: dict) -> dict:
    """E3: Re-derive the EXACT SAME layouts under Config A and Config B using `with_robot()`."""
    base_out = Path(spec.get("output_dir", "results/e3"))
    base_out.mkdir(parents=True, exist_ok=True)
    # Generate base layouts once under the first robot config, then apply `with_robot()` for every config!
    cfg_items = list(spec["robot_configs"].items())
    first_robot = load_robot_config(cfg_items[0][1])
    base_layouts = load_split(spec["split"], int(spec["n"]), robot=first_robot, seed=spec.get("seed"))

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
