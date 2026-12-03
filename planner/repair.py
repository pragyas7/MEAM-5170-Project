"""Iterative in-context feedback repair loop (PDDL + MuJoCo rollout diagnostics)."""
from __future__ import annotations

import time
from typing import Callable

from env.models import Layout
from env.pddl import layout_to_symbolic, scenario_record
from planner.generate_plans import generate_plan
from planner.validator import validate_plan


def run_llm_with_repair(
    client,
    layout: Layout,
    verify_fn: Callable[[Layout, list[list[str]]], object],
    *,
    K: int = 3,
    fewshot: bool = True,
    physics_hint: bool = True,
    include_domain: bool = True,
    reveal_narrow: bool = False,
):
    """Run up to `K` rounds of LLM CoT generation + MuJoCo verification with failure feedback."""
    sc = scenario_record(layout, reveal_narrow=reveal_narrow)
    sym = layout_to_symbolic(layout, reveal_narrow=reveal_narrow)
    history: list[dict] = []
    t0 = time.perf_counter()
    total_sim_calls = 0
    last_result = None
    last_raw = ""

    for attempt in range(1, max(1, K) + 1):
        gen = generate_plan(
            client,
            sc,
            history=history if history else None,
            fewshot=fewshot,
            physics_hint=physics_hint,
            include_domain=include_domain,
        )
        last_raw = gen["raw"]
        if gen["parse_errors"] or not gen["plan"]:
            err_msg = "; ".join(gen["parse_errors"]) if gen["parse_errors"] else "empty <plan> block"
            extra = ""
            if gen["plan"]:
                v = validate_plan(sym, gen["plan"])
                if not v.ok:
                    extra = f"\n{v.message}"
            from sim.verifier import RolloutResult

            last_result = RolloutResult(
                success=False,
                pddl_valid=False,
                failure_reason="malformed_plan",
                failed_step=0,
                message=f"Parse error: {err_msg}{extra}",
                total_cost=0.0,
                sim_time=0.0,
                wall_time=time.perf_counter() - t0,
                sim_calls=total_sim_calls,
                plan_length=len(gen["plan"]),
                attempts=attempt,
                plan=gen["plan"],
                raw_response=last_raw,
            )
            history.append({"response": last_raw, "feedback": last_result.message})
            continue

        res = verify_fn(layout, gen["plan"])
        total_sim_calls += res.sim_calls
        res.attempts = attempt
        res.sim_calls = total_sim_calls
        res.wall_time = time.perf_counter() - t0
        res.raw_response = last_raw
        last_result = res
        if res.success:
            return res
        history.append({"response": last_raw, "feedback": res.feedback_text()})

    assert last_result is not None
    last_result.wall_time = time.perf_counter() - t0
    last_result.sim_calls = total_sim_calls
    return last_result
