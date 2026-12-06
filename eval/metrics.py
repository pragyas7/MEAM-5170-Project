"""Aggregate per-layout PDDL + MuJoCo rollout records into summary metrics with 95% Wilson CIs and McNemar tests."""
from __future__ import annotations

import math
from collections import Counter


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval `(low, high)` for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def mcnemar_exact_p(records_a: list[dict], records_b: list[dict]) -> dict:
    """Exact two-sided McNemar binomial test on paired layout outcomes (`id` matched)."""
    map_a = {r["id"]: bool(r["success"]) for r in records_a}
    map_b = {r["id"]: bool(r["success"]) for r in records_b}
    common = sorted(set(map_a) & set(map_b))
    n10 = sum(1 for k in common if map_a[k] and not map_b[k])
    n01 = sum(1 for k in common if not map_a[k] and map_b[k])
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        lo = min(n10, n01)
        tail = sum(math.comb(n_disc, k) for k in range(lo + 1)) / (2.0**n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {"n_paired": len(common), "a_only": n10, "b_only": n01, "p_value": round(p_val, 6)}


def summarize(records: list[dict], *, name: str, split: str, planner: str) -> dict:
    n = len(records)
    if n == 0:
        return {
            "name": name,
            "split": split,
            "planner": planner,
            "n": 0,
            "successes": 0,
            "success_rate": 0.0,
            "success_ci95": [0.0, 0.0],
            "pddl_valid_rate": 0.0,
            "pddl_valid_ci95": [0.0, 0.0],
            "mean_sim_calls": 0.0,
            "mean_plan_length": 0.0,
            "mean_cost_success": None,
            "mean_sim_time_success": None,
            "mean_wall_time": 0.0,
            "mean_attempts": 0.0,
            "failure_counts": {},
            "by_family": {},
        }

    succ = [r for r in records if r["success"]]
    pddl_ok = [r for r in records if r.get("pddl_valid")]
    fail_counts = Counter(r["failure_reason"] or "unknown" for r in records if not r["success"])

    by_fam: dict[str, list[dict]] = {}
    for r in records:
        by_fam.setdefault(r.get("family", "unknown"), []).append(r)

    fam_summary = {
        fam: {
            "n": len(rows),
            "successes": sum(1 for x in rows if x["success"]),
            "success_rate": round(sum(1 for x in rows if x["success"]) / len(rows), 4),
            "success_ci95": list(wilson_ci(sum(1 for x in rows if x["success"]), len(rows))),
            "pddl_valid_rate": round(sum(1 for x in rows if x.get("pddl_valid")) / len(rows), 4),
        }
        for fam, rows in sorted(by_fam.items())
    }

    return {
        "name": name,
        "split": split,
        "planner": planner,
        "n": n,
        "successes": len(succ),
        "success_rate": len(succ) / n,
        "success_ci95": list(wilson_ci(len(succ), n)),
        "pddl_valid_rate": len(pddl_ok) / n,
        "pddl_valid_ci95": list(wilson_ci(len(pddl_ok), n)),
        "mean_sim_calls": sum(r.get("sim_calls", 0) for r in records) / n,
        "mean_plan_length": sum(r.get("plan_length", 0) for r in records) / n,
        "mean_cost_success": (sum(r["total_cost"] for r in succ) / len(succ)) if succ else None,
        "mean_sim_time_success": (sum(r["sim_time"] for r in succ) / len(succ)) if succ else None,
        "mean_wall_time": sum(r.get("wall_time", 0.0) for r in records) / n,
        "mean_attempts": sum(r.get("attempts", 1) for r in records) / n,
        "failure_counts": dict(fail_counts),
        "by_family": fam_summary,
    }
