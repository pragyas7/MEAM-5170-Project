"""Aggregate per-layout PDDL + MuJoCo rollout records into summary metrics."""
from __future__ import annotations

from collections import Counter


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
            "pddl_valid_rate": 0.0,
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
        "pddl_valid_rate": len(pddl_ok) / n,
        "mean_sim_calls": sum(r.get("sim_calls", 0) for r in records) / n,
        "mean_plan_length": sum(r.get("plan_length", 0) for r in records) / n,
        "mean_cost_success": (sum(r["total_cost"] for r in succ) / len(succ)) if succ else None,
        "mean_sim_time_success": (sum(r["sim_time"] for r in succ) / len(succ)) if succ else None,
        "mean_wall_time": sum(r.get("wall_time", 0.0) for r in records) / n,
        "mean_attempts": sum(r.get("attempts", 1) for r in records) / n,
        "failure_counts": dict(fail_counts),
        "by_family": fam_summary,
    }
