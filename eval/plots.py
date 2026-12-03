"""Publication-ready matplotlib plots with zero legend overlap and distinct colors."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Distinct 8-color palette (high contrast, no near-duplicate purples/blues)
COLORS = [
    "#c4492c",  # terracotta red
    "#1d4e89",  # deep navy
    "#2e7d5b",  # forest green
    "#d9822b",  # amber orange
    "#7b4b94",  # royal purple
    "#208aae",  # cyan teal
    "#8c564b",  # chestnut brown
    "#4a5568",  # slate grey
]

DISPLAY_NAMES = {"oracle": "search_oracle"}


def _disp(names: list[str]) -> list[str]:
    return [DISPLAY_NAMES.get(n, n) for n in names]


def plot_planner_bars(summary: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    planners = list(summary["planners"].keys())
    succ = [summary["planners"][p]["success_rate"] for p in planners]
    pddl = [summary["planners"][p]["pddl_valid_rate"] for p in planners]
    x = np.arange(len(planners))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(max(9.0, 1.15 * len(planners) + 3.5), 4.0), dpi=160)

    axes[0].bar(x - w / 2, pddl, w, label="PDDL valid", color="#8fb3d9")
    axes[0].bar(x + w / 2, succ, w, label="MuJoCo physics pass", color="#1d4e89")
    axes[0].set_xticks(x, _disp(planners))
    axes[0].set_ylim(0, 1.18)
    axes[0].set_ylabel("Rate")
    axes[0].set_title(f"{summary.get('name', '')} · {summary.get('split', '')} (n={summary.get('n', '')})")
    axes[0].legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))

    calls = [summary["planners"][p]["mean_sim_calls"] for p in planners]
    axes[1].bar(x, calls, width=0.6, color=[COLORS[i % len(COLORS)] for i in range(len(planners))])
    axes[1].set_xticks(x, _disp(planners))
    axes[1].set_ylabel("Mean MuJoCo step calls")
    axes[1].set_title("Simulator Calls per Layout")

    for ax in axes:
        ax.tick_params(axis="x", labelrotation=22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_failures(summary: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    planners = list(summary["planners"].keys())
    reasons: list[str] = []
    for p in planners:
        for r in summary["planners"][p].get("failure_counts", {}):
            if r not in reasons:
                reasons.append(r)
    if not reasons:
        reasons = ["(none)"]

    x = np.arange(len(planners))
    bottoms = np.zeros(len(planners))
    fig, ax = plt.subplots(figsize=(max(8.2, 1.1 * len(planners) + 2.5), 4.2), dpi=160)
    for i, reason in enumerate(reasons):
        heights = [
            summary["planners"][p].get("failure_counts", {}).get(reason, 0) if reason != "(none)" else 0
            for p in planners
        ]
        ax.bar(x, heights, bottom=bottoms, width=0.64, label=reason, color=COLORS[i % len(COLORS)])
        bottoms = bottoms + np.asarray(heights, dtype=float)

    ax.set_xticks(x, _disp(planners))
    ax.tick_params(axis="x", labelrotation=22)
    ax.set_ylabel("Failed layouts")
    ax.set_title(f"Failure Breakdown · {summary.get('name', '')}")
    ax.set_ylim(0, max(1.0, float(bottoms.max()) * 1.28))
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=min(4, len(reasons)), bbox_to_anchor=(0.5, 1.02))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_id_ood(id_summary: dict, ood_summary: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    planners = [p for p in id_summary["planners"] if p in ood_summary["planners"]]
    x = np.arange(len(planners))
    w = 0.36
    r_id = [id_summary["planners"][p]["success_rate"] for p in planners]
    r_ood = [ood_summary["planners"][p]["success_rate"] for p in planners]

    fig, ax = plt.subplots(figsize=(max(8.0, 1.15 * len(planners) + 2.2), 4.2), dpi=160)
    ax.bar(x - w / 2, r_id, w, label="E1: test-ID (2–3 rooms)", color="#1d4e89")
    ax.bar(x + w / 2, r_ood, w, label="E2: test-OOD (4–5 rooms + multi)", color="#c4492c")
    ax.set_xticks(x, _disp(planners))
    ax.tick_params(axis="x", labelrotation=22)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("MuJoCo Success Rate")
    ax.set_title("Q1: In-Distribution vs. Held-Out Generalization")
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_shift(shift_summary: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs = shift_summary.get("runs") or []
    if not runs:
        return path
    planners: list[str] = []
    for run in runs:
        for p in run["metrics"].get("planners", {}):
            if p not in planners:
                planners.append(p)
    if not planners:
        return path

    n_cfg = len(runs)
    x = np.arange(len(planners))
    w = min(0.36, 0.72 / max(1, n_cfg))
    cfg_colors = ["#2e7d5b", "#d9822b", "#1d4e89"]

    fig, ax = plt.subplots(figsize=(max(8.0, 1.15 * len(planners) + 2.2), 4.2), dpi=160)
    for idx, run in enumerate(runs):
        label = f"Robot Config {run['config']}"
        rates = [
            run["metrics"]["planners"][p]["success_rate"] if p in run["metrics"]["planners"] else 0.0
            for p in planners
        ]
        offset = (idx - (n_cfg - 1) / 2.0) * w
        ax.bar(x + offset, rates, w, label=label, color=cfg_colors[idx % len(cfg_colors)])

    ax.set_xticks(x, _disp(planners))
    ax.tick_params(axis="x", labelrotation=22)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("MuJoCo Success Rate")
    ax.set_title("Q2: Robot Capability Shift (with_robot Config A vs. Config B)")
    ax.legend(frameon=False, loc="upper center", ncol=n_cfg, bbox_to_anchor=(0.5, 1.02))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
