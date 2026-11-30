#!/usr/bin/env python3
"""Render publication-quality multi-panel qualitative figures for the report & poster."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.generator import load_split  # noqa: E402
from env.render import BG, PATH, render_layout  # noqa: E402
from opt.checker import check_plan  # noqa: E402
from opt.config import load_config  # noqa: E402
from planner.symbolic import direct_plan, symbolic_plan  # noqa: E402


def _combined_xy(steps) -> dict | None:
    xs, ys = [], []
    for step in steps:
        traj = getattr(step, "trajectory", None)
        if traj and traj.get("x"):
            xs.extend(traj["x"])
            ys.extend(traj["y"])
    return {"x": xs, "y": ys} if xs else None


def render_topology_gallery(out_path: Path) -> Path:
    id_layouts = load_split("test_id", 25)
    ood_layouts = load_split("test_ood", 25)
    picks = [
        ("test-ID · chain (2–3 rooms)", next(l for l in id_layouts if l.topology == "chain")),
        ("test-ID · L-shape (3 rooms)", next(l for l in id_layouts if l.topology == "l_shape")),
        ("test-OOD · 2×2 grid (4 rooms)", next(l for l in ood_layouts if l.topology == "grid")),
        ("test-OOD · star (5 rooms)", next(l for l in ood_layouts if l.topology == "star")),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=160)
    fig.patch.set_facecolor(BG)
    for ax, (label, layout) in zip(axes.flat, picks):
        render_layout(layout, ax=ax, title=f"{label} · seed {layout.seed}", show_goal=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_blocked_comparison(out_path: Path) -> Path:
    cfg = load_config(ROOT / "configs" / "optimizer_default.json").model_copy(update={"polish": False})
    chosen = None
    for layout in load_split("test_id", 30):
        r_naive = check_plan(layout, direct_plan(layout), cfg, store_trajectories=True)
        r_oracle = check_plan(layout, symbolic_plan(layout), cfg, store_trajectories=True)
        if (not r_naive.success) and r_naive.failure_reason == "collision" and r_oracle.success:
            chosen = (layout, r_naive, r_oracle)
            break
    assert chosen is not None, "no blocked comparison seed found"
    layout, r_naive, r_oracle = chosen
    end_state = r_oracle.steps[-1].end_state if r_oracle.steps else layout.state

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=160)
    fig.patch.set_facecolor(BG)
    render_layout(
        layout,
        layout.state,
        trajectory=_combined_xy(r_naive.steps),
        ax=axes[0],
        title=f"Naive (FAIL: {r_naive.failure_reason}) · seed {layout.seed}",
        show_goal=True,
    )
    axes[0].text(
        0.02,
        0.03,
        f"Rejected step {r_naive.failed_step}: {r_naive.message[:78]}",
        transform=axes[0].transAxes,
        fontsize=7.5,
        color="#8b1e1e",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdecea", edgecolor="#c4492c", alpha=0.92),
    )
    render_layout(
        layout,
        end_state,
        trajectory=_combined_xy(r_oracle.steps),
        ax=axes[1],
        title=f"Symbolic Oracle / Repaired (SUCCESS, {r_oracle.plan_length} steps)",
        show_goal=True,
    )
    axes[1].text(
        0.02,
        0.03,
        f"Unblocks door first · cost={r_oracle.total_cost:.1f}, calls={r_oracle.optimizer_calls}",
        transform=axes[1].transAxes,
        fontsize=7.5,
        color="#1d4d2e",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eaf6ee", edgecolor="#3f7d5a", alpha=0.92),
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_capability_shift_case(out_path: Path) -> Path:
    cfg_a = load_config(ROOT / "configs" / "optimizer_default.json").model_copy(update={"polish": False})
    cfg_b = load_config(ROOT / "configs" / "optimizer_tight.json").model_copy(update={"polish": False})
    chosen = None
    for layout in load_split("test_id", 30):
        plan = symbolic_plan(layout)
        ra = check_plan(layout, plan, cfg_a, store_trajectories=True)
        rb = check_plan(layout, plan, cfg_b, store_trajectories=True)
        if ra.success and (not rb.success) and rb.failure_reason == "push_infeasible":
            chosen = (layout, ra, rb)
            break
    assert chosen is not None, "no capability shift seed found"
    layout, ra, rb = chosen
    end_a = ra.steps[-1].end_state if ra.steps else layout.state

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=160)
    fig.patch.set_facecolor(BG)
    render_layout(
        layout,
        end_a,
        trajectory=_combined_xy(ra.steps),
        ax=axes[0],
        title=f"Config A (F_max={cfg_a.max_push_force:.0f} N): SUCCESS · seed {layout.seed}",
        show_goal=True,
    )
    axes[0].text(
        0.02,
        0.03,
        f"v_max={cfg_a.v_max}, w_max={cfg_a.w_max}, R_min={cfg_a.min_turn_radius} · cost={ra.total_cost:.1f}",
        transform=axes[0].transAxes,
        fontsize=7.5,
        color="#1d4d2e",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eaf6ee", edgecolor="#3f7d5a", alpha=0.92),
    )
    render_layout(
        layout,
        layout.state,
        trajectory=_combined_xy(rb.steps),
        ax=axes[1],
        title=f"Config B (F_max={cfg_b.max_push_force:.1f} N): FAIL ({rb.failure_reason})",
        show_goal=True,
    )
    axes[1].text(
        0.02,
        0.03,
        rb.message[:86],
        transform=axes[1].transAxes,
        fontsize=7.5,
        color="#8b1e1e",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdecea", edgecolor="#c4492c", alpha=0.92),
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render poster/report qualitative case-study figures")
    parser.add_argument("--out", default=str(ROOT / "results" / "demos"))
    args = parser.parse_args()
    out = Path(args.out)
    for fn, fname in (
        (render_topology_gallery, "case_id_vs_ood_gallery.png"),
        (render_blocked_comparison, "case_blocked_comparison.png"),
        (render_capability_shift_case, "case_capability_shift.png"),
    ):
        p = fn(out / fname)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
