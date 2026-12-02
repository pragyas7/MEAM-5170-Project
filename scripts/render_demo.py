#!/usr/bin/env python3
"""Render 3D MuJoCo demo GIFs and side-by-side comparison figures for the report/poster."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.layout_generator import load_split  # noqa: E402
from env.render_2d import render_layout_2d  # noqa: E402
from planner.symbolic import candidate_plans, naive_plan  # noqa: E402
from sim.render import render_rollout_gif, render_snapshot  # noqa: E402
from sim.verifier import verify_plan_mujoco  # noqa: E402


def _make_comparison_figure(
    left_img: Path,
    right_img: Path,
    left_title: str,
    right_title: str,
    left_caption: str,
    right_caption: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=160)
    for ax, img_p, title, cap, border in (
        (axes[0], left_img, left_title, left_caption, "#c4492c"),
        (axes[1], right_img, right_title, right_caption, "#2e7d5b"),
    ):
        ax.imshow(Image.open(img_p))
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")
        ax.text(
            0.5,
            -0.06,
            cap,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            wrap=True,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor=border, linewidth=1.2),
        )
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 3D MuJoCo demos and comparison figures")
    ap.add_argument("--out-dir", default="results/demos")
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--fps", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layouts = load_split(args.split, 20)

    # 1. Find a blocked_door layout where naive FAILS (box_collision) and oracle SUCCEEDS
    for lay in layouts:
        if lay.family != "blocked_door":
            continue
        np_plan = naive_plan(lay)
        rn = verify_plan_mujoco(lay, np_plan)
        best = None
        for _, p in candidate_plans(lay):
            ro = verify_plan_mujoco(lay, p)
            if ro.success:
                best = (p, ro)
                break
        if (not rn.success) and best is not None:
            o_plan, _ = best
            print(f"Rendering blocked_door case study: {lay.id}")
            render_layout_2d(lay, out_dir / "blocked_door_2d.png")
            render_snapshot(lay, out_dir / "blocked_door_iso.png", camera="iso")
            rn_gif = render_rollout_gif(
                lay,
                np_plan,
                out_dir / "blocked_door_naive.gif",
                camera="overview",
                fps=args.fps,
                png_path=out_dir / "blocked_door_naive_end.png",
            )
            ro_gif = render_rollout_gif(
                lay,
                o_plan,
                out_dir / "blocked_door_oracle.gif",
                camera="overview",
                fps=args.fps,
                png_path=out_dir / "blocked_door_oracle_end.png",
            )
            _make_comparison_figure(
                out_dir / "blocked_door_naive_end.png",
                out_dir / "blocked_door_oracle_end.png",
                f"Naive Symbolic PDDL — FAIL ({rn_gif.failure_reason})",
                f"Trajectory-Guided Plan — SUCCESS ({ro_gif.plan_length} steps)",
                f"PDDL-valid plan drives straight into wedged blocker ({rn_gif.failure_reason}, step {rn_gif.failed_step})",
                f"Clears doorway blocker to safe drop zone, then reaches goal (sim_t={ro_gif.sim_time:.1f}s)",
                out_dir / "case_blocked_door_3d.png",
            )
            break

    # 2. Find a no_turn alcove layout where oracle SUCCEEDS (shows arm extension + pull out of alcove)
    for lay in layouts:
        if lay.family != "no_turn":
            continue
        for _, p in candidate_plans(lay):
            ro = verify_plan_mujoco(lay, p)
            if ro.success:
                print(f"Rendering no_turn alcove case study: {lay.id}")
                render_layout_2d(lay, out_dir / "no_turn_2d.png")
                render_rollout_gif(
                    lay,
                    p,
                    out_dir / "no_turn_oracle.gif",
                    camera="overview",
                    fps=args.fps,
                    png_path=out_dir / "no_turn_oracle_end.png",
                )
                break
        else:
            continue
        break

    print(f"Done! Demos saved in {out_dir}")


if __name__ == "__main__":
    main()
