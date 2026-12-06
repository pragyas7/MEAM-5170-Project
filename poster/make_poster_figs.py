#!/usr/bin/env python3
"""Generate cohesive 2-color editorial vector PDFs + clean cropped 3D renders for 40x30 poster."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "poster" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

# Strict 2-color editorial palette: Deep Penn Navy + Penn Crimson + Neutral Slates
NAVY = "#0F2547"
CRIMSON = "#A61C3C"
SLATE_DARK = "#475569"
SLATE_MID = "#94A3B8"
SLATE_LIGHT = "#CBD5E1"
INK = "#0F172A"
GRID = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.edgecolor": SLATE_LIGHT,
        "axes.linewidth": 1.2,
        "xtick.color": INK,
        "ytick.color": SLATE_DARK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def crop_3d_assets() -> None:
    """Crop baked-in tiny text off case_blocked_door_3d.png and black sky off blocked_door_iso.png."""
    # 1. case_blocked_door_3d.png -> split cleanly into left (naive) & right (ours) with no baked text
    im = Image.open(ROOT / "results/demos/case_blocked_door_3d.png")
    w, h = im.size
    # Trim top title (~6%) and bottom pill (~8%)
    y0, y1 = int(h * 0.065), int(h * 0.905)
    left = im.crop((int(w * 0.01), y0, int(w * 0.492), y1))
    right = im.crop((int(w * 0.508), y0, int(w * 0.99), y1))
    left.save(OUT / "case_naive_3d.png")
    right.save(OUT / "case_ours_3d.png")

    # 2. blocked_door_iso.png -> trim black horizon band at top (~18%)
    iso = Image.open(ROOT / "results/demos/blocked_door_iso.png")
    iw, ih = iso.size
    iso_crop = iso.crop((0, int(ih * 0.175), iw, ih))
    iso_crop.save(OUT / "robot_iso_clean.png")


def _style_ax(ax, ymax: float) -> None:
    ax.set_ylim(0, ymax)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=13.5)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.grid(axis="y", linestyle="-", alpha=0.7, color=GRID, linewidth=1.1)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{int(round(100 * y))}%"))


def _labels(ax, bars, *, hi_idx: int | None = None, dy: float = 0.02, fs: float = 12.5) -> None:
    for i, b in enumerate(bars):
        h = b.get_height()
        if h < 0.005:
            continue
        hi = hi_idx is not None and i == hi_idx
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            h + dy,
            f"{100.0 * h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=fs + (1.0 if hi else 0.0),
            fontweight="bold" if hi else "normal",
            color=CRIMSON if hi else INK,
        )


def make_flat_vs_hier(e1: dict, e1_flat: dict) -> None:
    cats = [
        "Flat PDDL\n0-shot",
        "Hier CoT\n0-shot",
        "Hier CoT\n+ Repair",
        "Hier SFT\n1-shot",
        "Hier SFT\n+ Repair\n(Ours)",
    ]
    pddl = [
        e1_flat["planners"]["llm"]["pddl_valid_rate"],
        e1["planners"]["llm"]["pddl_valid_rate"],
        e1["planners"]["llm_repair"]["pddl_valid_rate"],
        e1["planners"]["tuned_A"]["pddl_valid_rate"],
        e1["planners"]["tuned_A_repair"]["pddl_valid_rate"],
    ]
    succ = [
        e1_flat["planners"]["llm"]["success_rate"],
        e1["planners"]["llm"]["success_rate"],
        e1["planners"]["llm_repair"]["success_rate"],
        e1["planners"]["tuned_A"]["success_rate"],
        e1["planners"]["tuned_A_repair"]["success_rate"],
    ]

    x = np.arange(len(cats))
    w = 0.37
    fig, ax = plt.subplots(figsize=(10.2, 4.3))
    b1 = ax.bar(x - w / 2, pddl, w, label="Symbolic PDDL Valid", color=SLATE_LIGHT, zorder=3)
    b2 = ax.bar(x + w / 2, succ, w, label="3D MuJoCo Success", color=NAVY, zorder=3)
    b2[-1].set_color(CRIMSON)
    _labels(ax, b1, fs=11.0)
    _labels(ax, b2, hi_idx=4, fs=11.0)

    ax.set_xticks(x, cats, fontsize=12.5, fontweight="bold")
    ax.set_ylabel("E1 Rate", fontsize=14, fontweight="bold", labelpad=8)
    ax.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.13), fontsize=13.5)
    _style_ax(ax, ymax=1.18)
    fig.tight_layout()
    fig.savefig(OUT / "flat_vs_hier.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "poster/drop_in_pngs/fig_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_q1_id_ood(e1: dict, e2: dict) -> None:
    planners = ["naive", "oracle", "llm", "llm_repair", "tuned_A", "tuned_A_repair"]
    xlabels = ["Naive\nPDDL", "Search\nOracle", "LLM\n0-shot", "LLM\nRepair", "Tuned-A\n1-shot", "Tuned-A\nRepair\n(Ours)"]
    x = np.arange(len(planners))
    w = 0.37
    r1 = [e1["planners"][p]["success_rate"] for p in planners]
    r2 = [e2["planners"][p]["success_rate"] for p in planners]

    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    b1 = ax.bar(x - w / 2, r1, w, label=f"E1: In-Distribution (2–3 rooms, n={e1['n']})", color=NAVY, zorder=3)
    b2 = ax.bar(x + w / 2, r2, w, label=f"E2: Unseen OOD (4–5 rooms + 2-box, n={e2['n']})", color=CRIMSON, zorder=3)
    _labels(ax, b1, hi_idx=5, fs=11.0)
    _labels(ax, b2, hi_idx=5, fs=11.0)

    ax.set_xticks(x, xlabels, fontsize=12.5, fontweight="bold")
    ax.set_ylabel("MuJoCo Success", fontsize=14, fontweight="bold", labelpad=8)
    ax.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.13), fontsize=12.5)
    _style_ax(ax, ymax=1.12)
    fig.tight_layout()
    fig.savefig(OUT / "q1_id_ood.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "poster/drop_in_pngs/fig_q1_id_ood.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_q2_shift(e3: dict) -> None:
    runs = {r["config"]: r["metrics"] for r in e3["runs"]}
    rA, rB = runs["A"], runs["B"]
    planners = ["naive", "oracle", "llm", "tuned_A", "tuned_A_repair", "tuned_B", "tuned_B_repair"]
    xlabels = ["Naive", "Search\nOracle", "LLM\n0-shot", "Tuned-A\n1-shot", "Tuned-A\nRepair", "Tuned-B\n1-shot", "Tuned-B\nRepair\n(Ours)"]
    x = np.arange(len(planners))
    w = 0.37
    vA = [rA["planners"][p]["success_rate"] for p in planners]
    vB = [rB["planners"][p]["success_rate"] for p in planners]

    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    b1 = ax.bar(x - w / 2, vA, w, label=f"Config A: Lifter (7.0 kg grasp, 30 N push, n={rA['n']})", color=NAVY, zorder=3)
    b2 = ax.bar(x + w / 2, vB, w, label=f"Config B: Pusher (3.5 kg grasp, 48 N push, n={rB['n']})", color=SLATE_MID, zorder=3)
    b2[4].set_color(CRIMSON)
    b2[6].set_color(CRIMSON)
    _labels(ax, b1, fs=10.5)
    _labels(ax, b2, hi_idx=6, fs=10.5)

    ax.set_xticks(x, xlabels, fontsize=11.8, fontweight="bold")
    ax.set_ylabel("MuJoCo Success", fontsize=14, fontweight="bold", labelpad=8)
    ax.legend(frameon=False, loc="upper left", ncol=1, bbox_to_anchor=(0.0, 1.23), fontsize=12.5)
    _style_ax(ax, ymax=1.10)
    fig.tight_layout()
    fig.savefig(OUT / "q2_shift.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "poster/drop_in_pngs/fig_q2_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    (ROOT / "poster/drop_in_pngs").mkdir(parents=True, exist_ok=True)
    crop_3d_assets()
    e1 = json.loads((ROOT / "results/e1_mlx/metrics.json").read_text())
    e2 = json.loads((ROOT / "results/e2_mlx/metrics.json").read_text())
    e3 = json.loads((ROOT / "results/e3_mlx/shift.json").read_text())
    e1_flat = json.loads((ROOT / "results/e1_flat_mlx/metrics.json").read_text())

    make_flat_vs_hier(e1, e1_flat)
    make_q1_id_ood(e1, e2)
    make_q2_shift(e3)
    print("Generated cohesive 2-color editorial figures + 300-DPI PNGs in", OUT)


if __name__ == "__main__":
    main()
