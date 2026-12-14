"""Clean 2D schematic renderer for layouts, waypoint graphs, and robot/box poses."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from env.models import Layout, SceneState


def render_layout_2d(
    layout: Layout,
    path: str | Path | None = None,
    *,
    state: SceneState | None = None,
    arm_extended: bool = False,
    title: str | None = None,
    ax=None,
):
    state = state or layout.state
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=140)
    else:
        fig = ax.figure

    ax.set_facecolor("#f3f1eb")
    for r in layout.rooms:
        ax.add_patch(patches.Rectangle((r.x, r.y), r.w, r.h, facecolor="#eaf0f6", edgecolor="none", zorder=1))
        ax.text(r.center[0], r.center[1] + 0.35, r.name, ha="center", va="center", fontsize=8, color="#52606d", zorder=2)

    for d in layout.doorways:
        ax.add_patch(patches.Rectangle((d.x, d.y), d.w, d.h, facecolor="#e7efe2", edgecolor="none", zorder=1))
        if d.has_door:
            if d.axis == "x":
                mx = d.x + d.w / 2
                ax.plot([mx, mx], [d.y, d.y + d.h], color="#8c4a27", linewidth=2.6, zorder=4)
            else:
                my = d.y + d.h / 2
                ax.plot([d.x, d.x + d.w], [my, my], color="#8c4a27", linewidth=2.6, zorder=4)
            if d.button_pose is not None:
                ax.scatter([d.button_pose.x], [d.button_pose.y], s=28, marker="s", color="#d63031", zorder=5)

    for fr in layout.floor_regions:
        fc = "#bfe6f7" if fr.surface == "ice" else "#d9b99b"
        ec = "#4aa3c7" if fr.surface == "ice" else "#9c6b43"
        ax.add_patch(
            patches.Rectangle(
                (fr.x, fr.y), fr.w, fr.h, facecolor=fc, edgecolor=ec, linestyle=":", linewidth=1.1, alpha=0.65, zorder=1.5
            )
        )

    for a in layout.alcoves:
        ax.add_patch(patches.Rectangle((a.gap.x, a.gap.y), a.gap.w, a.gap.h, facecolor="#f4ebd9", edgecolor="none", zorder=1))
        ax.add_patch(patches.Rectangle((a.x, a.y), a.w, a.h, facecolor="#f4ebd9", edgecolor="none", zorder=1))

    for z in layout.zones:
        ax.add_patch(
            patches.Rectangle(
                (z.x, z.y), z.w, z.h, facecolor="#d9ead3", edgecolor="#3f7d5a", linestyle="--", linewidth=1.2, zorder=2
            )
        )

    for w in layout.walls:
        if abs(w.x1 - w.x2) < 1e-6:
            ax.add_patch(
                patches.Rectangle(
                    (w.x1 - w.thickness / 2, min(w.y1, w.y2)),
                    w.thickness,
                    abs(w.y2 - w.y1),
                    facecolor="#243442",
                    edgecolor="none",
                    zorder=3,
                )
            )
        else:
            ax.add_patch(
                patches.Rectangle(
                    (min(w.x1, w.x2), w.y1 - w.thickness / 2),
                    abs(w.x2 - w.x1),
                    w.thickness,
                    facecolor="#243442",
                    edgecolor="none",
                    zorder=3,
                )
            )

    wp_map = {w.name: w for w in layout.waypoints}
    for e in layout.edges:
        a, b = wp_map[e.a], wp_map[e.b]
        ax.plot([a.x, b.x], [a.y, b.y], color="#9aa5b1", linewidth=0.9, alpha=0.65, zorder=3)

    nt = set(layout.no_turn)
    nta = set(layout.no_turn_arm)
    for w in layout.waypoints:
        if w.name in nt:
            color = "#c4492c"
        elif w.name in nta:
            color = "#d9822b"
        else:
            color = "#3b6ea5"
        ax.scatter([w.x], [w.y], s=18, color=color, zorder=4)
        ax.text(w.x + 0.06, w.y + 0.06, w.name, fontsize=6, color="#334e68", zorder=5)

    # Boxes
    for b in state.boxes:
        c, s = math.cos(b.pose.theta), math.sin(b.pose.theta)
        corners = np.array(
            [
                [-b.sx / 2, -b.sy / 2],
                [b.sx / 2, -b.sy / 2],
                [b.sx / 2, b.sy / 2],
                [-b.sx / 2, b.sy / 2],
            ]
        )
        rot = np.array([[c, -s], [s, c]])
        pts = corners @ rot.T + np.array([b.pose.x, b.pose.y])
        face = "#c4492c" if b.fragile else ("#4a6fa5" if b.mu < 0.35 else ("#7a5195" if b.mass >= 4.0 else "#d48a3b"))
        ax.add_patch(patches.Polygon(pts, closed=True, facecolor=face, edgecolor="#1f2933", linewidth=1.2, alpha=0.85, zorder=6))
        ax.text(b.pose.x, b.pose.y, b.name, ha="center", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=7)

    # Robot rectangular base + optional arm
    rb = layout.robot
    r = state.robot
    c, s = math.cos(r.theta), math.sin(r.theta)
    rot = np.array([[c, -s], [s, c]])
    base = np.array(
        [
            [-rb.length / 2, -rb.width / 2],
            [rb.length / 2, -rb.width / 2],
            [rb.length / 2, rb.width / 2],
            [-rb.length / 2, rb.width / 2],
        ]
    )
    pts = base @ rot.T + np.array([r.x, r.y])
    ax.add_patch(patches.Polygon(pts, closed=True, facecolor="#1d4e89", edgecolor="#0b2545", linewidth=1.4, zorder=8))
    if arm_extended:
        arm = np.array(
            [
                [rb.length / 2, -0.07],
                [rb.length / 2 + rb.arm_extra, -0.07],
                [rb.length / 2 + rb.arm_extra, 0.07],
                [rb.length / 2, 0.07],
            ]
        )
        apts = arm @ rot.T + np.array([r.x, r.y])
        ax.add_patch(patches.Polygon(apts, closed=True, facecolor="#e67e22", edgecolor="#0b2545", linewidth=1.0, zorder=8))
    # Heading arrow
    ax.arrow(
        r.x,
        r.y,
        0.24 * c,
        0.24 * s,
        head_width=0.09,
        head_length=0.09,
        fc="#f8fafc",
        ec="#0b2545",
        zorder=9,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title or f"{layout.id} · {layout.goal.text()}", fontsize=9)
    if own_fig:
        fig.tight_layout()
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path)
            plt.close(fig)
    return fig
