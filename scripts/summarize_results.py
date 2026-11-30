#!/usr/bin/env python3
"""Aggregate E1, E2, E3 results and training datasets into tables and poster figures.

Works on both classical-only baselines and full LLM + fine-tuned runs. Re-run this
script any time new experiment results land in `results/e1`, `results/e2`, `results/e3`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.generator import load_split  # noqa: E402

COLORS = ["#c4492c", "#1d4e89", "#3f7d5a", "#6e4a7c", "#b0892e", "#2f5d62", "#7a4988", "#2b6cb0"]


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{100.0 * val:.1f}%"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _tex_escape(s: str) -> str:
    return s.replace("_", "\\_")


def build_markdown_tables(
    e1: dict | None,
    e2: dict | None,
    e3: dict | None,
    topo_stats: dict,
    ds_stats: dict,
) -> str:
    lines: list[str] = ["# Experiment Summary Tables", ""]

    if e1 or e2:
        lines.append("## Table 1: Q1 — In-Distribution (E1: `test_id`) vs. Held-Out Layouts (E2: `test_ood`)")
        lines.append("")
        lines.append(
            "| Planner | E1 Success | E1 Calls | E1 Cost | E2 Success | E2 Calls | E2 Cost | ID→OOD Δ |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        planners = []
        for src in (e1, e2):
            if src:
                for p in src.get("planners", {}):
                    if p not in planners:
                        planners.append(p)
        for p in planners:
            m1 = (e1 or {}).get("planners", {}).get(p)
            m2 = (e2 or {}).get("planners", {}).get(p)
            delta = (
                f"{100.0 * (m2['success_rate'] - m1['success_rate']):+.1f} pp"
                if (m1 and m2)
                else "—"
            )
            lines.append(
                f"| `{p}` | {_fmt_pct(m1['success_rate'] if m1 else None)} | "
                f"{_fmt_num(m1['mean_optimizer_calls'] if m1 else None)} | "
                f"{_fmt_num(m1['mean_cost_success'] if m1 else None, 1)} | "
                f"{_fmt_pct(m2['success_rate'] if m2 else None)} | "
                f"{_fmt_num(m2['mean_optimizer_calls'] if m2 else None)} | "
                f"{_fmt_num(m2['mean_cost_success'] if m2 else None, 1)} | {delta} |"
            )
        lines.append("")

    if e3 and e3.get("runs"):
        lines.append("## Table 2: Q2 — Optimizer Capability Shift (E3: Config A vs. Config B)")
        lines.append("")
        by_cfg = {r["config"]: r["metrics"] for r in e3["runs"]}
        ma_map = by_cfg.get("A", {}).get("planners", {})
        mb_map = by_cfg.get("B", {}).get("planners", {})
        planners = list(dict.fromkeys([*ma_map.keys(), *mb_map.keys()]))
        lines.append("| Planner | Config A Success | Config A Calls | Config B Success | Config B Calls | A→B Δ | Config B Top Failure |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for p in planners:
            ma = ma_map.get(p)
            mb = mb_map.get(p)
            delta = (
                f"{100.0 * (mb['success_rate'] - ma['success_rate']):+.1f} pp"
                if (ma and mb)
                else "—"
            )
            top_fail = "none"
            if mb and mb.get("failure_counts"):
                k, v = max(mb["failure_counts"].items(), key=lambda kv: kv[1])
                top_fail = f"`{k}` ({v})"
            lines.append(
                f"| `{p}` | {_fmt_pct(ma['success_rate'] if ma else None)} | "
                f"{_fmt_num(ma['mean_optimizer_calls'] if ma else None)} | "
                f"{_fmt_pct(mb['success_rate'] if mb else None)} | "
                f"{_fmt_num(mb['mean_optimizer_calls'] if mb else None)} | {delta} | {top_fail} |"
            )
        lines.append("")

    if topo_stats:
        lines.append("## Table 3: Success Rate by Floor-Plan Topology (E1 + E2)")
        lines.append("")
        topos = [t for t in ("chain", "l_shape", "grid", "star") if t in topo_stats]
        planners = []
        for t in topos:
            for p in topo_stats[t]:
                if p not in planners:
                    planners.append(p)
        header = "| Planner | " + " | ".join(f"`{t}` (n={topo_stats[t][planners[0]][1]})" for t in topos) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in topos) + " |"
        lines.extend([header, sep])
        for p in planners:
            cells = []
            for t in topos:
                ok, total = topo_stats[t].get(p, (0, 0))
                cells.append(_fmt_pct(ok / total if total else None))
            lines.append(f"| `{p}` | " + " | ".join(cells) + " |")
        lines.append("")

    if ds_stats:
        lines.append("## Table 4: Optimizer-Labeled Training Datasets")
        lines.append("")
        lines.append("| Dataset | Optimizer | Layouts | Total Labeled Plans | Feasible Layouts | SFT Examples | DPO Pairs | Top Reject Reason |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for name, info in ds_stats.items():
            top_rej = "none"
            if info["failure_counts"]:
                k, v = max(info["failure_counts"].items(), key=lambda kv: kv[1])
                top_rej = f"`{k}` ({v})"
            lines.append(
                f"| `{name}` | {info['opt_label']} | {info['layouts']} | {info['records']} | "
                f"{info['feasible_layouts']} ({_fmt_pct(info['feasible_layouts']/max(1,info['layouts']))}) | "
                f"{info['sft']} | {info['dpo']} | {top_rej} |"
            )
        lines.append("")

    return "\n".join(lines)


def _tex_pct(m: dict | None) -> str:
    return "--" if not m else f"{100.0 * m['success_rate']:.1f}\\%"


def _tex_calls(m: dict | None) -> str:
    return "--" if not m or m["mean_optimizer_calls"] is None else f"{m['mean_optimizer_calls']:.2f}"


def _tex_delta(m_a: dict | None, m_b: dict | None) -> str:
    if not (m_a and m_b):
        return "--"
    return f"{100.0 * (m_b['success_rate'] - m_a['success_rate']):+.1f}"


def build_latex_tables(e1: dict | None, e2: dict | None, e3: dict | None) -> str:
    blocks: list[str] = ["% Auto-generated by scripts/summarize_results.py (requires booktabs)"]
    if e1 or e2:
        p1 = (e1 or {}).get("planners", {})
        p2 = (e2 or {}).get("planners", {})
        planners = list(dict.fromkeys([*p1, *p2]))
        rows = [
            f"\\texttt{{{_tex_escape(p)}}} & {_tex_pct(p1.get(p))} & {_tex_calls(p1.get(p))} & "
            f"{_tex_pct(p2.get(p))} & {_tex_calls(p2.get(p))} & {_tex_delta(p1.get(p), p2.get(p))} \\\\"
            for p in planners
        ]
        blocks.append(
            "\n".join(
                [
                    "\\begin{table}[t]",
                    "\\centering",
                    "\\caption{Q1: In-distribution (E1, \\texttt{test\\_id}) vs.\\ held-out (E2, \\texttt{test\\_ood}) planning performance.}",
                    "\\label{tab:q1_id_ood}",
                    "\\begin{tabular}{lrrrrr}",
                    "\\toprule",
                    "Planner & E1 Succ. & E1 Calls & E2 Succ. & E2 Calls & $\\Delta$ (pp) \\\\",
                    "\\midrule",
                    *rows,
                    "\\bottomrule",
                    "\\end{tabular}",
                    "\\end{table}",
                ]
            )
        )
    if e3 and e3.get("runs"):
        by_cfg = {r["config"]: r["metrics"]["planners"] for r in e3["runs"]}
        ma_map = by_cfg.get("A", {})
        mb_map = by_cfg.get("B", {})
        planners = list(dict.fromkeys([*ma_map.keys(), *mb_map.keys()]))
        rows = [
            f"\\texttt{{{_tex_escape(p)}}} & {_tex_pct(ma_map.get(p))} & {_tex_calls(ma_map.get(p))} & "
            f"{_tex_pct(mb_map.get(p))} & {_tex_calls(mb_map.get(p))} & {_tex_delta(ma_map.get(p), mb_map.get(p))} \\\\"
            for p in planners
        ]
        blocks.append(
            "\n".join(
                [
                    "\\begin{table}[t]",
                    "\\centering",
                    "\\caption{Q2: Optimizer capability shift (E3) between default Config~A and tight Config~B.}",
                    "\\label{tab:q2_shift}",
                    "\\begin{tabular}{lrrrrr}",
                    "\\toprule",
                    "Planner & Config A Succ. & Config A Calls & Config B Succ. & Config B Calls & $\\Delta$ (pp) \\\\",
                    "\\midrule",
                    *rows,
                    "\\bottomrule",
                    "\\end{tabular}",
                    "\\end{table}",
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


def compute_topology_stats(e1_dir: Path, e2_dir: Path) -> dict[str, dict[str, tuple[int, int]]]:
    stats: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for folder in (e1_dir, e2_dir):
        for row in _read_jsonl(folder / "records.jsonl"):
            topo = row.get("topology", "unknown")
            planner = row.get("planner", "unknown")
            stats[topo][planner][1] += 1
            if row.get("success"):
                stats[topo][planner][0] += 1
    return {t: {p: (v[0], v[1]) for p, v in pmap.items()} for t, pmap in stats.items()}


def compute_dataset_stats(train_a: Path, train_b: Path) -> dict:
    out = {}
    for label, path, opt_label in (
        ("train_A", train_a, "Config A (default)"),
        ("train_B", train_b, "Config B (tight)"),
    ):
        rows = _read_jsonl(path)
        if not rows:
            continue
        sft_rows = _read_jsonl(path.with_suffix(".sft.jsonl"))
        dpo_rows = _read_jsonl(path.with_suffix(".dpo.jsonl"))
        seeds = {r["seed"] for r in rows}
        feas_seeds = {r["seed"] for r in rows if r.get("success")}
        fails = Counter(r.get("failure_reason") or "unknown" for r in rows if not r.get("success"))
        out[label] = {
            "opt_label": opt_label,
            "layouts": len(seeds),
            "records": len(rows),
            "feasible_layouts": len(feas_seeds),
            "sft": len(sft_rows),
            "dpo": len(dpo_rows),
            "failure_counts": dict(fails),
        }
    return out


def plot_overview(e1: dict | None, e2: dict | None, e3: dict | None, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)

    # Panel 1: Q1 ID vs OOD
    ax = axes[0]
    if e1 and e2:
        planners = [p for p in e1["planners"] if p in e2["planners"]]
        x = np.arange(len(planners))
        w = 0.36
        ax.bar(x - w / 2, [e1["planners"][p]["success_rate"] for p in planners], w, label="E1: test-ID", color="#1d4e89")
        ax.bar(x + w / 2, [e2["planners"][p]["success_rate"] for p in planners], w, label="E2: test-OOD", color="#c4492c")
        ax.set_xticks(x, planners, rotation=22, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Success rate")
        ax.set_title("Q1: In-Distribution vs. OOD")
        ax.legend(frameon=False, fontsize=8)

    # Panel 2: Q2 Shift Config A vs Config B
    ax = axes[1]
    if e3 and e3.get("runs"):
        by_cfg = {r["config"]: r["metrics"]["planners"] for r in e3["runs"]}
        ma, mb = by_cfg.get("A", {}), by_cfg.get("B", {})
        planners = [p for p in ma if p in mb]
        x = np.arange(len(planners))
        w = 0.36
        ax.bar(x - w / 2, [ma[p]["success_rate"] for p in planners], w, label="Config A (default)", color="#3f7d5a")
        ax.bar(x + w / 2, [mb[p]["success_rate"] for p in planners], w, label="Config B (tight)", color="#b0892e")
        ax.set_xticks(x, planners, rotation=22, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title("Q2: Capability Shift (E3)")
        ax.legend(frameon=False, fontsize=8)

    # Panel 3: Efficiency tradeoff (optimizer calls vs success rate on E2 OOD)
    ax = axes[2]
    src = e2 or e1
    if src:
        for i, (p, m) in enumerate(src["planners"].items()):
            cx = m["mean_optimizer_calls"] or 0.0
            cy = m["success_rate"]
            ax.scatter([cx], [cy], s=90, color=COLORS[i % len(COLORS)], zorder=4, label=p)
            ax.annotate(p, (cx, cy), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("Mean optimizer calls / layout")
        ax.set_ylabel("Success rate")
        ax.set_title(f"Efficiency ({src.get('name', 'E2')} · {src.get('split', '')})")
        ax.grid(alpha=0.25, linestyle="--")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_topology_breakdown(topo_stats: dict, path: Path) -> None:
    topos = [t for t in ("chain", "l_shape", "grid", "star") if t in topo_stats]
    if not topos:
        return
    planners = list(dict.fromkeys(p for t in topos for p in topo_stats[t]))
    x = np.arange(len(topos))
    width = min(0.24, 0.78 / max(1, len(planners)))
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=160)
    for idx, p in enumerate(planners):
        rates = []
        for t in topos:
            ok, total = topo_stats[t].get(p, (0, 0))
            rates.append(ok / total if total else 0.0)
        offset = (idx - (len(planners) - 1) / 2.0) * width
        ax.bar(x + offset, rates, width, label=p, color=COLORS[idx % len(COLORS)])
    labels = [
        f"{t}\n({'ID' if t in ('chain', 'l_shape') else 'OOD'}, n={topo_stats[t][planners[0]][1]})"
        for t in topos
    ]
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Success rate")
    ax.set_title("Success Rate by Floor-Plan Topology (ID vs. OOD)")
    ax.legend(frameon=False, ncol=min(4, len(planners)), fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_dataset_summary(ds_stats: dict, path: Path) -> None:
    if not ds_stats:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=160)

    # Left: SFT & DPO counts for train_A and train_B
    ax = axes[0]
    names = list(ds_stats.keys())
    x = np.arange(len(names))
    w = 0.25
    ax.bar(x - w, [ds_stats[n]["layouts"] for n in names], w, label="Total layouts", color="#8da0cb")
    ax.bar(x, [ds_stats[n]["sft"] for n in names], w, label="SFT examples", color="#1d4e89")
    ax.bar(x + w, [ds_stats[n]["dpo"] for n in names], w, label="DPO pairs", color="#3f7d5a")
    ax.set_xticks(x, names)
    ax.set_ylabel("Count")
    ax.set_title("Optimizer-Labeled Dataset Sizes")
    ax.legend(frameon=False, fontsize=8)

    # Right: Box required Coulomb push force distribution on train split with Config B line
    ax = axes[1]
    layouts = load_split("train", 400)
    forces = [b.mu * b.mass * 9.81 for l in layouts for b in l.state.boxes]
    ax.hist(forces, bins=24, color="#6e4a7c", alpha=0.82, edgecolor="white")
    ax.axvline(6.5, color="#c4492c", lw=2.0, linestyle="--", label="Config B limit (6.5 N)")
    ax.set_xlabel("Required push force μ·m·g (N)")
    ax.set_ylabel("Box count (train, n=400 layouts)")
    ax.set_title("Box Push-Force Distribution vs. Config B Limit")
    ax.legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build summary tables and figures from experiment results")
    parser.add_argument("--e1", default=str(ROOT / "results" / "e1"))
    parser.add_argument("--e2", default=str(ROOT / "results" / "e2"))
    parser.add_argument("--e3", default=str(ROOT / "results" / "e3"))
    parser.add_argument("--train-a", default=str(ROOT / "data" / "out" / "train_A.jsonl"))
    parser.add_argument("--train-b", default=str(ROOT / "data" / "out" / "train_B.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "results" / "report"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    e1 = _read_json(Path(args.e1) / "metrics.json")
    e2 = _read_json(Path(args.e2) / "metrics.json")
    e3 = _read_json(Path(args.e3) / "shift.json")
    topo_stats = compute_topology_stats(Path(args.e1), Path(args.e2))
    ds_stats = compute_dataset_stats(Path(args.train_a), Path(args.train_b))

    md = build_markdown_tables(e1, e2, e3, topo_stats, ds_stats)
    tex = build_latex_tables(e1, e2, e3)
    (out_dir / "tables.md").write_text(md)
    (out_dir / "tables.tex").write_text(tex)
    plot_overview(e1, e2, e3, out_dir / "e1_e2_e3_overview.png")
    plot_topology_breakdown(topo_stats, out_dir / "topology_breakdown.png")
    plot_dataset_summary(ds_stats, out_dir / "dataset_summary.png")
    print(f"Wrote tables and figures to {out_dir}")
    print(md)


if __name__ == "__main__":
    main()
