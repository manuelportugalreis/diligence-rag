"""Markdown report + static charts (single-hue, directly labelled, light surface)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..router import Point, pareto  # noqa: E402

BLUE = "#257de0"
GRAY = "#9c9c9c"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=INK_2)


def pareto_chart(points: list[Point], path: Path, title: str) -> None:
    front = {p.config for p in pareto(points)}
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    fr = sorted((p for p in points if p.config in front), key=lambda p: p.cost)
    ax.plot([p.cost for p in fr], [p.utility for p in fr], color=BLUE, linewidth=2, zorder=2)
    for p in points:
        on = p.config in front
        ax.scatter(p.cost, p.utility, s=70, color=BLUE if on else GRAY, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(p.config, (p.cost, p.utility), textcoords="offset points", xytext=(8, 4), color=INK, fontsize=9)
    _style(ax, title, "tokens per question (cost)", "utility per question (+1 right, -3 wrong, 0 abstain)")
    ax.axhline(0, color=GRAY, linewidth=1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def risk_coverage_chart(curves: dict[str, list[tuple[float, float]]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for n, (name, pts) in enumerate(curves.items()):
        color = BLUE if n == 0 else GRAY
        style = ("-", "--", ":")[min(n, 2)]
        ax.plot([c for c, _ in pts], [r for _, r in pts], color=color, linewidth=2, linestyle=style, label=name)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    _style(ax, "Risk-coverage: answering less often, being wrong less often", "coverage (share answered)",
           "error rate among answered")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def retrieval_chart(rows: list[dict], path: Path, metric: str = "hit@5") -> None:
    rows = sorted(rows, key=lambda r: r[metric])
    labels = [f"{r['chunking']} | {r['mode']}{' +rerank' if r['rerank'] else ''}{' +scope' if r['scope_filter'] else ''}"
              for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(rows) + 1.2), dpi=150)
    best = max(r[metric] for r in rows)
    ax.barh(labels, [r[metric] for r in rows], color=[BLUE if r[metric] == best else GRAY for r in rows], height=0.7)
    for y, r in enumerate(rows):
        ax.text(r[metric] + 0.01, y, f"{r[metric]:.0%}", va="center", color=INK, fontsize=8)
    _style(ax, f"Retrieval ablation ({metric}: evidence in top 5)", metric, "")
    ax.set_xlim(0, 1.1)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def md_table(rows: list[dict], cols: list[str]) -> str:
    def fmt(v):
        if v is None:
            return "n/a"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            if abs(v) < 10:
                return f"{v:.3f}"
            return f"{v:.1f}" if abs(v) < 1000 else f"{v:,.0f}"
        return str(v)

    cols = [c for c in cols if any(r.get(c) is not None for r in rows)] or cols  # drop all-n/a columns
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows)
