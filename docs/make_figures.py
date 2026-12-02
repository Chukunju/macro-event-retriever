"""Rebuild the README charts from the committed evaluation outputs.

Run from the repository root:  python docs/make_figures.py   (needs matplotlib)
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
BLUE, GREY, INK = "#1D4ED8", "#94A3B8", "#0F172A"

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": INK, "axes.labelcolor": INK, "figure.facecolor": "white"})


def retrieval_chart():
    text = (ROOT / "eval" / "results_retrieval.md").read_text(encoding="utf-8")
    section = text.split("## 2.")[1].split("## 3.")[0]
    rows = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if line.startswith("|") and re.match(r"\d", cells[1] if len(cells) > 1 else ""):
            rows.append((cells[0], float(cells[1]), float(cells[2])))
    labels, naive, full = zip(*rows)
    y = range(len(rows))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for offset, values, colour, name in ((-0.2, naive, GREY, "Embeddings only"),
                                         (0.2, full, BLUE, "Filters + ranking (this system)")):
        bars = ax.barh([i + offset for i in y], values, height=0.38, color=colour, label=name)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Precision@5 (this system satisfies the filters by construction)")
    ax.set_title("Retrieval: share of top 5 events matching the question", loc="left", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.15), ncol=2, frameon=False)
    fig.savefig(OUT / "retrieval_precision.png", dpi=180, bbox_inches="tight")


def memory_chart():
    lines = (ROOT / "eval" / "memory_runs.jsonl").read_text(encoding="utf-8").splitlines()
    latest = {r["event_id"]: r for r in map(json.loads, lines)}
    rows = sorted((r for r in latest.values() if r.get("pred") is not None), key=lambda r: r["date"])
    y = range(len(rows))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axvline(0, color=GREY, linewidth=1, linestyle="--")
    ax.hlines(list(y), [r["truth"] for r in rows], [r["pred"] for r in rows], color=GREY, linewidth=2)
    ax.scatter([r["truth"] for r in rows], list(y), s=90, color=BLUE, label="Project dataset (SPY)", zorder=3)
    ax.scatter([r["pred"] for r in rows], list(y), s=90, facecolors="none", edgecolors="#C2410C",
               linewidths=2, label="Model from memory, no records", zorder=4)
    ax.set_yticks(list(y), [r["event_id"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Day-0 S&P 500 move (%)")
    ax.set_title(f"What the model remembers without retrieval ({len(rows)} events)", loc="left", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2, frameon=False)
    fig.savefig(OUT / "memory_baseline.png", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    retrieval_chart()
    memory_chart()
