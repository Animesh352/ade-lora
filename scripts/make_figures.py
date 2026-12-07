"""Draw the README figures from the saved results.

Point values come from results/*/metrics.json. The 95% bootstrap intervals come from the
results table in results/error_analysis.md, which adelora.analysis writes.

    pip install -e ".[figures]"
    python scripts/make_figures.py
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures"

RUNS = [
    ("zero_shot", "Zero-shot"),
    ("few_shot", "Few-shot (3 examples)"),
    ("qa_pipeline", "QA pipeline"),
    ("lora_1to1", "LoRA, 1:1 negatives (first run)"),
    ("lora", "LoRA, all negatives"),
]

BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def load_metrics(run: str) -> dict:
    return json.loads((RESULTS / run / "metrics.json").read_text())


def load_intervals() -> dict[str, tuple[float, float]]:
    """Read the exact F1 intervals from the analysis table, e.g. '0.660 (0.626 to 0.697)'."""
    pattern = re.compile(r"^\|\s*(\w+)\s*\|.*?\|\s*[\d.]+\s*\(([\d.]+) to ([\d.]+)\)\s*\|")
    intervals = {}
    for line in (RESULTS / "error_analysis.md").read_text().splitlines():
        m = pattern.match(line)
        if m:
            intervals[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return intervals


def style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def f1_chart() -> None:
    intervals = load_intervals()
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    for i, (run, _label) in enumerate(reversed(RUNS)):
        f1 = load_metrics(run)["pairs_exact"]["f1"]
        lo, hi = intervals[run]
        color = BLUE if run.startswith("lora") else GRAY
        ax.plot([lo, hi], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.plot([f1], [i], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(hi + 0.015, i, f"{f1:.3f}", va="center", ha="left", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(RUNS)))
    ax.set_yticklabels([label for _, label in reversed(RUNS)], color=TEXT, fontsize=9)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Exact pair F1 (dot) with 95% bootstrap interval", color=TEXT_2, fontsize=9)
    ax.set_title("Exact F1 by method, 2,010 held-out sentences", loc="left", color=TEXT, fontsize=11, pad=10)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "exact_f1.png", facecolor="white")
    plt.close(fig)


def errors_chart() -> None:
    first, final = load_metrics("lora_1to1")["detection"], load_metrics("lora")["detection"]
    n_neg = 2010 - first["n_gold"]

    def counts(d: dict) -> tuple[int, int]:
        return d["n_pred"] - d["tp"], d["n_gold"] - d["tp"]

    rows = [
        f"Negative sentences flagged\n(false alarms, of {n_neg:,})",
        f"Positive sentences answered 'none'\n(misses, of {first['n_gold']})",
    ]
    series = [
        ("First run, 1:1 negatives", counts(first), ORANGE),
        ("Retrained on all negatives", counts(final), BLUE),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=200)
    height = 0.36
    for j, (name, values, color) in enumerate(series):
        offset = (0.5 - j) * (height + 0.04)
        ys = [len(rows) - 1 - i + offset for i in range(len(rows))]
        ax.barh(ys, values, height=height, color=color, label=name)
        for y, v in zip(ys, values):
            ax.text(v + 4, y, str(v), va="center", ha="left", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(reversed(rows)), color=TEXT, fontsize=9)
    ax.set_xlim(0, 260)
    ax.set_xlabel("Test sentences", color=TEXT_2, fontsize=9)
    ax.set_title(
        "Every negative in training: 71% fewer false alarms, more misses",
        loc="left",
        color=TEXT,
        fontsize=11,
        pad=10,
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "first_run_vs_retrained.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f1_chart()
    errors_chart()
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
