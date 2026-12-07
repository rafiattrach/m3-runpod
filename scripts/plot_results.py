"""Draw assets/results.svg from results/*/summary.json and the paper's human labels."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
labels = list(csv.DictReader((ROOT / "benchmarks/ehrsql/m3_paper_human_labels.csv").open()))


def paper_acc(model: str) -> float:
    rows = [r for r in labels if r["model"] == model]
    return 100 * sum(r["human_correct"] == "1" for r in rows) / len(rows)


bars = [
    ("Claude Sonnet 4\nM3 paper, human graded", paper_acc("claude-sonnet-4"), "#9aa5b1"),
    ("gpt-oss-20b, local\nM3 paper, human graded", paper_acc("gpt-oss-20b"), "#9aa5b1"),
]
for summary in sorted(ROOT.glob("results/*/summary.json")):
    s = json.loads(summary.read_text())
    bars.append((f"{s['model']} on Runpod\nthis repo, judge graded", 100 * s["accuracy"], "#2f6fde"))

fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
names = [b[0] for b in bars][::-1]
vals = [b[1] for b in bars][::-1]
cols = [b[2] for b in bars][::-1]
ax.barh(names, vals, color=cols, height=0.55)
for i, v in enumerate(vals):
    ax.text(v - 1, i, f"{v:.0f}%", va="center", ha="right", color="white", fontsize=11, weight="bold")
ax.set_xlim(0, 100)
ax.set_xlabel("EHRSQL accuracy, 100 questions on MIMIC-IV demo")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0, labelsize=9.5)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
fig.patch.set_facecolor("white")
fig.tight_layout()
fig.savefig(ROOT / "assets/results.svg", facecolor="white")
fig.savefig(ROOT / "assets/results.png", facecolor="white")
print("wrote assets/results.svg")
