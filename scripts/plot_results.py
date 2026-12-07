"""Draw assets/results.svg. Every bar is graded by the same judge, so they compare."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
judge = json.loads((ROOT / "results/judge/judge_check.json").read_text())["by_model"]
run = json.loads((ROOT / "results/published/summary.json").read_text())

bars = [
    ("Claude Sonnet 4\nM3 paper, desktop client", judge["claude-sonnet-4"]["judge_accuracy"], "#a3acb9"),
    ("gpt-oss-20b, local\nM3 paper, desktop client", judge["gpt-oss-20b"]["judge_accuracy"], "#a3acb9"),
    ("gpt-oss-20b on Runpod\nthis repo, unattended", run["accuracy"], "#1f6feb"),
]

fig, ax = plt.subplots(figsize=(8, 2.8), dpi=150)
names = [b[0] for b in bars][::-1]
vals = [100 * b[1] for b in bars][::-1]
cols = [b[2] for b in bars][::-1]
ax.barh(names, vals, color=cols, height=0.55)
for i, v in enumerate(vals):
    ax.text(v - 1.2, i, f"{v:.0f}%", va="center", ha="right", color="white", fontsize=11, weight="bold")
ax.set_xlim(0, 100)
ax.set_xlabel("EHRSQL, 100 questions, graded by the same gpt-oss-20b judge")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0, labelsize=9.5)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(ROOT / "assets/results.svg", facecolor="white")
print("wrote assets/results.svg")
