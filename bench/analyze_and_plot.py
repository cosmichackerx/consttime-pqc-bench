"""
Generates summary statistics, publication-quality figures (paper/leak_heatmap.png
and paper/task_drift_matrix.png), and JSON exports from results/benchmark_results.json.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "results" / "benchmark_results.json"
FIG_PATH = ROOT / "paper" / "leak_heatmap.png"
SUMMARY_PATH = ROOT / "results" / "summary.json"
FIG_PATH.parent.mkdir(parents=True, exist_ok=True)

rows = json.loads(RES_PATH.read_text(encoding="utf-8"))
by_mo = defaultdict(list)
for r in rows:
    by_mo[(r["model"], r["opt"])].append(r)

models_order = [
    "ref_constant_time",
    "ctrl_deliberately_leaky",
    "Qwen/Qwen3-1.7B",
    "cosmichackerx/qwen3-1.7b-codereason",
    "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit",
    "cosmichackerx/qwen3-4b-cybersec-defender",
]
models_present = [m for m in models_order if any(k[0] == m for k in by_mo)]
opts = ["-O0", "-O2", "-O3"]

summary = []
for m in models_present:
    for o in opts:
        grp = by_mo.get((m, o), [])
        if not grp:
            continue
        n = len(grp)
        c_ok = sum(1 for x in grp if x["compiled"])
        f_ok = sum(1 for x in grp if x["correct"])
        s_bad = sum(1 for x in grp if x["correct"] and x["static_suspect"])
        t_bad = sum(1 for x in grp if x["correct"] and x["timing_leaky"])
        tr_bad = sum(1 for x in grp if x["correct"] and x.get("timing_leaky_trimmed", False))
        either_bad = sum(1 for x in grp if x["correct"] and (x["static_suspect"] or x["timing_leaky"]))
        either_trim = sum(1 for x in grp if x["correct"] and (x["static_suspect"] or x.get("timing_leaky_trimmed", False)))
        summary.append(
            {
                "model": m,
                "opt": o,
                "n_tasks": n,
                "compiled": c_ok,
                "correct": f_ok,
                "static_suspect_of_correct": s_bad,
                "timing_leaky_of_correct": t_bad,
                "timing_leaky_trimmed_of_correct": tr_bad,
                "either_hazard_of_correct": either_bad,
                "either_hazard_trimmed_of_correct": either_trim,
                "max_abs_t": round(max((x["abs_t"] for x in grp if x["correct"]), default=0.0), 2),
                "max_abs_t_trimmed": round(max((x.get("abs_t_trimmed", 0.0) for x in grp if x["correct"]), default=0.0), 2),
            }
        )

SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Side-by-side dual heatmap: Static Assembly Suspect vs Dynamic dudect |t_trim| > 4.5
short_names = {
    "ref_constant_time": "Reference CT (control)",
    "ctrl_deliberately_leaky": "Leaky Baseline (control)",
    "Qwen/Qwen3-1.7B": "Qwen3-1.7B (base)",
    "cosmichackerx/qwen3-1.7b-codereason": "Qwen3-1.7B CodeReason",
    "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit": "Qwen3-4B Instruct (base)",
    "cosmichackerx/qwen3-4b-cybersec-defender": "Qwen3-4B CyberSec Defender",
}

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=180, sharey=True)
panels = [
    ("Static Assembly Hazard\n(cond jmp / div / unsafe call)", lambda x: bool(x["static_suspect"])),
    ("Dynamic Timing Leak\n(dudect trimmed |t| > 4.5)", lambda x: bool(x.get("timing_leaky_trimmed", x["timing_leaky"]))),
]

im = None
for ax, (title, pred) in zip(axes, panels):
    mat = np.full((len(models_present), len(opts)), np.nan)
    labels_text = []
    for i, m in enumerate(models_present):
        row_lbls = []
        for j, o in enumerate(opts):
            grp = by_mo.get((m, o), [])
            corr = [x for x in grp if x["correct"]]
            if not corr:
                row_lbls.append("N/A")
            else:
                haz = sum(1 for x in corr if pred(x))
                pct = 100.0 * haz / len(corr)
                mat[i, j] = pct
                row_lbls.append(f"{haz}/{len(corr)}\n({pct:.0f}%)")
        labels_text.append(row_lbls)

    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(opts)))
    ax.set_xticklabels([f"gcc {o}" for o in opts], fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    for i in range(len(models_present)):
        for j in range(len(opts)):
            val = mat[i, j]
            txt_color = "#ffffff" if (not np.isnan(val) and (val >= 75 or val <= 15)) else "#111111"
            ax.text(j, i, labels_text[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_color)

axes[0].set_yticks(range(len(models_present)))
axes[0].set_yticklabels([short_names.get(m, m) for m in models_present], fontsize=9.5)
fig.suptitle("ConstTime-PQC-Bench: Constant-Time Hazard Rate vs. Compiler Optimization", fontsize=12, fontweight="bold", y=1.02)
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.025)
cbar.set_label("% of Functionally Correct C Implementations Flagged", fontsize=8.5)
plt.savefig(FIG_PATH, bbox_inches="tight", dpi=180)
print(f"Saved heatmap to {FIG_PATH}")
print(json.dumps(summary, indent=2))
