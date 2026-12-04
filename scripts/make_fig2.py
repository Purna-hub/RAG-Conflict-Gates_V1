"""Redraw Figure 2 from results/v4/tables/auroc_clustered_ci.csv (same data as analyze_v3.py; sized so that,
placed at ~0.85 text width, the smallest text is about 7.5 pt). Usage: python scripts/make_fig2.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

run = Path(__file__).resolve().parents[1] / "results" / "v4"
T1 = pd.read_csv(run / "tables" / "auroc_clustered_ci.csv").set_index("gate")
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(figsize=(5.0, 3.25))
order = ["U_coherence", "U_mismatch", "EC_LR", "GBM_STD", "SCAG_plus", "RASA"]
labels = ["Coherence", "Mismatch", "Logistic\nregression", "GBM", "SCAG+", "RASA"]
spec = [("T_SUB", "Substituted vs original", "#4C72B0", ""),
        ("T_SUB_HARD", "Substituted vs near-copy edit", "#8172B3", "\\\\\\\\"),
        ("T_RL", "Retrieved + LLM", "#DD8452", "////"),
        ("T_GS", "LLM + LLM, same generator", "#55A868", "...."),
        ("T_GX", "LLM + LLM, cross generator", "#C44E52", "xxxx")]
xs = np.arange(len(order)); w = 0.16
for j, (t, lab, col, h) in enumerate(spec):
    m = T1.loc[order, t].to_numpy(); lo = T1.loc[order, t + "_lo"].to_numpy(); hi = T1.loc[order, t + "_hi"].to_numpy()
    ax.bar(xs + (j - 2) * w, m, w, yerr=[m - lo, hi - m], capsize=1.2, label=lab, color=col, hatch=h,
           edgecolor="black", linewidth=0.4, error_kw={"linewidth": 0.7})
ax.axhline(0.5, color="black", lw=0.9, ls="--", label="Chance (0.5)")
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
ax.set_xlim(-0.55, len(order) - 0.45)
ax.set_ylabel("AUROC (95% CI)", fontsize=9); ax.set_ylim(0, 1.05)
ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False,
          title="Evidence construction (conflict vs agreement)", title_fontsize=8.5, columnspacing=1.0,
          handlelength=2.0)
fig.tight_layout(); fig.savefig(run / "figures" / "fig_construction_gap.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(run / "figures" / "fig_construction_gap.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
