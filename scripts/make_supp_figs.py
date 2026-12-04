"""Supplementary figures S1-S6, drawn only from stored result files.
Usage: python scripts/make_supp_figs.py results/v4
Colours: reference categorical palette in fixed order (RASA always slot 1, blue); each series also has its own marker
or line style, so identity never depends on colour alone. Test colours match Figure 2 of the paper.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

run = Path(sys.argv[1]); T = run / "tables"; out = run / "figures" / "supp"; out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": "#191919", "text.color": "#191919", "legend.frameon": False,
                     "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "pdf.fonttype": 42})
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY = "#8a8a8a"
TESTC = {"T_SUB_HARD": ("Sub-hard", "#8172B3", "o"), "T_RL": ("R+L", "#DD8452", "s"),
         "T_GS": ("L+L same", "#55A868", "^"), "T_GX": ("L+L cross", "#C44E52", "D")}
NAMES = {"U_neardup": "Near-duplicate", "U_coherence": "Coherence", "U_mismatch": "Mismatch", "U_length": "Length",
         "STYLE_CONF": "Style-only", "EC_LR": "Logistic regression", "GBM_STD": "GBM", "SCAG_plus": "SCAG+"}


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------- S1 forest: RASA minus each comparator (Holm m=32)
c = pd.read_csv(T / "rasa_vs_comparators.csv")
c = c[c.family.str.startswith("primary") & (c.proposed == "RASA")]
order = [g for g in NAMES if g in set(c.comparator)]
fig, ax = plt.subplots(figsize=(6.6, 4.2))
ax.axvline(0, color="#191919", lw=0.9)
for j, (t, (lab, col, mk)) in enumerate(TESTC.items()):
    d = c[c.test == t].set_index("comparator").loc[order]
    y = np.arange(len(order)) + (j - 1.5) * 0.18
    ax.errorbar(d["diff"], y, xerr=[d["diff"] - d.lo, d.hi - d["diff"]], fmt=mk, ms=5, color=col, ecolor=col,
                elinewidth=1.2, capsize=0, label=lab, markeredgecolor="white", markeredgewidth=0.5)
ax.set_yticks(np.arange(len(order))); ax.set_yticklabels([NAMES[g] for g in order]); ax.invert_yaxis()
ax.set_xlabel("AUROC difference, RASA minus comparator (95% clustered CI)")
ax.grid(axis="x"); ax.set_axisbelow(True)
nsig = int(c.sig_better.sum())
ax.set_title(f"RASA is higher in {nsig} of 32 Holm-corrected comparisons; the exception is SCAG+ on Sub-hard",
             fontsize=9.5, loc="left")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9)
save(fig, "figS1_rasa_vs_comparators")

# ---------------------------------------------------------------- S2 RASA vs NLI vs hybrid across tests
nv = pd.read_csv(T / "nli_vs_rasa.csv").set_index("test"); hy = pd.read_csv(T / "hybrid_vs_rasa.csv").set_index("test")
tests = ["T_SUB_HARD", "T_RL", "T_GS", "T_GX", "T_ALIAS", "T_HEDGED", "X_FACT"]
tl = ["Sub-hard", "R+L", "L+L\nsame", "L+L\ncross", "Alias", "Hedged", "Real\n(CONFLICTS)"]
fig, ax = plt.subplots(figsize=(6.8, 3.4))
x = np.arange(len(tests))
for k, (lab, col, mk, src, key) in enumerate([("RASA (CPU, training-free)", BLUE, "o", nv, "RASA"),
                                              ("NLI + mismatch hybrid (GPU)", AQUA, "s", hy, "HYBRID"),
                                              ("NLI cross-encoder (GPU)", ORANGE, "^", nv, "NLI")]):
    m = np.array([src.loc[t, key] for t in tests]); lo = np.array([src.loc[t, key + "_lo"] for t in tests])
    hi = np.array([src.loc[t, key + "_hi"] for t in tests])
    ax.errorbar(x + (k - 1) * 0.22, m, yerr=[m - lo, hi - m], fmt=mk, ms=6, color=col, elinewidth=1.2, capsize=0,
                label=lab, markeredgecolor="white", markeredgewidth=0.6)
ax.axhline(0.5, color=GREY, lw=0.9, ls="--", label="Chance (0.5)")
ax.axvspan(len(tests) - 1.5, len(tests) - 0.5, color="#f3f3f3", zorder=0)
ax.text(len(tests) - 1, 0.32, "not\nsignificant", ha="center", fontsize=8.5, color="#444444")
ax.set_xticks(x); ax.set_xticklabels(tl); ax.set_ylim(0.3, 1.0); ax.set_xlim(-0.5, len(tests) - 0.5)
ax.set_ylabel("AUROC (95% clustered CI)"); ax.grid(axis="y"); ax.set_axisbelow(True)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)
save(fig, "figS2_gpu_baselines")

# ---------------------------------------------------------------- S3 RASA score distributions
fr = [pd.read_csv(run / f"scores_seed{s}.csv.gz", usecols=["qid", "cond", "RASA"]) for s in range(5)]
S = pd.concat(fr)
ac = pd.read_csv(T / "alias_controlled.csv").set_index("gate").loc["RASA"]
th = json.load(open(run / "gpu_outputs" / "gate_thresholds_used.json"))["RASA_threshold_devF1"]
bins = np.linspace(0, 1, 11)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=False)
for ax, (a, b, la, lb, ttl) in zip(axs, [
        ("IND_CONF", "WL_AGREE", "Conflict (R + counter passage)", "Agreement (R + anchor)", "(a) R+L: conflict vs agreement"),
        ("WL_AGREE", "ALIAS_CTRL", "Agreement, original", "Agreement, alias only changed", "(b) Controlled alias intervention")]):
    qs = set(S.qid[S.cond == "ALIAS_CTRL"]) if b == "ALIAS_CTRL" else set(S.qid)
    va = S[(S.cond == a) & S.qid.isin(qs)].RASA; vb = S[(S.cond == b) & S.qid.isin(qs)].RASA
    ha = np.histogram(va, bins)[0] / len(va); hb = np.histogram(vb, bins)[0] / len(vb)
    w = 0.042; ctr = (bins[:-1] + bins[1:]) / 2
    ax.bar(ctr - w / 2 - 0.002, ha, w, color=BLUE if a == "IND_CONF" else ORANGE, label=la)
    ax.bar(ctr + w / 2 + 0.002, hb, w, color=ORANGE if a == "IND_CONF" else AQUA, label=lb, hatch="////" if b == "ALIAS_CTRL" else None,
           edgecolor="white", linewidth=0)
    ax.axvline(th, color="#191919", lw=0.9, ls=":", label=f"Decision threshold ({th:g}; flag if score ≥ threshold)" if a == "IND_CONF" else None)
    ax.set_xlabel("RASA conflict score"); ax.set_title(ttl, fontsize=9.5, loc="left")
    ax.set_xlim(0, 1.02); ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.legend(fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
axs[0].set_ylabel("Share of evidence sets")
axs[1].text(0.03, 0.95, f"newly flagged: {100 * ac.share_agreements_newly_flagged:.0f}%\n"
            f"AUROC {ac.T_RL_same_q:.3f} → {ac.T_ALIAS_CTRL:.3f}", transform=axs[1].transAxes, ha="left", va="top",
            fontsize=8.5)
save(fig, "figS3_rasa_scores_alias")

# ---------------------------------------------------------------- S4 risk-coverage (gated generation, exploratory)
R = pd.read_csv(run / "gpu_outputs" / "downstream.csv")
nli = pd.read_csv(next((run / "gpu_outputs").glob("nli_pairs.csv*"))).drop_duplicates("pair_id", keep="last")
sets = pd.read_json(run / "gpu_export" / "downstream.jsonl.gz", lines=True)[["qid", "cond", "pair_id", "RASA"]]
D = R[R.policy == "direct"].merge(sets, on=["qid", "cond"]).merge(nli[["pair_id", "NLI"]], on="pair_id")
DM = pd.read_csv(T / "downstream_matched.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
for ax, (t, ttl) in zip(axs, [("T_RL", "R+L"), ("T_GS", "L+L same"), ("T_GX", "L+L cross")]):
    d = D[D.test == t]
    for key, col, mk, lab in [("NLI", ORANGE, None, "NLI, every threshold"), ("RASA", BLUE, "o", "RASA, every threshold")]:
        sc = d[key].values; cr = d.correct.values.astype(float)
        u = np.unique(sc)                          # answer when score <= v: only these points are reachable
        cov = np.array([(sc <= v).mean() for v in u]); acc = np.array([cr[sc <= v].mean() for v in u])
        ax.plot(cov, acc, color=col, lw=1.8 if key == "RASA" else 1.3, marker=mk, ms=3.5, label=lab)
    r = DM[(DM.test == t) & (DM.policy == "rasa")].iloc[0]; a0 = DM[(DM.test == t) & (DM.policy == "direct")].iloc[0]
    ax.plot(r.coverage, r.selective_accuracy, "o", color=BLUE, ms=9, markerfacecolor="white", markeredgewidth=1.8,
            label="RASA at its development threshold")
    ax.plot(1, a0.selective_accuracy, "s", color=GREY, ms=6, label="Always answer")
    ax.set_title(ttl, fontsize=9.5, loc="left"); ax.set_xlabel("Coverage (share answered)")
    ax.set_xlim(0, 1.02); ax.grid(); ax.set_axisbelow(True)
axs[0].set_ylabel("Selective accuracy"); axs[0].set_ylim(0.3, 1.02)
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
fig.text(0.5, -0.34, "Lines join operating points reachable by a threshold. Exploratory: Qwen2.5-3B-Instruct, greedy decoding, 300 questions per test (seed 0); "
         "correct = answer contains a gold alias.", ha="center", fontsize=8, color="#444444")
save(fig, "figS4_risk_coverage")

# ---------------------------------------------------------------- S5 per held-out generator (L+L cross)
g = pd.read_csv(T / "generator_stratified.csv")
gens = list(g[g.gate == "RASA"].sort_values("auroc").generator)
fig, ax = plt.subplots(figsize=(6.2, 3.1))
for k, (gate, lab, col, mk) in enumerate([("RASA", "RASA", BLUE, "o"),
                                          ("ORACLE_GHO", "Reference, tested generator held out", AQUA, "s"),
                                          ("GBM_STD", "GBM trained on substitution", ORANGE, "^")]):
    d = g[g.gate == gate].set_index("generator").loc[gens]
    y = np.arange(len(gens)) + (k - 1) * 0.22
    ax.errorbar(d.auroc, y, xerr=[d.auroc - d.lo, d.hi - d.auroc], fmt=mk, ms=6, color=col, elinewidth=1.2,
                capsize=0, label=lab, markeredgecolor="white", markeredgewidth=0.6)
ax.axvline(0.5, color=GREY, lw=0.9, ls="--")
ax.set_yticks(np.arange(len(gens))); ax.set_yticklabels(gens); ax.set_xlim(0.2, 1.0)
ax.set_xlabel("AUROC on L+L cross, by generator of the second passage (95% CI)")
ax.grid(axis="x"); ax.set_axisbelow(True)
ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
save(fig, "figS5_per_generator")

# ---------------------------------------------------------------- S6 ROC on CONFLICTS (factual vs none/complementary)
x = pd.read_csv(run / "x_scores_seed0.csv.gz")
inst = pd.read_csv(run / "gpu_export" / "instances.csv.gz")
xi = inst[(inst.split == "x") & (inst.seed == 0)][["qid", "cond", "pair_id"]].merge(nli[["pair_id", "NLI"]], on="pair_id")
x = x.merge(xi[["qid", "cond", "NLI"]], on=["qid", "cond"], how="left")
x = x[x.cond.isin(["X_FACT", "X_NONE", "X_COMPL"])]
y = (x.cond == "X_FACT").astype(int).values
fig, ax = plt.subplots(figsize=(3.9, 3.7))
ax.plot([0, 1], [0, 1], color=GREY, lw=0.9, ls="--")
for key, lab, col, ls in [("RASA", "RASA", BLUE, "-"), ("U_length", "Length heuristic", AQUA, (0, (5, 2))),
                          ("NLI", "NLI cross-encoder", ORANGE, (0, (1, 1.5)))]:
    fpr, tpr, _ = roc_curve(y, x[key].values)
    ax.plot(fpr, tpr, color=col, lw=1.8, ls=ls, label=f"{lab} (AUROC {roc_auc_score(y, x[key].values):.3f})")
ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.set_aspect("equal")
ax.set_title(f"CONFLICTS: {int(y.sum())} factual conflicts vs {int((1 - y).sum())} others", fontsize=9.5, loc="left")
ax.legend(fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.16)); ax.grid(); ax.set_axisbelow(True)
save(fig, "figS6_conflicts_roc")
print("figures written to", out)
