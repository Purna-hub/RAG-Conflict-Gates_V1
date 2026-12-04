"""NLI + mismatch hybrid baseline (EvidenceConflict-style), on the exact instances of the paper.
Usage: python scripts/analyze_hybrid.py results/v4 results/v4/gpu_outputs

EvidenceConflict (Patole et al., 2026) combines entity/number/date mismatch heuristics with NLI through a
calibrated classifier. Our CPU comparator "Mismatch" is the heuristic part only. Here we add the hybrid:
  HYBRID = logistic regression on [logit(NLI contradiction), mismatch score], standardised,
  fitted per seed on DEVELOPMENT questions only (the same 222 questions that set every threshold), using every
  exported development cell: substituted conflicts, near-copy edits, R+L conflict/agreement, same- and
  cross-generator LLM conflict/agreement. No evaluation question is used for fitting. The development data
  span the test constructions, so this is a favourable setting for the hybrid (RASA's rule was fixed on the same
  questions, but nothing in RASA is fitted).
Same statistics as analyze_gpu.py (question-matched, question-clustered bootstrap B=2000 with seeds averaged in each
replicate, Wald p from the bootstrap SE, Holm over the nine tests per comparison family).
Writes tables/hybrid_vs_rasa.csv and tables/hybrid_meta.json.
"""
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ccgate.experiment import H_TESTS, TESTS, X_TESTS  # noqa: E402

run, gpu = Path(sys.argv[1]), Path(sys.argv[2])
B, RNG = 2000, np.random.default_rng(779)
inst = pd.read_csv(run / "gpu_export" / "instances.csv.gz")
nli = pd.read_csv(next(gpu.glob("nli_pairs.csv*"))).drop_duplicates("pair_id", keep="last")
inst = inst.merge(nli[["pair_id", "NLI"]], on="pair_id", how="left")
SRC = {"eval": "scores_seed{}.csv.gz", "dev": "dev_scores_seed{}.csv.gz", "hedged": "hedged_scores_seed{}.csv.gz",
       "x": "x_scores_seed{}.csv.gz"}
COLS = ["qid", "cond", "RASA", "U_mismatch"]  # label comes from the export
frames = []
for split, pat in SRC.items():
    for s in range(5):
        d = pd.read_csv(run / pat.format(s))[COLS].drop_duplicates(["qid", "cond"])
        frames.append(inst[(inst.split == split) & (inst.seed == s)].merge(d, on=["qid", "cond"], how="left"))
D = pd.concat(frames, ignore_index=True)
TRAIN_CONDS = {"SUB_CONF", "SUB_EDIT", "IND_CONF", "WL_AGREE", "GS_CONF", "GS_AGREE", "GX_CONF", "GX_AGREE"}


def feats(d):
    p = np.clip(d.NLI.values.astype(float), 1e-6, 1 - 1e-6)
    return np.column_stack([np.log(p / (1 - p)), d.U_mismatch.values.astype(float)])


meta = {"train_conds": sorted(TRAIN_CONDS), "per_seed": {}}
D["HYBRID"] = np.nan
for s in range(5):
    tr = D[(D.split == "dev") & (D.seed == s) & D.cond.isin(TRAIN_CONDS)].dropna(subset=["NLI", "U_mismatch", "label"])
    sc = StandardScaler().fit(feats(tr))
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(feats(tr)), tr.label.astype(int).values)
    m = (D.seed == s) & D.NLI.notna() & D.U_mismatch.notna()
    D.loc[m, "HYBRID"] = lr.predict_proba(sc.transform(feats(D[m])))[:, 1]
    meta["per_seed"][s] = {"n_train_sets": int(len(tr)), "coef_std": lr.coef_[0].round(4).tolist(),
                           "intercept": round(float(lr.intercept_[0]), 4),
                           "dev_auroc_in_sample": round(float(roc_auc_score(tr.label, lr.predict_proba(
                               sc.transform(feats(tr)))[:, 1])), 4)}

TT = {**{t: TESTS[t] for t in ["T_SUB_HARD", "T_RL", "T_GS", "T_GX", "T_ALIAS", "T_ALIAS_CTRL"]}, **H_TESTS,
      "X_FACT": X_TESTS["X_FACT"], "X_ANY": X_TESTS["X_ANY"]}
SPLIT = {t: "eval" for t in TESTS} | {"T_HEDGED": "hedged", "X_FACT": "x", "X_ANY": "x"}
G = ("RASA", "HYBRID", "NLI", "U_mismatch")


def wauc(y, sc, w):
    u, inv = np.unique(sc, return_inverse=True)
    wp = np.bincount(inv[y], weights=w[y], minlength=len(u)); wn = np.bincount(inv[~y], weights=w[~y], minlength=len(u))
    below = np.concatenate([[0.0], np.cumsum(wn)[:-1]])
    return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def holm(p):
    order = np.argsort(p); m = len(p); adj = np.empty(m); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * p[i])); adj[i] = run_max
    return adj


rows = []
for t, (pos, neg) in TT.items():
    d = D[(D.split == SPLIT[t]) & D.cond.isin(pos | neg)].dropna(subset=list(G))
    if SPLIT[t] != "x":
        qp, qn = set(d.qid[d.cond.isin(pos)]), set(d.qid[d.cond.isin(neg)])
        d = d[d.qid.isin(qp & qn)]
    qs = sorted(d.qid.unique()); qi = {q: i for i, q in enumerate(qs)}
    per = [(g.cond.isin(pos).values, g.qid.map(qi).values, g) for _, g in d.groupby("seed")]
    one = np.ones(len(qs))
    pt = {g: np.mean([wauc(y, gg[g].values, one[q]) for y, q, gg in per]) for g in G}
    bs = {g: np.empty(B) for g in G}
    for b in range(B):
        w = np.bincount(RNG.integers(0, len(qs), len(qs)), minlength=len(qs)).astype(float)
        for g in G:
            bs[g][b] = np.mean([wauc(y, gg[g].values, w[q]) for y, q, gg in per])
    r = {"test": t, "n_questions": len(qs)}
    for g in G:
        r[g], (r[g + "_lo"], r[g + "_hi"]) = pt[g], np.percentile(bs[g], [2.5, 97.5])
    for a, c in [("RASA", "HYBRID"), ("HYBRID", "NLI"), ("HYBRID", "U_mismatch")]:
        diff = bs[a] - bs[c]; k = f"{a}_minus_{c}"
        z = (pt[a] - pt[c]) / diff.std(ddof=1)
        r[k], r[k + "_lo"], r[k + "_hi"] = pt[a] - pt[c], np.percentile(diff, 2.5), np.percentile(diff, 97.5)
        r[k + "_p"] = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    rows.append(r)
out = pd.DataFrame(rows)
for k in ["RASA_minus_HYBRID", "HYBRID_minus_NLI", "HYBRID_minus_U_mismatch"]:
    out[k + "_pholm"] = holm(out[k + "_p"].values)
out.to_csv(run / "tables" / "hybrid_vs_rasa.csv", index=False)
json.dump(meta, open(run / "tables" / "hybrid_meta.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
print(out[["test", "n_questions", "RASA", "HYBRID", "NLI", "U_mismatch", "RASA_minus_HYBRID", "RASA_minus_HYBRID_lo",
           "RASA_minus_HYBRID_hi", "RASA_minus_HYBRID_pholm", "HYBRID_minus_NLI", "HYBRID_minus_NLI_pholm"]]
      .round(3).to_string(index=False))
