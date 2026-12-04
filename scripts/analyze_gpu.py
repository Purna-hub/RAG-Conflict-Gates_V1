"""Analyse the GPU outputs of kaggle_nli_downstream.py against the CPU results, on identical instances.
Usage: python scripts/analyze_gpu.py results/v3 <dir with nli_pairs.csv [downstream.csv gate_thresholds_used.json]>
Writes results/v3/tables/nli_vs_rasa.csv and (if present) downstream_summary.csv.
Same statistics as analyze_v3.py: question-matched tests, question-clustered bootstrap (B=2000) with the 5 seeds
averaged inside each replicate, paired difference RASA - NLI with percentile CI and bootstrap-SE Wald p."""
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ccgate.experiment import H_TESTS, TESTS, X_TESTS  # noqa: E402

run, gpu = Path(sys.argv[1]), Path(sys.argv[2])
B, RNG = 2000, np.random.default_rng(777)
inst = pd.read_csv(run / "gpu_export" / "instances.csv.gz")
nli = pd.read_csv(next(gpu.glob("nli_pairs.csv*")))
inst = inst.merge(nli[["pair_id", "NLI", "sec"]], on="pair_id", how="left")
SRC = {"eval": "scores_seed{}.csv.gz", "dev": "dev_scores_seed{}.csv.gz", "hedged": "hedged_scores_seed{}.csv.gz",
       "x": "x_scores_seed{}.csv.gz"}
frames = []
for split, pat in SRC.items():
    for s in range(5):
        f = run / pat.format(s)
        if f.exists():
            d = pd.read_csv(f)[["qid", "cond", "RASA"]].drop_duplicates(["qid", "cond"])
            m = inst[(inst.split == split) & (inst.seed == s)].merge(d, on=["qid", "cond"], how="left")
            frames.append(m)
D = pd.concat(frames, ignore_index=True)
TT = {**{t: TESTS[t] for t in ["T_SUB_HARD", "T_RL", "T_GS", "T_GX", "T_ALIAS", "T_ALIAS_CTRL"]}, **H_TESTS,
      "X_FACT": X_TESTS["X_FACT"], "X_ANY": X_TESTS["X_ANY"]}
SPLIT = {t: "eval" for t in TESTS} | {"T_HEDGED": "hedged", "X_FACT": "x", "X_ANY": "x"}


def wauc(y, sc, w):
    u, inv = np.unique(sc, return_inverse=True)
    wp = np.bincount(inv[y], weights=w[y], minlength=len(u)); wn = np.bincount(inv[~y], weights=w[~y], minlength=len(u))
    below = np.concatenate([[0.0], np.cumsum(wn)[:-1]])
    return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def f1_threshold(y, x):
    best, bt = -1, None
    for t in np.unique(x):
        tp = ((x >= t) & y).sum(); fp = ((x >= t) & ~y).sum(); fn = ((x < t) & y).sum()
        f = 2 * tp / max(1, 2 * tp + fp + fn)
        if f > best:
            best, bt = f, t
    return bt


rows = []
for t, (pos, neg) in TT.items():
    d = D[(D.split == SPLIT[t]) & D.cond.isin(pos | neg)].dropna(subset=["NLI", "RASA"])
    if SPLIT[t] != "x":   # CONFLICTS queries are single evidence sets: not question-paired
        qp, qn = set(d.qid[d.cond.isin(pos)]), set(d.qid[d.cond.isin(neg)])
        d = d[d.qid.isin(qp & qn)]
    qs = sorted(d.qid.unique()); qi = {q: i for i, q in enumerate(qs)}
    per = [(g.cond.isin(pos).values, g.qid.map(qi).values, g) for _, g in d.groupby("seed")]
    one = np.ones(len(qs))
    pt = {g: np.mean([wauc(y, gg[g].values, one[q]) for y, q, gg in per]) for g in ("RASA", "NLI")}
    bs = {g: np.empty(B) for g in ("RASA", "NLI")}
    for b in range(B):
        w = np.bincount(RNG.integers(0, len(qs), len(qs)), minlength=len(qs)).astype(float)
        for g in bs:
            bs[g][b] = np.mean([wauc(y, gg[g].values, w[q]) for y, q, gg in per])
    diff = bs["RASA"] - bs["NLI"]
    z = (pt["RASA"] - pt["NLI"]) / diff.std(ddof=1)
    p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    r = {"test": t, "n_questions": len(qs)}
    for g in ("RASA", "NLI"):
        r[g], (r[g + "_lo"], r[g + "_hi"]) = pt[g], np.percentile(bs[g], [2.5, 97.5])
        r[g + "_auprc"] = np.mean([average_precision_score(y, gg[g].values) for y, _, gg in per])
    r.update({"diff": pt["RASA"] - pt["NLI"], "diff_lo": np.percentile(diff, 2.5),
              "diff_hi": np.percentile(diff, 97.5), "p_wald": p})
    # operating point at the development-F1 threshold (development questions, balanced cells)
    if SPLIT[t] == "eval":
        dv = D[(D.split == "dev") & D.cond.isin(pos | neg)].dropna(subset=["NLI"])
        th = f1_threshold(dv.cond.isin(pos).values, dv.NLI.values)
        y, x = d.cond.isin(pos).values, d.NLI.values
        tp = ((x >= th) & y).sum(); fp = ((x >= th) & ~y).sum(); fn = ((x < th) & y).sum()
        r.update({"NLI_precision": tp / max(1, tp + fp), "NLI_recall": tp / max(1, tp + fn),
                  "NLI_f1": 2 * tp / max(1, 2 * tp + fp + fn)})
    rows.append(r)
out = pd.DataFrame(rows)
# Holm over the tests (one family: RASA - NLI on every test)
order = np.argsort(out.p_wald.values); m = len(out); adj = np.empty(m); run_max = 0.0
for rank, i in enumerate(order):
    run_max = max(run_max, min(1.0, (m - rank) * out.p_wald.values[i])); adj[i] = run_max
out["p_holm"] = adj
out["NLI_gpu_ms_per_set"] = 1000 * D.drop_duplicates("pair_id").sec.mean()
out.to_csv(run / "tables" / "nli_vs_rasa.csv", index=False)
print(out.round(3).to_string(index=False))

ds = gpu / "downstream.csv"
if ds.exists():
    R = pd.read_csv(ds)
    g = R.groupby(["test", "policy"])
    S = pd.DataFrame({
        "coverage": g.abstained.apply(lambda a: 1 - a.mean()),
        "selective_accuracy": g.apply(lambda x: x[~x.abstained].correct.mean()),
        "accuracy_abstain_as_wrong": g.correct.mean(),
        "abstain_on_conflict": g.apply(lambda x: x[x.label == 1].abstained.mean()),
        "abstain_on_agreement": g.apply(lambda x: x[x.label == 0].abstained.mean()),
        "accuracy_on_conflict_answered": g.apply(lambda x: x[(x.label == 1) & ~x.abstained].correct.mean()),
        "n_sets": g.size()}).reset_index()
    S.to_csv(run / "tables" / "downstream_summary.csv", index=False)
    print(S.round(3).to_string(index=False))
    json.dump(json.load(open(gpu / "gate_thresholds_used.json")), open(run / "gpu_thresholds.json", "w"))
