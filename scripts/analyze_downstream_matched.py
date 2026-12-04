"""Coverage-matched re-analysis of the gated-generation (Part B) run.
Usage: python scripts/analyze_downstream_matched.py results/v4 <gpu dir with nli_pairs.csv, downstream.csv>

Why: the NLI threshold chosen by the pre-specified development-F1 rule is degenerate (it flags ~all sets), so the
pre-specified downstream comparison says little about NLI as a gate. Generation is greedy and shared across
policies, and every evidence set was answered by the `direct` policy, so any threshold policy can be evaluated
offline without new generation. Added post hoc (labelled as such in the paper):
  nli_cov  - NLI threshold chosen on DEVELOPMENT questions (seed 0, same cells) so that NLI flags the same fraction
             of development sets as RASA does at its development-F1 threshold. No test information is used.
  nli_test_matched - descriptive only: NLI threshold set so that its TEST coverage equals RASA's test coverage.
Question-clustered bootstrap (B=2000) for selective accuracy and accuracy (abstain = wrong), RASA minus each.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

run, gpu = Path(sys.argv[1]), Path(sys.argv[2])
B, RNG = 2000, np.random.default_rng(778)
R = pd.read_csv(gpu / "downstream.csv")
NLI = pd.read_csv(next(gpu.glob("nli_pairs.csv*"))).drop_duplicates("pair_id", keep="last")
sets = pd.read_json(run / "gpu_export" / "downstream.jsonl.gz", lines=True)[["qid", "cond", "pair_id", "RASA"]]
th = json.load(open(gpu / "gate_thresholds_used.json"))
DOWN = {"T_RL": ("IND_CONF", "WL_AGREE"), "T_GS": ("GS_CONF", "GS_AGREE"), "T_GX": ("GX_CONF", "GX_AGREE")}
conds = {c for pc in DOWN.values() for c in pc}

# development calibration of the coverage-matched NLI threshold (seed 0 = the seed used for generation)
inst = pd.read_csv(run / "gpu_export" / "instances.csv.gz")
dv = inst[(inst.split == "dev") & (inst.seed == 0) & inst.cond.isin(conds)].merge(NLI[["pair_id", "NLI"]], on="pair_id")
dr = pd.read_csv(run / "dev_scores_seed0.csv.gz")[["qid", "cond", "RASA"]].drop_duplicates(["qid", "cond"])
dv = dv.merge(dr, on=["qid", "cond"], how="left")
rasa_dev_rate = float((dv.RASA >= th["RASA_threshold_devF1"]).mean())
nli_cov_th = float(np.quantile(dv.NLI.values, 1 - rasa_dev_rate, method="higher"))
nli_dev_rate = float((dv.NLI >= nli_cov_th).mean())

D = R[R.policy == "direct"].merge(sets, on=["qid", "cond"], how="left").merge(NLI[["pair_id", "NLI"]], on="pair_id")
assert D.NLI.notna().all() and D.RASA.notna().all()
pol = {}
for t, d in D.groupby("test"):
    d = d.copy()
    d["ab_rasa"] = d.RASA >= th["RASA_threshold_devF1"]
    d["ab_nli_devf1"] = d.NLI >= th["NLI_threshold_devF1"]
    d["ab_nli_cov"] = d.NLI >= nli_cov_th
    k = int(d.ab_rasa.sum())                       # same number of abstentions as RASA on this test
    order = np.argsort(-d.NLI.values, kind="stable")
    ab = np.zeros(len(d), bool); ab[order[:k]] = True
    d["ab_nli_test_matched"] = ab
    pol[t] = d

NAMES = ["rasa", "nli_devf1", "nli_cov", "nli_test_matched"]


def stats(d, w):
    out = {}
    for p in ["direct"] + NAMES:
        ab = np.zeros(len(d), bool) if p == "direct" else d["ab_" + p].values
        ans = ~ab
        c = d.correct.values.astype(bool)
        out[p] = (np.sum(w * ans) / np.sum(w),                                     # coverage
                  np.sum(w * (c & ans)) / max(1e-12, np.sum(w * ans)),             # selective accuracy
                  np.sum(w * (c & ans)) / np.sum(w),                               # accuracy, abstain = wrong
                  np.sum(w * (ab & (d.label.values == 1))) / np.sum(w * (d.label.values == 1)),
                  np.sum(w * (ab & (d.label.values == 0))) / np.sum(w * (d.label.values == 0)))
    return out


rows = []
for t, d in pol.items():
    qs = sorted(d.qid.unique()); qi = d.qid.map({q: i for i, q in enumerate(qs)}).values
    pt = stats(d, np.ones(len(d)))
    bs = []
    for _ in range(B):
        wq = np.bincount(RNG.integers(0, len(qs), len(qs)), minlength=len(qs)).astype(float)
        bs.append(stats(d, wq[qi]))
    for p in ["direct"] + NAMES:
        r = {"test": t, "policy": p, "n_sets": len(d), "n_questions": len(qs),
             "coverage": pt[p][0], "selective_accuracy": pt[p][1], "accuracy_abstain_as_wrong": pt[p][2],
             "abstain_on_conflict": pt[p][3], "abstain_on_agreement": pt[p][4]}
        for j, m in [(1, "selacc"), (2, "acc")]:
            v = np.array([b[p][j] for b in bs]); r[m + "_lo"], r[m + "_hi"] = np.percentile(v, [2.5, 97.5])
            if p != "rasa":
                dd = np.array([b["rasa"][j] - b[p][j] for b in bs])
                r["rasa_minus_" + m] = pt["rasa"][j] - pt[p][j]
                r["rasa_minus_" + m + "_lo"], r["rasa_minus_" + m + "_hi"] = np.percentile(dd, [2.5, 97.5])
        rows.append(r)
out = pd.DataFrame(rows)
(run / "tables").mkdir(exist_ok=True)
out.to_csv(run / "tables" / "downstream_matched.csv", index=False)
meta = {"rasa_dev_flag_rate": rasa_dev_rate, "nli_cov_threshold": nli_cov_th, "nli_dev_flag_rate": nli_dev_rate,
        "n_dev_sets": int(len(dv)), "NLI_threshold_devF1": th["NLI_threshold_devF1"],
        "nli_devF1_dev_flag_rate": float((dv.NLI >= th["NLI_threshold_devF1"]).mean())}
json.dump(meta, open(run / "tables" / "downstream_matched_meta.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
cols = ["test", "policy", "coverage", "selective_accuracy", "selacc_lo", "selacc_hi", "accuracy_abstain_as_wrong",
        "abstain_on_conflict", "abstain_on_agreement", "rasa_minus_selacc", "rasa_minus_selacc_lo",
        "rasa_minus_selacc_hi"]
print(out[cols].round(3).to_string(index=False))
