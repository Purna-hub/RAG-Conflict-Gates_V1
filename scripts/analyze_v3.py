"""V3 analysis: every table, statistic and figure in the v3 manuscript.
Usage: python scripts/analyze_v3.py results/v3 [results/v3_inductive]

Statistics
  * QUESTION-MATCHED tests: a test's AUROC uses only questions that have both a conflict and an agreement evidence set
    in that test (per seed), so positives and negatives come from the same questions.
  * Question-level clustered bootstrap (B=2000): resample questions with replacement, keep all their evidence sets,
    average AUROC over the 5 seeds inside each replicate. 95% percentile intervals.
  * Paired differences RASA - comparator: percentile CI, and a two-sided Wald p-value z = diff / SD_boot(diff) (not
    floored by the bootstrap resolution). Holm correction over ONE family = 8 comparators x 4 primary tests (32).
    Secondary family (stress and real-data tests) corrected separately.
  * Generator-only control: in-sample optimal score using only the generator pair of the two passages
    (P(conflict | generator pair)); an upper bound on what provenance alone can achieve in each test.
  * Generator-stratified and generator-held-out AUROC on the cross-generator test.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scipy.stats import norm  # noqa: E402

from ccgate.construct import COND_GENS  # noqa: E402
from ccgate.experiment import H_TESTS, TESTS, TRAINED, UNSUP, X_TESTS, second_gen  # noqa: E402
from ccgate.features import relation_of  # noqa: E402

run = Path(sys.argv[1] if len(sys.argv) > 1 else "results/v3")
ind_run = Path(sys.argv[2]) if len(sys.argv) > 2 else None
(run / "tables").mkdir(exist_ok=True); (run / "figures").mkdir(exist_ok=True)
B = 2000
RNG = np.random.default_rng(12345)
GATES = UNSUP + list(TRAINED)
COMPARATORS = ["U_neardup", "U_coherence", "U_mismatch", "U_length", "EC_LR", "GBM_STD", "SCAG_plus", "STYLE_CONF"]
PRIMARY = ["T_SUB_HARD", "T_RL", "T_GS", "T_GX"]
KEY = ["T_SUB", "T_SUB_HARD", "T_RL", "T_GS", "T_GX", "T_ALIAS", "T_ALIAS_CTRL", "T_BAL_ALL", "T_LL_OLD", "T_OLD_PAIRS",
       "T_FALSEONLY"]
SEEDS = sorted(int(p.stem.split("seed")[1].split(".")[0]) for p in run.glob("scores_seed*.csv.gz"))
NUM = UNSUP + list(TRAINED) + ["ORACLE_GHO"]


def load(path):
    d = pd.read_csv(path, keep_default_na=False, na_values={g: [""] for g in NUM})
    if "gens" in d:   # generator metadata that is fixed by the condition (older files left it empty)
        miss = d.gens.astype(str) == ""
        d.loc[miss, "gens"] = d.loc[miss, "cond"].map(COND_GENS).fillna("")
    return d


S = {s: load(run / f"scores_seed{s}.csv.gz") for s in SEEDS}


def matched(df, pos, neg):
    d = df[df.cond.isin(pos | neg)]
    qp, qn = set(d.qid[d.cond.isin(pos)]), set(d.qid[d.cond.isin(neg)])
    return d[d.qid.isin(qp & qn)]


class Prep:
    """One seed x test: matched rows, row->question index, per-gate score bins for fast weighted AUROC."""

    def __init__(self, df, pos, neg, qindex, gates, paired=True):
        d = matched(df, pos, neg) if paired else df[df.cond.isin(pos | neg)]
        self.d = d
        self.y = d.cond.isin(pos).values
        self.qi = d.qid.map(qindex).values
        self.bins = {}
        for g in gates:
            v = d[g].values
            ok = ~pd.isna(v)
            u, inv = np.unique(v[ok], return_inverse=True)
            self.bins[g] = (ok, inv, len(u))

    def auc(self, g, w_q):
        ok, inv, nb = self.bins[g]
        w = w_q[self.qi][ok]; y = self.y[ok]
        wp = np.bincount(inv[y], weights=w[y], minlength=nb)
        wn = np.bincount(inv[~y], weights=w[~y], minlength=nb)
        P, N = wp.sum(), wn.sum()
        if P == 0 or N == 0:
            return np.nan
        below = np.concatenate([[0.0], np.cumsum(wn)[:-1]])
        return float((wp * (below + 0.5 * wn)).sum() / (P * N))


def wald(diff_point, boot_diff):
    """Two-sided Wald test with the bootstrap SD as standard error. Returns (z, p, log10 p); log10 p stays finite
    when p underflows double precision."""
    sd = np.nanstd(boot_diff, ddof=1)
    z = abs(diff_point) / sd if sd > 0 else np.inf
    lp = (np.log(2) + norm.logsf(z)) / np.log(10)
    return float(np.sign(diff_point) * z), float(10 ** lp), float(lp)


def wald_p(diff_point, boot_diff):
    return wald(diff_point, boot_diff)[1]


def holm(ps):
    ps = np.asarray(ps, dtype=float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * ps[i])); adj[i] = run_max
    return adj


NQ_UNION = {}


def boot_tests(frames, tests, gates, extra_gates=None, b=B, paired=True):
    """Point estimates and clustered bootstrap draws for every (gate, test)."""
    qids = sorted(set().union(*[set(f.qid) for f in frames.values()]))
    qindex = {q: i for i, q in enumerate(qids)}
    preps = {}
    for t, (pos, neg) in tests.items():
        gl = gates + (extra_gates or {}).get(t, [])
        for s, f in frames.items():
            preps[(s, t)] = Prep(f, pos, neg, qindex, gl, paired)
    ones = np.ones(len(qids))
    pt, bs = {}, {}
    for t in tests:
        gl = gates + (extra_gates or {}).get(t, [])
        for g in gl:
            pt[(g, t)] = np.nanmean([preps[(s, t)].auc(g, ones) for s in frames])
            bs[(g, t)] = np.empty(b)
    for i in range(b):
        w = np.bincount(RNG.integers(0, len(qids), len(qids)), minlength=len(qids)).astype(float)
        for t in tests:
            for g in gates + (extra_gates or {}).get(t, []):
                bs[(g, t)][i] = np.nanmean([preps[(s, t)].auc(g, w) for s in frames])
    nq = {t: len(set(preps[(next(iter(frames)), t)].d.qid)) for t in tests}
    nq_union = {t: len(set().union(*[set(preps[(s, t)].d.qid) for s in frames])) for t in tests}
    for t, v in nq_union.items():  # first (main) call wins; later restricted calls must not overwrite
        NQ_UNION.setdefault(t, v)
    return pt, bs, nq, preps


# ---------------- main evaluation tests ----------------
point, boot, NQ, preps = boot_tests(S, {t: TESTS[t] for t in KEY}, GATES, {"T_GX": ["ORACLE_GHO"]})
for g in GATES:
    point[(g, "WORST")] = min(point[(g, t)] for t in PRIMARY)
    boot[(g, "WORST")] = np.min(np.vstack([boot[(g, t)] for t in PRIMARY]), axis=0)
TCOLS = KEY + ["WORST"]
rows = []
for g in GATES + ["ORACLE_GHO"]:
    r = {"gate": g}
    for t in TCOLS:
        if (g, t) in point:
            lo, hi = np.nanpercentile(boot[(g, t)], [2.5, 97.5])
            r[t], r[t + "_lo"], r[t + "_hi"] = point[(g, t)], lo, hi
    rows.append(r)
T1 = pd.DataFrame(rows)
T1.to_csv(run / "tables" / "auroc_clustered_ci.csv", index=False)
pd.DataFrame([{"test": t, "n_questions": NQ[t]} for t in KEY]).to_csv(run / "tables" / "test_sizes.csv", index=False)

A = pd.read_csv(run / "auroc_per_seed.csv")
A.groupby(["gate", "test"]).auroc.agg(["mean", "std"]).reset_index().to_csv(
    run / "tables" / "auroc_seed_mean_sd.csv", index=False)


def compare(prop, tests, comps, pt, bs):
    res = []
    for t in tests:
        for c in comps:
            d = bs[(prop, t)] - bs[(c, t)]
            dp = pt[(prop, t)] - pt[(c, t)]
            z, p, lp = wald(dp, d)
            res.append({"proposed": prop, "test": t, "comparator": c, "diff": dp, "z": z, "log10_p": lp,
                        "lo": np.nanpercentile(d, 2.5), "hi": np.nanpercentile(d, 97.5), "p_wald": p,
                        "p_boot": max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B)})
    m = len(res)
    order = np.argsort([r_["log10_p"] for r_ in res])
    run_max = -np.inf
    for rank, i in enumerate(order):   # Holm in log space: adj_i = max_{j<=rank} min(1, (m - j) p_(j))
        run_max = max(run_max, min(0.0, np.log10(m - rank) + res[i]["log10_p"]))
        res[i]["log10_p_holm"] = run_max
    for r_, a in zip(res, holm([r_["p_wald"] for r_ in res])):
        r_["p_holm"] = a
        r_["sig_better"] = bool(a < 0.05 and r_["lo"] > 0)
        r_["sig_worse"] = bool(a < 0.05 and r_["hi"] < 0)
    return res


CMP = pd.DataFrame(compare("RASA", PRIMARY, COMPARATORS, point, boot)
                   + compare("RASA_exact", PRIMARY, COMPARATORS, point, boot))
CMP["family"] = "primary (8 comparators x 4 tests, Holm m=32)"
# RASA vs its own ablations and vs the reference oracles (descriptive, separate family)
ABL = pd.DataFrame(compare("RASA", PRIMARY + ["T_ALIAS"], ["RASA_exact", "RASA_noschema", "ORACLE_MATCHED",
                                                         "ORACLE_CONF"], point, boot))
# same- vs cross-generator difference for each gate (bootstrap over the union of questions)
GEN = []
for g in GATES:
    d = boot[(g, "T_GS")] - boot[(g, "T_GX")]
    dp = point[(g, "T_GS")] - point[(g, "T_GX")]
    GEN.append({"gate": g, "T_GS": point[(g, "T_GS")], "T_GX": point[(g, "T_GX")], "diff_GS_minus_GX": dp,
                "lo": np.nanpercentile(d, 2.5), "hi": np.nanpercentile(d, 97.5), "p_wald": wald_p(dp, d)})
GEN = pd.DataFrame(GEN)
GEN.to_csv(run / "tables" / "same_vs_cross_generator.csv", index=False)

# ---------------- strictly controlled alias intervention (v4) ----------------
# Same questions, same retrieved passage, same noise passages and order; only the agreeing passage's gold alias differs.
ACTRL = None
if (S[SEEDS[0]].cond == "ALIAS_CTRL").any():
    aq = set(S[SEEDS[0]].qid[S[SEEDS[0]].cond == "ALIAS_CTRL"])
    SA = {s: S[s][S[s].qid.isin(aq)] for s in SEEDS}
    pa, ba, na, _ = boot_tests(SA, {"T_RL": TESTS["T_RL"], "T_ALIAS_CTRL": TESTS["T_ALIAS_CTRL"]}, GATES)
    DEVc = {s: load(run / f"dev_scores_seed{s}.csv.gz") for s in SEEDS}
    rows_a = []
    for g in GATES:
        d = ba[(g, "T_ALIAS_CTRL")] - ba[(g, "T_RL")]
        dp = pa[(g, "T_ALIAS_CTRL")] - pa[(g, "T_RL")]
        shift, flip = [], []
        for s in SEEDS:
            w = SA[s][SA[s].cond == "WL_AGREE"].set_index("qid")[g]
            c = SA[s][SA[s].cond == "ALIAS_CTRL"].set_index("qid")[g]
            shift.append((c - w.reindex(c.index)).mean())
            dv = DEVc[s][DEVc[s].cond.isin({"IND_CONF", "GS_CONF", "GX_CONF", "WL_AGREE", "GS_AGREE", "GX_AGREE"})]
            y, x = dv.label.values.astype(bool), dv[g].values
            th = max(np.unique(x), key=lambda t: 2 * ((x >= t) & y).sum() / max(1, 2 * ((x >= t) & y).sum()
                                                                            + ((x >= t) & ~y).sum() + ((x < t) & y).sum()))
            flip.append(((c >= th) & ~(w.reindex(c.index) >= th)).mean())
        rows_a.append({"gate": g, "n_questions": na["T_RL"], "T_RL_same_q": pa[(g, "T_RL")],
                       "T_ALIAS_CTRL": pa[(g, "T_ALIAS_CTRL")], "diff": dp, "lo": np.nanpercentile(d, 2.5),
                       "hi": np.nanpercentile(d, 97.5), "mean_score_shift": float(np.mean(shift)),
                       "share_agreements_newly_flagged": float(np.mean(flip))})
    ACTRL = pd.DataFrame(rows_a)
    ACTRL.to_csv(run / "tables" / "alias_controlled.csv", index=False)

# ---------------- generator-only control (provenance upper bound) ----------------
gen_rows = []
for t in ["T_RL", "T_GS", "T_GX", "T_LL_OLD", "T_ALIAS"]:
    vals = []
    for s in SEEDS:
        d = matched(S[s], *TESTS[t]).copy()
        y = d.cond.isin(TESTS[t][0]).values
        rate = pd.Series(y, index=d.index).groupby(d.gens.astype(str)).transform("mean")
        vals.append(roc_auc_score(y, rate) if len(set(y)) == 2 else np.nan)
        share_same = np.mean([str(x).split("|")[0] == str(x).split("|")[-1] for x in d.gens[y]]) if y.any() else np.nan
        share_same_n = np.mean([str(x).split("|")[0] == str(x).split("|")[-1] for x in d.gens[~y]])
    gen_rows.append({"test": t, "generator_only_auroc": float(np.mean(vals)),
                     "same_generator_share_conflict": share_same, "same_generator_share_agreement": share_same_n})
GENONLY = pd.DataFrame(gen_rows)
GENONLY.to_csv(run / "tables" / "generator_only_control.csv", index=False)

# ---------------- generator-stratified / held-out (cross-generator test) ----------------
strat_rows = []
SG = ["RASA", "RASA_exact", "U_mismatch", "U_length", "GBM_STD", "ORACLE_MATCHED", "ORACLE_GHO"]
for s in SEEDS:
    S[s]["g2"] = S[s].gens.map(second_gen)
gx_gens = sorted(set(S[SEEDS[0]].loc[S[SEEDS[0]].cond.isin({"GX_CONF", "GX_AGREE"}), "g2"]))
for gname in gx_gens:
    sub = {s: S[s][S[s].cond.isin({"GX_CONF", "GX_AGREE"}) & (S[s].g2 == gname)] for s in SEEDS}
    rq = sorted(set().union(*[set(x.qid) for x in sub.values()]))
    qi = {q: i for i, q in enumerate(rq)}
    pr = {s: Prep(sub[s].assign(cond=sub[s].cond), {"GX_CONF"}, {"GX_AGREE"}, qi, SG) for s in SEEDS}
    # Prep.matched would drop everything (a generator cannot be both right and wrong on one question), so use all
    for s in SEEDS:
        d = sub[s]
        pr[s].d, pr[s].y, pr[s].qi = d, (d.cond == "GX_CONF").values, d.qid.map(qi).values
        pr[s].bins = {}
        for g in SG:
            u, inv = np.unique(d[g].values, return_inverse=True)
            pr[s].bins[g] = (np.ones(len(d), bool), inv, len(u))
    n_pos = int((sub[SEEDS[0]].cond == "GX_CONF").sum())
    for g in SG:
        pt_ = np.nanmean([pr[s].auc(g, np.ones(len(rq))) for s in SEEDS])
        bs_ = []
        for _ in range(1000):
            w = np.bincount(RNG.integers(0, len(rq), len(rq)), minlength=len(rq)).astype(float)
            bs_.append(np.nanmean([pr[s].auc(g, w) for s in SEEDS]))
        lo, hi = np.nanpercentile(bs_, [2.5, 97.5])
        strat_rows.append({"generator": gname, "gate": g, "n_per_cell": n_pos, "auroc": pt_, "lo": lo, "hi": hi})
STRAT = pd.DataFrame(strat_rows)
STRAT.to_csv(run / "tables" / "generator_stratified.csv", index=False)

# ---------------- per-relation (matched, clustered CI) ----------------
q2rel = {q: relation_of(qs) for q, qs in S[SEEDS[0]][["qid", "question"]].drop_duplicates().values}
rel_rows = []
RG = ["RASA", "RASA_noschema", "GBM_STD", "U_mismatch", "ORACLE_MATCHED"]
for t in ["T_SUB_HARD", "T_RL", "T_GS", "T_GX"]:
    pos, neg = TESTS[t]
    for rel in sorted(set(q2rel.values())):
        sub = {s: S[s][S[s].qid.map(q2rel) == rel] for s in SEEDS}
        d0 = matched(sub[SEEDS[0]], pos, neg)
        npos, nneg = int(d0.cond.isin(pos).sum()), int((~d0.cond.isin(pos)).sum())
        if npos < 10 or nneg < 10:
            continue
        rq = sorted(set().union(*[set(matched(x, pos, neg).qid) for x in sub.values()]))
        qi = {q: i for i, q in enumerate(rq)}
        pr = {s: Prep(sub[s], pos, neg, qi, RG) for s in SEEDS}
        for g in RG:
            pt_ = np.nanmean([pr[s].auc(g, np.ones(len(rq))) for s in SEEDS])
            bs_ = []
            for _ in range(500):
                w = np.bincount(RNG.integers(0, len(rq), len(rq)), minlength=len(rq)).astype(float)
                bs_.append(np.nanmean([pr[s].auc(g, w) for s in SEEDS]))
            lo, hi = np.nanpercentile(bs_, [2.5, 97.5])
            rel_rows.append({"test": t, "relation": rel, "gate": g, "n_questions": npos, "auroc": pt_, "lo": lo,
                             "hi": hi})
REL = pd.DataFrame(rel_rows)
REL.to_csv(run / "tables" / "per_relation_clustered.csv", index=False)

# ---------------- operating points (thresholds chosen on development questions only) ----------------
DEV = {s: load(run / f"dev_scores_seed{s}.csv.gz") for s in SEEDS}
CONF = {"IND_CONF", "GS_CONF", "GX_CONF"}
AGREE = {"WL_AGREE", "GS_AGREE", "GX_AGREE"}
op_rows = []
for g in GATES:
    for s in SEEDS:
        dv = DEV[s][DEV[s].cond.isin(CONF | AGREE)]
        y = dv.cond.isin(CONF).values; sc = dv[g].values
        cands = np.unique(sc)
        prec, f1s = [], []
        for th in cands:
            pred = sc >= th; tp = (pred & y).sum(); fp = (pred & ~y).sum(); fn = (~pred & y).sum()
            f1s.append(2 * tp / max(1, 2 * tp + fp + fn)); prec.append(tp / max(1, tp + fp))
        th_f1 = cands[int(np.argmax(f1s))]
        ok = [t for t, p_ in zip(cands, prec) if p_ >= 0.9]
        th_p90 = min(ok) if ok else np.inf
        th_r90, th_r80 = np.quantile(sc[y], 0.10), np.quantile(sc[y], 0.20)
        for t in ["T_RL", "T_GS", "T_GX", "T_BAL_ALL", "T_SUB_HARD"]:
            pos, neg = TESTS[t]
            d = matched(S[s], pos, neg)
            yt = d.cond.isin(pos).values; st = d[g].values

            def prf(th):
                pred = st >= th; tp = (pred & yt).sum(); fp = (pred & ~yt).sum(); fn = (~pred & yt).sum()
                return tp / max(1, tp + fp), tp / max(1, tp + fn), 2 * tp / max(1, 2 * tp + fp + fn), fp / max(1, (~yt).sum())
            p1, r1, f1, fpr1 = prf(th_f1)
            pp, rp, _, fprp = prf(th_p90)
            op_rows.append({"gate": g, "seed": s, "test": t, "precision": p1, "recall": r1, "f1": f1, "fpr": fpr1,
                            "precision_at_devP90": pp, "recall_at_devP90": rp, "fpr_at_devP90": fprp,
                            "fpr_at_devR90": float((st[~yt] >= th_r90).mean()),
                            "recall_at_devR90": float((st[yt] >= th_r90).mean()),
                            "fpr_at_devR80": float((st[~yt] >= th_r80).mean()),
                            "recall_at_devR80": float((st[yt] >= th_r80).mean()),
                            "share_conflicts_scored_min": float((st[yt] <= st.min()).mean()),
                            "auprc": average_precision_score(yt, st), "prevalence": yt.mean()})
OP = pd.DataFrame(op_rows).groupby(["gate", "test"]).mean(numeric_only=True).drop(columns="seed").reset_index()
OP.to_csv(run / "tables" / "operating_point.csv", index=False)

# ---------------- secondary family: hedged (paired), CONFLICTS (real data) ----------------
EXTF = {"hedged": ({t: H_TESTS[t] for t in H_TESTS}, "hedged_scores_seed{}.csv.gz"),
        "x": ({"X_FACT": X_TESTS["X_FACT"], "X_ANY": X_TESTS["X_ANY"]}, "x_scores_seed{}.csv.gz")}
ext_pt, ext_bs, ext_nq = {}, {}, {}
for name, (tests, pat) in EXTF.items():
    E = {s: load(run / pat.format(s)) for s in SEEDS}
    p_, b_, n_, _ = boot_tests(E, tests, GATES, b=1000, paired=(name == "hedged"))
    ext_pt.update(p_); ext_bs.update(b_); ext_nq.update(n_)
for t in ["T_ALIAS"]:
    for g in GATES:
        ext_pt[(g, t)], ext_bs[(g, t)] = point[(g, t)], boot[(g, t)][:1000]
    ext_nq[t] = NQ[t]
ext_rows = []
for (g, t), v in ext_pt.items():
    lo, hi = np.nanpercentile(ext_bs[(g, t)], [2.5, 97.5])
    ext_rows.append({"test": t, "gate": g, "auroc": v, "lo": lo, "hi": hi, "n_questions": ext_nq[t]})
EXT = pd.DataFrame(ext_rows)
EXT.to_csv(run / "tables" / "secondary_tests.csv", index=False)
SEC = pd.DataFrame(compare("RASA", ["T_ALIAS", "T_HEDGED", "X_FACT"], COMPARATORS, ext_pt, ext_bs))
SEC["family"] = "secondary (8 comparators x 3 tests, Holm m=24)"
pd.concat([CMP, SEC]).to_csv(run / "tables" / "rasa_vs_comparators.csv", index=False)
ABL.to_csv(run / "tables" / "rasa_vs_ablations_oracles.csv", index=False)
# real data: every gate against the length heuristic (is any lightweight gate reliably better than length?)
LENX = []
for g in GATES:
    if g == "U_length":
        continue
    d = ext_bs[(g, "X_FACT")] - ext_bs[("U_length", "X_FACT")]
    dp = ext_pt[(g, "X_FACT")] - ext_pt[("U_length", "X_FACT")]
    z, p, lp = wald(dp, d)
    LENX.append({"gate": g, "diff_vs_length": dp, "lo": np.nanpercentile(d, 2.5), "hi": np.nanpercentile(d, 97.5),
                 "z": z, "p": p})
LENX = pd.DataFrame(LENX)
LENX["p_holm"] = holm(LENX.p.values)
LENX.to_csv(run / "tables" / "conflicts_vs_length.csv", index=False)
RGBm = A[A.test.isin(["R_SUB", "R_CROSS"])].groupby(["gate", "test"]).auroc.mean().unstack()
RGBm.to_csv(run / "tables" / "external_rgb.csv")

# ---------------- inductive vs transductive ----------------
IND = None
if ind_run and list(ind_run.glob("scores_seed*.csv.gz")):
    # computed from the per-seed score files (question-matched, same definition as the transductive tables)
    from ccgate.experiment import auroc as _auroc
    rows_i = []
    for f in sorted(ind_run.glob("scores_seed*.csv.gz")):
        di = load(f)
        sd = int(f.stem.split("seed")[1].split(".")[0])
        for t in KEY:
            for g in GATES:
                rows_i.append({"seed": sd, "gate": g, "test": t, "auroc": _auroc(di, g, *TESTS[t])})
    Ai = pd.DataFrame(rows_i)
    mi = Ai.groupby(["gate", "test"]).auroc.mean().rename("inductive")
    mt = pd.Series({(g, t): point[(g, t)] for g in GATES for t in KEY}, name="transductive")
    mt.index.names = ["gate", "test"]
    IND = pd.concat([mt, mi], axis=1).dropna().reset_index()
    IND["delta"] = IND.inductive - IND.transductive
    IND["n_seeds_inductive"] = Ai.seed.nunique()
    IND.to_csv(run / "tables" / "inductive_vs_transductive.csv", index=False)

# ---------------- figure (legible at journal column width) ----------------
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(figsize=(6.8, 3.45))
order = ["U_coherence", "U_mismatch", "EC_LR", "GBM_STD", "SCAG_plus", "RASA"]
labels = ["Coherence", "Mismatch", "Logistic\nregression", "GBM", "SCAG+", "RASA"]
spec = [("T_SUB", "Substituted vs original", "#4C72B0", ""),
        ("T_SUB_HARD", "Substituted vs near-copy edit", "#8172B3", "\\\\\\\\"),
        ("T_RL", "Retrieved + LLM", "#DD8452", "////"),
        ("T_GS", "LLM + LLM, same generator", "#55A868", "...."),
        ("T_GX", "LLM + LLM, cross generator", "#C44E52", "xxxx")]
xs = np.arange(len(order)); w = 0.16
for j, (t, lab, col, h) in enumerate(spec):
    m = np.array([point[(g, t)] for g in order])
    lo = np.array([T1[T1.gate == g][t + "_lo"].iloc[0] for g in order])
    hi = np.array([T1[T1.gate == g][t + "_hi"].iloc[0] for g in order])
    ax.bar(xs + (j - 2) * w, m, w, yerr=[m - lo, hi - m], capsize=1.5, label=lab, color=col, hatch=h,
           edgecolor="black", linewidth=0.4, error_kw={"linewidth": 0.7})
ax.axhline(0.5, color="black", lw=0.9, ls="--", label="Chance (0.5)")
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=10)
ax.set_xlim(-0.55, len(order) - 0.45)
ax.set_ylabel("AUROC (95% CI)", fontsize=10); ax.set_ylim(0, 1.05)
ax.tick_params(axis="y", labelsize=10)
ax.legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False,
          title="Evidence construction (conflict vs agreement)", title_fontsize=9.5, columnspacing=1.2,
          handlelength=2.2)
fig.tight_layout(); fig.savefig(run / "figures" / "fig_construction_gap.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(run / "figures" / "fig_construction_gap.png", dpi=300, bbox_inches="tight", pad_inches=0.03)

summary = {"seeds": SEEDS, "B": B, "n_eval_questions": len(S[SEEDS[0]].qid.unique()), "test_sizes": NQ,
           "test_sizes_union_over_seeds": NQ_UNION,
           "data": json.load(open(run / "data_stats.json")), "meta": json.load(open(run / "run_meta.json")),
           "n_configs_tried": sum(1 for _ in open(run / "tuning_log.jsonl")),
           "point": {f"{g}|{t}": v for (g, t), v in point.items()},
           "ci": {f"{r['gate']}|{t}": [r[t + "_lo"], r[t + "_hi"]] for _, r in T1.iterrows() for t in TCOLS
                  if t + "_lo" in r and not pd.isna(r.get(t + "_lo"))},
           "cmp": pd.concat([CMP, SEC]).to_dict(orient="records"), "abl": ABL.to_dict(orient="records"),
           "gen": GEN.to_dict(orient="records"), "genonly": GENONLY.to_dict(orient="records"),
           "strat": STRAT.to_dict(orient="records"), "lenx": LENX.to_dict(orient="records"),
           "alias_ctrl": ACTRL.to_dict(orient="records") if ACTRL is not None else None, "rel": REL.to_dict(orient="records"),
           "op": OP.to_dict(orient="records"), "ext": EXT.to_dict(orient="records"),
           "rgb": {g: RGBm.loc[g].to_dict() for g in RGBm.index},
           "inductive": IND.to_dict(orient="records") if IND is not None else None}
json.dump(summary, open(run / "stats_v3.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250)
print(T1[["gate"] + TCOLS].round(3).to_string(index=False))
print(pd.Series(NQ))
print(pd.concat([CMP, SEC])[lambda x: x.proposed == "RASA"][["test", "comparator", "diff", "lo", "hi", "z", "log10_p_holm", "sig_better", "sig_worse"]]
      .to_string(index=False))
print(GENONLY.round(3).to_string(index=False))
print(GEN.round(3).to_string(index=False))
print(STRAT[STRAT.gate.isin(["RASA", "GBM_STD", "ORACLE_MATCHED", "ORACLE_GHO"])].round(3).to_string(index=False))
print(EXT[EXT.gate.isin(["RASA", "U_mismatch", "U_length", "GBM_STD", "ORACLE_MATCHED"])].round(3).to_string(index=False))
if IND is not None:
    print("max |delta| inductive:", IND.delta.abs().max())
