"""Cross-construction evaluation of knowledge-conflict gates.

Design: generator-balanced 2x2 (GS_*, GX_*) replaces the generator-confounded LLM+LLM test; the
ORACLE_MATCHED regime is retrained on source- AND generator-matched cells; ORACLE_GHO holds each cross-generator
model out of training; every AUROC is computed on the questions that have BOTH a positive and a negative evidence
set in that test (question-matched); paraphrased-alias agreement and a paired hedged-conflict set are scored under
the same 5-seed protocol.

Protocol (per seed s in 0..4):
  1. Questions: conflictQA clean subset with the true retrieved passage naming the subject; the 300 frozen
     development questions (configs/dev_questions.json) are scored but never used for evaluation.
  2. Split evaluation *questions* into 5 folds (shuffled with s); a question is never in train and test.
  3. Trained gates: tuned on an inner 80/20 question split of the TRAINING construction only, refit, scored on
     the held-out fold. Unsupervised gates need no training.
  mode="transductive": evidence sets built once per seed, noise drawn from all evaluation questions, IDF over all
                       evaluation passages (label-free).
  mode="inductive":    per fold, training and test evidence sets are built separately with fold-local noise
                       pools, and IDF is fitted on training-fold passages only.
Training regimes (from training-fold questions):
  STD             SUB_CONF vs ONE_T                                         (current practice)
  SCT             SUB_CONF vs ONE_T + SUB_EDIT                              (slot-contrastive)
  ORACLE_CONF     independent conflicts vs consistent sets, SOURCE-CONFOUNDED (conflicts are R+L, agreements R+R or L+L)
  ORACLE_MATCHED  independent conflicts vs consistent sets, SOURCE-MATCHED (R+L and L+L on both sides)
"""
from __future__ import annotations

import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .construct import build_sets, load_conflictqa, load_conflicts_external, load_hedged_sets, load_rgb_sets
from .features import IDF, featurize, unsupervised_scores

REGIMES = {
    "STD": ({"SUB_CONF"}, {"ONE_T"}),
    "SCT": ({"SUB_CONF"}, {"ONE_T", "SUB_EDIT"}),
    "ORACLE_CONF": ({"IND_CONF", "IND_CONF_L"}, {"ONE_T", "IND_CONS_W", "IND_CONS_L", "ONE_F"}),
    # v3: source- and generator-matched (R+L, same-generator L+L, cross-generator L+L on both sides)
    "ORACLE_MATCHED": ({"IND_CONF", "GS_CONF", "GX_CONF"}, {"WL_AGREE", "GS_AGREE", "GX_AGREE", "ONE_T", "ONE_L"}),
}
TESTS = {  # name: (positive conds, negative conds)
    "T_SUB": ({"SUB_CONF"}, {"ONE_T"}),
    "T_SUB_HARD": ({"SUB_CONF"}, {"SUB_EDIT"}),
    "T_RL": ({"IND_CONF"}, {"WL_AGREE"}),                 # retrieved+ChatGPT conflict vs agreement
    "T_GS": ({"GS_CONF"}, {"GS_AGREE"}),                  # same generator (ChatGPT+ChatGPT) conflict vs agreement
    "T_GX": ({"GX_CONF"}, {"GX_AGREE"}),                  # cross generator, exactly generator-balanced
    "T_ALIAS": ({"IND_CONF"}, {"ALIAS_AGREE"}),           # agreement with a token-disjoint answer alias
    "T_ALIAS_CTRL": ({"IND_CONF"}, {"ALIAS_CTRL"}),       # same, as a one-variable intervention on WL_AGREE sets
    "T_BAL_ALL": ({"IND_CONF", "GS_CONF", "GX_CONF"}, {"WL_AGREE", "GS_AGREE", "GX_AGREE"}),
    "T_LL_OLD": ({"LL_CONF"}, {"LL_AGREE"}),              # v2 LLM+LLM test (generator-confounded)
    "T_OLD_PAIRS": ({"IND_CONF"}, {"IND_CONS_W", "IND_CONS_L"}),   # v1 test (source-confounded), for comparison
    "T_FALSEONLY": ({"ONE_F"}, {"ONE_T"}),
}
RGB_TESTS = {"R_SUB": ({"RGB_SUB"}, {"RGB_ONE", "RGB_CONS"}), "R_CROSS": ({"RGB_CROSS"}, {"RGB_ONE", "RGB_CONS"})}
H_TESTS = {"T_HEDGED": ({"HEDGED_CONF"}, {"HEDGED_AGREE"})}
X_TESTS = {"X_FACT": ({"X_FACT"}, {"X_NONE", "X_COMPL"}), "X_ANY": ({"X_FACT", "X_OPINION"}, {"X_NONE", "X_COMPL"})}

BASE = ["rel", "coh", "dup", "mm"]
ALL_PLUS = BASE + ["slot", "rasa"]
TRAINED = {
    "EC_LR": ("lr", ["rel", "mm"], "STD"),               # EvidenceConflict-style LR (no NLI)
    "GBM_STD": ("gbm", BASE, "STD"),                     # learned baseline, current-practice training
    "SCAG_plus": ("gbm", ALL_PLUS, "SCT"),               # trained variant with RASA features
    "STYLE_CONF": ("gbm", ["sty"], "ORACLE_CONF"),       # provenance control: style only, confounded training
    "ORACLE_CONF": ("gbm", ALL_PLUS, "ORACLE_CONF"),     # reference: trained on independent conflicts, confounded
    "ORACLE_MATCHED": ("gbm", ALL_PLUS, "ORACLE_MATCHED"),  # reference: trained on source-matched independent data
}
UNSUP = ["U_neardup", "U_coherence", "U_mismatch", "U_length", "RASA", "RASA_exact", "RASA_noschema"]
EXTRA = ["ORACLE_GHO"]   # generator-held-out reference oracle; defined on GX rows only
GRID = {"lr": [{"C": c} for c in (0.1, 1.0, 10.0)],
        "gbm": [{"learning_rate": lr, "max_depth": d} for lr in (0.05, 0.1) for d in (3, 6)]}
FEAT_GROUPS = set(ALL_PLUS + ["sty"])


def make_model(kind: str, params: dict, seed: int):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=200, random_state=seed, **params)


def cols_for(groups, columns):
    return [c for c in columns if c.split("_")[0] in groups]


_IDF = None


def _feat(rec):
    return featurize(rec, _IDF)


def featurize_all(recs: list[dict], idf: IDF, procs: int = 2) -> pd.DataFrame:
    global _IDF
    _IDF = idf
    with Pool(procs) as pool:
        feats = pool.map(_feat, recs, chunksize=200)
    df = pd.DataFrame(feats)
    meta = pd.DataFrame([{k: r.get(k, "") for k in ("qid", "question", "cond", "label", "gens")} for r in recs])
    us = pd.DataFrame([unsupervised_scores(f) for f in feats])
    return pd.concat([meta, df, us], axis=1)


def matched(df, pos, neg):
    """Rows of a test restricted to questions that have at least one positive AND one negative evidence set."""
    d = df[df.cond.isin(pos | neg)]
    qp = set(d.qid[d.cond.isin(pos)]); qn = set(d.qid[d.cond.isin(neg)])
    return d[d.qid.isin(qp & qn)]


def auroc(df, score, pos, neg):
    d = matched(df, pos, neg)
    d = d[d[score].notna()]
    y = d.cond.isin(pos).astype(int)
    return float(roc_auc_score(y, d[score])) if y.nunique() == 2 else float("nan")


def second_gen(gens: str) -> str:
    parts = str(gens).split("|")
    return parts[1] if len(parts) > 1 else ""


def gho_scores(train: pd.DataFrame, test: pd.DataFrame, cols, params, seed) -> pd.Series:
    """Generator-held-out oracle: for each cross-generator model g, train ORACLE_MATCHED on rows that never involve g
    and score only the test-fold GX rows whose second passage was written by g."""
    out = pd.Series(np.nan, index=test.index)
    gx = test.cond.isin({"GX_CONF", "GX_AGREE"})
    for g in sorted(set(test.loc[gx, "gens"].map(second_gen))):
        tr = train[~train.gens.astype(str).str.split("|").map(lambda xs, g=g: g in xs)]
        m = make_model("gbm", params, seed).fit(tr[cols], tr.y)
        idx = test.index[gx & (test.gens.map(second_gen) == g)]
        out.loc[idx] = m.predict_proba(test.loc[idx, cols])[:, 1]
    return out


def regime_rows(df, regime):
    pos, neg = REGIMES[regime]
    d = df[df.cond.isin(pos | neg)].copy()
    d["y"] = d.cond.isin(pos).astype(int)
    return d


def tune_and_fit(train, kind, cols, seed, log, tag):
    qids = sorted(train.qid.unique())
    rng = random.Random(seed); rng.shuffle(qids)
    val_q = set(qids[: max(1, len(qids) // 5)])
    tr, va = train[~train.qid.isin(val_q)], train[train.qid.isin(val_q)]
    best, best_auc = None, -1.0
    for p in GRID[kind]:
        m = make_model(kind, p, seed).fit(tr[cols], tr.y)
        a = roc_auc_score(va.y, m.predict_proba(va[cols])[:, 1]) if va.y.nunique() == 2 else float("nan")
        log.append({"tag": tag, "params": p, "inner_val_auroc": a})
        if a > best_auc:
            best, best_auc = p, a
    return make_model(kind, best, seed).fit(train[cols], train.y), best


def run_seed(seed, ev_items, dev_items, rgb_path, x_path, idf_all, procs=2, folds=5, mode="transductive"):
    t0 = time.time()
    qids = sorted(it.qid for it in ev_items); random.Random(seed).shuffle(qids)
    fold_of = {q: i % folds for i, q in enumerate(qids)}
    tune_log, chosen, parts = [], [], []
    if mode == "transductive":
        df = featurize_all(build_sets(ev_items, seed), idf_all, procs)
        df["fold"] = df.qid.map(fold_of)
        feat_cols = [c for c in df.columns if c.split("_")[0] in FEAT_GROUPS]
        for name in list(TRAINED) + EXTRA:
            df[name] = np.nan
        for k in range(folds):
            tr_all, te = df[df.fold != k], df.fold == k
            for name, (kind, groups, regime) in TRAINED.items():
                cols = cols_for(groups, feat_cols)
                model, best = tune_and_fit(regime_rows(tr_all, regime), kind, cols, seed * 100 + k, tune_log,
                                           f"s{seed}f{k}:{name}")
                df.loc[te, name] = model.predict_proba(df.loc[te, cols])[:, 1]
                chosen.append({"seed": seed, "fold": k, "gate": name, "params": best})
                if name == "ORACLE_MATCHED":
                    g = gho_scores(regime_rows(tr_all, "ORACLE_MATCHED"), df[te], cols, best, seed * 100 + k)
                    df.loc[g.index, "ORACLE_GHO"] = g
        full = df
    else:  # inductive: fold-local pools and training-only IDF
        for k in range(folds):
            tr_items = [it for it in ev_items if fold_of[it.qid] != k]
            te_items = [it for it in ev_items if fold_of[it.qid] == k]
            idf_k = IDF(_idf_docs(tr_items))
            tr = featurize_all(build_sets(tr_items, seed * 10 + k, pool_items=tr_items), idf_k, procs)
            te = featurize_all(build_sets(te_items, seed * 10 + k + 5, pool_items=te_items), idf_k, procs)
            feat_cols = [c for c in tr.columns if c.split("_")[0] in FEAT_GROUPS]
            for name, (kind, groups, regime) in TRAINED.items():
                cols = cols_for(groups, feat_cols)
                model, best = tune_and_fit(regime_rows(tr, regime), kind, cols, seed * 100 + k, tune_log,
                                           f"s{seed}f{k}:{name}")
                te[name] = model.predict_proba(te[cols])[:, 1]
                chosen.append({"seed": seed, "fold": k, "gate": name, "params": best})
                if name == "ORACLE_MATCHED":
                    te["ORACLE_GHO"] = gho_scores(regime_rows(tr, "ORACLE_MATCHED"), te, cols, best, seed * 100 + k)
            te["fold"] = k
            parts.append(te)
        full = pd.concat(parts, ignore_index=True)
        feat_cols = [c for c in full.columns if c.split("_")[0] in FEAT_GROUPS]
    gates = UNSUP + list(TRAINED)
    rows = [{"seed": seed, "gate": g, "test": t, "auroc": auroc(full, g, p, n)}
            for g in gates for t, (p, n) in TESTS.items()]
    rows += [{"seed": seed, "gate": "ORACLE_GHO", "test": "T_GX", "auroc": auroc(full, "ORACLE_GHO", *TESTS["T_GX"])}]
    out = {"auroc": rows, "tune_log": tune_log, "chosen": chosen, "counts": full.cond.value_counts().to_dict()}
    keep = ["qid", "question", "cond", "label", "gens", "fold"] + gates + EXTRA
    out["scores"] = full[keep]
    if mode == "transductive":
        # external zero-shot sets: refit trained gates on all evaluation questions with fold-0 params
        ext = {"rgb": featurize_all(load_rgb_sets(rgb_path, seed), idf_all, procs),
               "x": featurize_all(load_conflicts_external(x_path, seed), idf_all, procs),
               "dev": featurize_all(build_sets(dev_items, seed, pool_items=dev_items), idf_all, procs),
               "hedged": featurize_all(load_hedged_sets(CQA_ROOT, seed, ev_items, EXCLUDE), idf_all, procs)}
        for name, (kind, groups, regime) in TRAINED.items():
            cols = cols_for(groups, feat_cols)
            p0 = next(c["params"] for c in chosen if c["gate"] == name and c["fold"] == 0)
            rr = regime_rows(full, regime)
            m = make_model(kind, p0, seed).fit(rr[cols], rr.y)
            for e in ext.values():
                e[name] = m.predict_proba(e[cols])[:, 1]
        for g in gates:
            for t, (p, n) in RGB_TESTS.items():
                rows.append({"seed": seed, "gate": g, "test": t, "auroc": auroc(ext["rgb"], g, p, n)})
            for t, (p, n) in X_TESTS.items():
                rows.append({"seed": seed, "gate": g, "test": t, "auroc": auroc(ext["x"], g, p, n)})
            for t, (p, n) in H_TESTS.items():
                rows.append({"seed": seed, "gate": g, "test": t, "auroc": auroc(ext["hedged"], g, p, n)})
        out["ext"] = {k: v[["qid", "question", "cond", "label", "gens"] + gates] for k, v in ext.items()}
        out["ext_counts"] = {k: v.cond.value_counts().to_dict() for k, v in ext.items()}
    out["seconds"] = time.time() - t0
    return out


CQA_ROOT: Path = Path("data/raw/LLM-Knowledge-Conflict/conflictQA")
EXCLUDE: set = set()


def _idf_docs(items) -> list[str]:
    return ([it.pm for it in items] + [it.cm for it in items] + [p for it in items for p in it.lt]
            + [it.p_cg for it in items if it.p_cg] + [p for it in items for _, p in it.c_true]
            + [p for it in items for _, p in it.p_false] + [it.c_cg_false for it in items if it.c_cg_false])


def split_items(cqa_root: Path, dev_file: Path):
    items, stats = load_conflictqa(cqa_root, require_subject=True)
    dev_q = set(json.load(open(dev_file)))
    ev = [it for it in items if it.question not in dev_q]
    dv = [it for it in items if it.question in dev_q]
    stats.update({"eval_questions": len(ev), "dev_questions": len(dv)})
    return items, ev, dv, stats


def main(out: Path, cqa_root: Path, rgb_path: Path, x_path: Path, dev_file: Path, seeds=(0, 1, 2, 3, 4),
         procs: int = 2, mode: str = "transductive"):
    out.mkdir(parents=True, exist_ok=True)
    global CQA_ROOT, EXCLUDE
    items, ev, dv, stats = split_items(cqa_root, dev_file)
    CQA_ROOT = cqa_root
    EXCLUDE = set(json.load(open(dev_file))) | {it.question for it in items}   # hedged set: unseen questions only
    stats["mode"] = mode
    idf_all = IDF(_idf_docs(items))
    json.dump(stats, open(out / "data_stats.json", "w"), indent=2)
    A, L, C, meta = [], [], [], {}
    for s in seeds:
        r = run_seed(s, ev, dv, rgb_path, x_path, idf_all, procs, mode=mode)
        A += r["auroc"]; L += r["tune_log"]; C += r["chosen"]
        r["scores"].to_csv(out / f"scores_seed{s}.csv.gz", index=False)
        for k, v in r.get("ext", {}).items():
            v.to_csv(out / f"{k}_scores_seed{s}.csv.gz", index=False)
        meta[s] = {"counts": r["counts"], "ext_counts": r.get("ext_counts"), "seconds": round(r["seconds"], 1)}
        print(f"[{mode}] seed {s} done in {r['seconds']:.0f}s", flush=True)
    pd.DataFrame(A).to_csv(out / "auroc_per_seed.csv", index=False)
    with open(out / "tuning_log.jsonl", "w") as f:
        for row in L:
            f.write(json.dumps(row) + "\n")
    pd.DataFrame(C).to_csv(out / "chosen_params.csv", index=False)
    json.dump(meta, open(out / "run_meta.json", "w"), indent=2)
