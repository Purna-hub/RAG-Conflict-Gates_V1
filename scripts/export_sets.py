"""Export the evidence instances needed by the GPU-only experiments (scripts/kaggle_nli_downstream.py) so they run on
EXACTLY the instances, seeds and question IDs of the CPU experiments.

Writes <out_dir>/
  pairs.jsonl.gz      unique passage pairs compared by every gate (the two passages most about the subject):
                      {"pair_id", "a", "b"}  -- NLI scores depend on the pair only, so pairs are de-duplicated
  instances.csv.gz    one row per (split, seed, qid, cond): label, gens, pair_id. split in {eval, dev, hedged, x}
  downstream.jsonl.gz seed-0 evaluation sets used for the gated-generation experiment (question-matched T_RL, T_GS,
                      T_GX cells): full passages, question, gold aliases
Usage: python scripts/export_sets.py results/v4/gpu_export
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ccgate.construct import build_sets, load_conflicts_external, load_hedged_sets  # noqa: E402
from ccgate.experiment import split_items  # noqa: E402
from ccgate.features import top2_by_subject  # noqa: E402

KEEP = {"SUB_CONF", "SUB_EDIT", "IND_CONF", "WL_AGREE", "ALIAS_AGREE", "ALIAS_CTRL", "GS_CONF", "GS_AGREE", "GX_CONF", "GX_AGREE"}
DOWN = {"IND_CONF", "WL_AGREE", "GS_CONF", "GS_AGREE", "GX_CONF", "GX_AGREE"}
out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/v4/gpu_export")
out.mkdir(parents=True, exist_ok=True)
root = Path("data/raw/LLM-Knowledge-Conflict/conflictQA")
dev_file = Path("configs/dev_questions.json")
items, ev, dv, _ = split_items(root, dev_file)
exclude = set(json.load(open(dev_file))) | {it.question for it in items}
gold = {it.qid: it.gold for it in ev}
pid, inst = {}, []


def pair_of(r):
    a, b = top2_by_subject(r)
    key = (a, b)
    if key not in pid:
        pid[key] = len(pid)
    return pid[key]


down = []
for s in range(5):
    sets = {"eval": [r for r in build_sets(ev, s) if r["cond"] in KEEP],
            "dev": [r for r in build_sets(dv, s, pool_items=dv) if r["cond"] in KEEP],
            "hedged": load_hedged_sets(root, s, ev, exclude),
            "x": load_conflicts_external(Path("data/raw/rag_conflicts/conflicts.jsonl"), s)}
    for split, recs in sets.items():
        for r in recs:
            inst.append({"split": split, "seed": s, "qid": r["qid"], "cond": r["cond"], "label": r["label"],
                         "gens": r.get("gens", ""), "pair_id": pair_of(r)})
            if split == "eval" and s == 0 and r["cond"] in DOWN:
                down.append({"qid": r["qid"], "cond": r["cond"], "label": r["label"], "question": r["question"],
                             "gold": gold[r["qid"]], "passages": r["passages"], "pair_id": pid[top2_by_subject(r)]})
with gzip.open(out / "pairs.jsonl.gz", "wt", encoding="utf-8") as f:
    for (a, b), i in pid.items():
        f.write(json.dumps({"pair_id": i, "a": a, "b": b}) + "\n")
pd.DataFrame(inst).to_csv(out / "instances.csv.gz", index=False)
# attach RASA scores (seed 0) and the RASA gate threshold chosen on the development questions (F1-optimal over the
# balanced conflict/agreement cells), so the GPU script applies exactly the CPU gate
run = out.parent
sc = pd.read_csv(run / "scores_seed0.csv.gz").set_index(["qid", "cond"]).RASA
dv0 = pd.read_csv(run / "dev_scores_seed0.csv.gz")
dv0 = dv0[dv0.cond.isin(DOWN)]
y, x = dv0.label.values.astype(bool), dv0.RASA.values
best = max(sorted(set(x)), key=lambda t: 2 * ((x >= t) & y).sum() / max(1, 2 * ((x >= t) & y).sum()
                                                                     + ((x >= t) & ~y).sum() + ((x < t) & y).sum()))
json.dump({"RASA_threshold_devF1": float(best)}, open(out / "gate_thresholds.json", "w"), indent=1)
for r in down:
    r["RASA"] = float(sc.loc[(r["qid"], r["cond"])])
with gzip.open(out / "downstream.jsonl.gz", "wt", encoding="utf-8") as f:
    for r in down:
        f.write(json.dumps(r) + "\n")
print(f"{len(pid)} unique pairs, {len(inst)} instances, {len(down)} downstream sets -> {out}")
