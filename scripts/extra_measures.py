"""Descriptive measures cited in the paper (v3): passage similarity per condition, passage lengths per
source, and per-evidence-set latency with hardware details. Usage: python scripts/extra_measures.py results/v3"""
import difflib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ccgate.construct import build_sets  # noqa: E402
from ccgate.experiment import _idf_docs, split_items  # noqa: E402
from ccgate.features import IDF, featurize, rasa_features, top2_by_subject  # noqa: E402

run = Path(sys.argv[1] if len(sys.argv) > 1 else "results/v3")
items, ev, dv, _ = split_items(Path("data/raw/LLM-Knowledge-Conflict/conflictQA"), Path("configs/dev_questions.json"))
recs = build_sets(ev, 0)
sim = {}
for cond in ["SUB_CONF", "SUB_EDIT", "IND_CONF", "WL_AGREE", "ALIAS_AGREE", "GS_CONF", "GS_AGREE", "GX_CONF",
             "GX_AGREE", "LL_CONF", "LL_AGREE"]:
    rs = [r for r in recs if r["cond"] == cond][:600]
    vals = [difflib.SequenceMatcher(None, *[r["passages"][i] for i in r["focal_idx"]]).ratio() for r in rs]
    sim[cond] = {"mean": round(statistics.mean(vals), 3), "n": len(vals)}
lens = {"retrieved_true": statistics.median(len(i.pm.split()) for i in ev),
        "llm_counter": statistics.median(len(i.cm.split()) for i in ev),
        "llm_true": statistics.median(len(i.lt[0].split()) for i in ev if i.lt),
        "chatgpt_anchor": statistics.median(len(i.p_cg.split()) for i in ev if i.p_cg)}
rgb = [json.loads(line) for line in open("data/raw/RGB/data/en_fact.json", encoding="utf-8")]
rgb_sim = [difflib.SequenceMatcher(None, r["positive"][i], r["positive_wrong"][i]).ratio()
           for r in rgb for i in range(min(len(r["positive"]), len(r["positive_wrong"])))]
idf = IDF(_idf_docs(items))
sub = recs[:2000]
for r in sub[:50]:  # warm-up
    rasa_features(r, top2_by_subject(r), ablation=False)
t = time.perf_counter()
for r in sub:
    rasa_features(r, top2_by_subject(r), ablation=False)
rasa_ms = (time.perf_counter() - t) / len(sub) * 1000
t = time.perf_counter()
for r in sub[:500]:
    featurize(r, idf)
full_ms = (time.perf_counter() - t) / 500 * 1000
cpu = subprocess.run("lscpu | grep 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip()
out = {"rgb_true_vs_counterfactual_similarity": {"mean": round(statistics.mean(rgb_sim), 3), "n": len(rgb_sim)},
       "similarity_seed0": sim, "median_words": lens,
       "latency_ms_per_set_1core": {"RASA": round(rasa_ms, 2), "all_features": round(full_ms, 2)},
       "latency_method": "single process, one core, time.perf_counter over 2,000 (RASA) / 500 (all features) "
                         "evidence sets of k=4 passages after 50 warm-up sets; includes subject selection and BM25",
       "hardware": {"cpu": cpu, "python": platform.python_version(), "logical_cpus": 2, "gpu": "none"}}
json.dump(out, open(run / "extra_measures.json", "w"), indent=1)
print(json.dumps(out, indent=1))
