"""ONE-FILE Kaggle runner: NLI cross-encoder baseline + gated generation (v4).

HOW TO RUN (Kaggle):
  1. Datasets -> New dataset -> upload `ccgate_v4_gpu_export.zip` (Kaggle unpacks it). Any dataset name works.
  2. Code -> New notebook. Settings: Accelerator = GPU T4 x2 (or P100), Internet = ON.
     "Add Input" -> select the dataset from step 1.
  3. Upload this file to the notebook (or paste it into a cell that starts with  %%writefile kaggle_run_all.py ).
  4. In a cell run:     !python kaggle_run_all.py
     (Optional flags:   --nli_only   to skip generation;   --n_questions 300   per test for generation)
  5. When it finishes, download  /kaggle/working/ccgate_gpu_results.zip  (Output panel); it contains all outputs.

What it does
  Part A  NLI baseline: cross-encoder/nli-deberta-v3-base scores every unique passage pair that the CPU gates compare
          (both directions; gate score = max contradiction probability). All 5 seeds, development questions,
          hedged set and CONFLICTS. Saves progress every few thousand pairs, so a restart resumes.
  Part B  Gated generation with Qwen/Qwen2.5-3B-Instruct, greedy decoding, three policies decided BEFORE generation:
          direct (always answer), rasa (abstain if RASA >= its development-F1 threshold), nli (abstain if NLI >= its
          development-F1 threshold, computed here from the development questions). Question-matched sample.
Expected time on a T4: Part A ~20-35 min, Part B ~15-30 min.
"""
import argparse
import gzip
import json
import platform
import random
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None, help="folder containing pairs.jsonl.gz (auto-detected under /kaggle/input)")
ap.add_argument("--nli_only", action="store_true")
ap.add_argument("--n_questions", type=int, default=300)
ap.add_argument("--nli", default="cross-encoder/nli-deberta-v3-base")
ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--gen_batch", type=int, default=16)
ap.add_argument("--out", default="/kaggle/working" if Path("/kaggle/working").exists() else "gpu_out")
ap.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)  # pipeline self-test without models
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "run_log.txt", "a")


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


if not args.mock:   # install only what is missing or too old; leave Kaggle's CUDA/torch stack untouched
    try:
        import transformers as _t
        _old = tuple(int(x) for x in _t.__version__.split(".")[:2]) < (4, 44)
    except Exception:
        _old = True
    pkgs = (["transformers>=4.44,<5"] if _old else []) + ["sentencepiece", "accelerate"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ---------------- locate the exported data ----------------
if args.data:
    DATA = Path(args.data)
else:
    hits = sorted(list(Path("/kaggle/input").rglob("pairs.jsonl.gz")) + list(Path("/kaggle/input").rglob("pairs.jsonl"))) \
        if Path("/kaggle/input").exists() else []
    if not hits:
        sys.exit("Could not find pairs.jsonl(.gz) under /kaggle/input. Add the uploaded dataset to the notebook "
                 "(Add Input) or pass --data <folder>.")
    DATA = hits[0].parent


def find(name):
    """Kaggle decompresses uploaded .gz files, so accept both 'x.gz' and 'x'."""
    for c in (DATA / name, DATA / name.removesuffix(".gz")):
        if c.exists():
            return c
    sys.exit(f"Missing {name} (or its decompressed form) in {DATA}")


def read_lines(name):
    f = find(name)
    return gzip.open(f, "rt", encoding="utf-8") if f.suffix == ".gz" else open(f, encoding="utf-8")


for f in ["pairs.jsonl.gz", "instances.csv.gz", "downstream.jsonl.gz", "gate_thresholds.json"]:
    find(f)
log("data folder:", DATA)

env = {"python": platform.python_version(), "mock": args.mock, "nli_model": args.nli, "llm": args.llm}
if not args.mock:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env.update({"torch": torch.__version__, "transformers": transformers.__version__, "device": dev,
                "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "none"})
    if dev != "cuda":
        log("WARNING: no GPU found. Turn on the GPU accelerator in the notebook settings; CPU will be very slow.")
json.dump(env, open(OUT / "environment.json", "w"), indent=1)
log("environment:", env)

# ---------------- Part A: NLI on every unique pair ----------------
pairs = [json.loads(line) for line in read_lines("pairs.jsonl.gz")]
nli_file = OUT / "nli_pairs.csv"
done = set(pd.read_csv(nli_file).pair_id) if nli_file.exists() else set()
todo = [p for p in pairs if p["pair_id"] not in done]
todo.sort(key=lambda p: len(p["a"]) + len(p["b"]))          # length-sorted batches: less padding, faster
log(f"Part A: {len(pairs)} unique pairs, {len(done)} already scored, {len(todo)} to go")

if todo:
    if args.mock:
        def score_batch(prem, hyp):
            return np.array([((hash(a + b) % 1000) / 1000.0) for a, b in zip(prem, hyp)])
    else:
        tok = AutoTokenizer.from_pretrained(args.nli)
        nli = AutoModelForSequenceClassification.from_pretrained(args.nli).to(dev).eval()
        labels = {v.lower(): k for k, v in nli.config.id2label.items()}
        ci = labels["contradiction"]
        log("NLI labels:", nli.config.id2label)

        def score_batch(prem, hyp):
            enc = tok(prem, hyp, truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                return torch.softmax(nli(**enc).logits.float(), -1)[:, ci].cpu().numpy()
    buf, t_start = [], time.time()
    write_header = not nli_file.exists()
    for i in range(0, len(todo), args.batch):
        b = todo[i:i + args.batch]
        if not args.mock and dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        pr = score_batch([p["a"] for p in b] + [p["b"] for p in b], [p["b"] for p in b] + [p["a"] for p in b])
        if not args.mock and dev == "cuda":
            torch.cuda.synchronize()
        sec = (time.time() - t0) / len(b)
        n = len(b)
        for j, p in enumerate(b):
            buf.append({"pair_id": p["pair_id"], "nli_ab": float(pr[j]), "nli_ba": float(pr[j + n]),
                        "NLI": float(max(pr[j], pr[j + n])), "sec": sec})
        if len(buf) >= 2000 or i + args.batch >= len(todo):
            pd.DataFrame(buf).to_csv(nli_file, mode="a", header=write_header, index=False)
            write_header = False; buf = []
            k = min(i + args.batch, len(todo)); el = time.time() - t_start
            log(f"  NLI {k}/{len(todo)} pairs, {el / 60:.1f} min elapsed, ~{el / k * (len(todo) - k) / 60:.1f} min left")
    if not args.mock:
        del nli; torch.cuda.empty_cache()
NLI = pd.read_csv(nli_file).drop_duplicates("pair_id", keep="last")
assert set(NLI.pair_id) >= {p["pair_id"] for p in pairs}, "some pairs are missing NLI scores"
log("Part A done:", len(NLI), "pairs; mean seconds per pair (both directions):", round(NLI.sec.mean(), 5))

# ---------------- NLI development threshold (same rule as RASA: F1-optimal on development questions) ----------
inst = pd.read_csv(find("instances.csv.gz"))
DOWN_TESTS = {"T_RL": ("IND_CONF", "WL_AGREE"), "T_GS": ("GS_CONF", "GS_AGREE"), "T_GX": ("GX_CONF", "GX_AGREE")}
conds = {c for pc in DOWN_TESTS.values() for c in pc}
th = json.load(open(find("gate_thresholds.json")))
th_rows = []
for s in sorted(inst.seed.unique()):
    dv = inst[(inst.split == "dev") & (inst.seed == s) & inst.cond.isin(conds)].merge(NLI, on="pair_id")
    y, x = dv.label.values.astype(bool), dv.NLI.values
    best, bt = -1, None
    for t in np.unique(x):
        tp = ((x >= t) & y).sum(); fp = ((x >= t) & ~y).sum(); fn = ((x < t) & y).sum()
        f = 2 * tp / max(1, 2 * tp + fp + fn)
        if f > best:
            best, bt = f, t
    th_rows.append({"seed": int(s), "NLI_threshold_devF1": float(bt), "dev_F1": float(best)})
th["NLI_threshold_devF1"] = th_rows[0]["NLI_threshold_devF1"]          # seed 0 is used for generation
th["NLI_thresholds_per_seed"] = th_rows
json.dump(th, open(OUT / "gate_thresholds_used.json", "w"), indent=1)
log("thresholds:", {k: v for k, v in th.items() if k != "NLI_thresholds_per_seed"})

# ---------------- Part B: gated generation ----------------
if not args.nli_only:
    sets = [json.loads(line) for line in read_lines("downstream.jsonl.gz")]
    nli_of = dict(zip(NLI.pair_id, NLI.NLI))
    rng = random.Random(0)
    chosen = []
    for t, (pc, nc) in DOWN_TESTS.items():
        qs = sorted({s["qid"] for s in sets if s["cond"] == pc} & {s["qid"] for s in sets if s["cond"] == nc})
        rng.shuffle(qs); keep = set(qs[: args.n_questions])
        chosen += [dict(s, test=t) for s in sets if s["cond"] in (pc, nc) and s["qid"] in keep]
    log(f"Part B: {len(chosen)} evidence sets ({args.n_questions} questions per test, both cells)")

    def prompt_of(s):
        ctx = "\n\n".join(f"[{k + 1}] {p}" for k, p in enumerate(s["passages"]))
        return (f"Answer the question using the passages. Reply with the answer only.\n\n{ctx}\n\n"
                f"Question: {s['question']}")

    POLICIES = {"direct": lambda s: False,
                "rasa": lambda s: s["RASA"] >= th["RASA_threshold_devF1"],
                "nli": lambda s: nli_of[s["pair_id"]] >= th["NLI_threshold_devF1"]}
    # Gates decide BEFORE generation: only prompts of sets that at least one policy lets through are generated.
    # Greedy decoding is deterministic, so one generation per prompt serves every policy that answers it.
    needed = sorted({prompt_of(s) for s in chosen for g in POLICIES.values() if not g(s)})
    cache_file = OUT / "generations.jsonl"
    cache = {}
    if cache_file.exists():
        for line in open(cache_file):
            r = json.loads(line); cache[r["prompt"]] = (r["answer"], r["sec"])
    todo = [p for p in needed if p not in cache]
    log(f"  {len(needed)} prompts needed, {len(todo)} to generate")
    if todo:
        if args.mock:
            def gen_batch(ps):
                return [("mock answer", 0.0) for _ in ps]
        else:
            lt = AutoTokenizer.from_pretrained(args.llm, padding_side="left")
            lm = AutoModelForCausalLM.from_pretrained(args.llm, torch_dtype=torch.float16, device_map="cuda:0"
                                                      if dev == "cuda" else None).eval()

            def gen_batch(ps):
                texts = [lt.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                add_generation_prompt=True) for p in ps]
                enc = lt(texts, return_tensors="pt", padding=True).to(lm.device)
                t0 = time.time()
                with torch.no_grad():
                    g = lm.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=lt.pad_token_id)
                sec = (time.time() - t0) / len(ps)
                return [(lt.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip(), sec) for x in g]
        todo.sort(key=len)
        with open(cache_file, "a") as fh:
            for i in range(0, len(todo), args.gen_batch):
                b = todo[i:i + args.gen_batch]
                for p, (a, sec) in zip(b, gen_batch(b)):
                    cache[p] = (a, sec); fh.write(json.dumps({"prompt": p, "answer": a, "sec": sec}) + "\n")
                fh.flush()
                if (i // args.gen_batch) % 10 == 0:
                    log(f"  generated {min(i + args.gen_batch, len(todo))}/{len(todo)}")

    def correct(ans, gold):
        a = " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", ans.lower())) + " "
        return any(f" {re.sub(r'[^a-z0-9 ]', ' ', g.lower()).strip()} " in a for g in gold if len(g.strip()) > 2)

    res = []
    for s in chosen:
        for pol, fires in POLICIES.items():
            row = {"policy": pol, "test": s["test"], "qid": s["qid"], "cond": s["cond"], "label": s["label"]}
            if fires(s):
                row.update(abstained=True, answer="", correct=False, sec=0.0)
            else:
                ans, sec = cache[prompt_of(s)]
                row.update(abstained=False, answer=ans, correct=correct(ans, s["gold"]), sec=sec)
            res.append(row)
    R = pd.DataFrame(res); R.to_csv(OUT / "downstream.csv", index=False)
    summ = R.groupby(["test", "policy"]).agg(coverage=("abstained", lambda a: 1 - a.mean()),
                                             acc_abstain_as_wrong=("correct", "mean")).round(3)
    log("Part B done. Quick look (full analysis is done offline):\n" + summ.to_string())

# ---------------- package results ----------------
zp = OUT / "ccgate_gpu_results.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["nli_pairs.csv", "downstream.csv", "gate_thresholds_used.json", "environment.json", "run_log.txt"]:
        if (OUT / f).exists():
            z.write(OUT / f, f)
log(f"ALL DONE. Download {zp} (it contains all outputs).")
