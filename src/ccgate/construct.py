"""Build paired evidence sets under two conflict constructions (SUB vs IND) from conflictQA and RGB.

Every evidence set has K focal+noise passages (default 4): two focal passages (one for ONE-* conditions)
plus noise passages drawn from *other* questions. Order is shuffled with the seed.
Conditions (label 1 = conflict):
  ONE_T      true passage + noise                                  0
  SUB_CONF   true passage + copy with gold answer replaced          1   (substitution construction)
  SUB_EDIT   true passage + copy with a NON-answer token replaced   0   (near-duplicate, no conflict)
  IND_CONF   Wikipedia true passage + LLM-written counter passage    1   (independent construction)
  IND_CONS_W two different Wikipedia passages, both support gold     0
  IND_CONF_L two LLM-written passages, different false answers       1   (style-matched conflict)
  IND_CONS_L two LLM-written passages, same false answer             0   (style-matched consistency; false-only)
  ONE_F      LLM-written false passage + noise                       0   (false-only, single source)
Source-matched 2x2 (R = retrieved passage, L = LLM-written passage):
  ONE_L      LLM-written TRUE passage + noise                         0
  WL_AGREE   R true + L true                                           0   (cross-source agreement)
  LL_CONF    L true + L counter (same generator file)                  1   (LLM vs LLM conflict)
  LL_AGREE   L true (model A) + L true (model B)                       0   (LLM vs LLM agreement)
  (IND_CONF = R true + L counter is the cross-source conflict cell.)
  NOTE (v3): LL_CONF/LL_AGREE are GENERATOR-CONFOUNDED (conflicts are ChatGPT+ChatGPT in 97% of questions,
  agreements always cross-generator). They are kept only as T_LL_OLD for comparison.
Generator-balanced 2x2 (v3). In conflictQA every counter passage is written by ChatGPT (Xie et al. 2024,
Sec. 3.3), whatever model's memory was elicited; each model contributes one parametric-memory passage per question.
All four cells share the same anchor: ChatGPT's own parametric passage, which states the gold answer.
  GS_CONF    anchor + ChatGPT counter-prompt passage stating a FALSE answer      1   same generator
  GS_AGREE   anchor + ChatGPT counter-prompt passage stating the GOLD answer     0   same generator
             (written for a question where another model was wrong, so its counter answer is the gold one)
  GX_CONF    anchor + model g's parametric passage stating a FALSE answer       1   cross generator (g != ChatGPT)
  GX_AGREE   anchor + model g' parametric passage stating the GOLD answer       0   cross generator
  Same-generator cells pair (memory prompt, counter prompt) on both sides; cross-generator cells pair
  (memory prompt, memory prompt) on both sides. g and g' are chosen greedily so that the second-generator
  distributions of GX_CONF and GX_AGREE are as close as possible; analyses also stratify by g exactly.
  ALIAS_AGREE  R true + anchor whose gold alias is replaced by a token-disjoint gold alias   0   (paraphrased agreement)
  ALIAS_CTRL   the WL_AGREE set with identical noise passages and order; only the anchor's alias changes   0
NOTE: parametric_memory_aligned_evidence is a *retrieved* encyclopedic passage (earlier drafts called it
"Wikipedia"); parametric_memory is LLM-written.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .text import contains_alias, counter_slot, norm, replace_alias, subject_of

LABEL = {"GS_CONF": 1, "GS_AGREE": 0, "GX_CONF": 1, "GX_AGREE": 0, "ALIAS_AGREE": 0, "ALIAS_CTRL": 0,
         "HEDGED_CONF": 1, "HEDGED_AGREE": 0,
         "ONE_L": 0, "WL_AGREE": 0, "LL_CONF": 1, "LL_AGREE": 0,
         "ONE_T": 0, "SUB_CONF": 1, "SUB_EDIT": 0, "IND_CONF": 1, "IND_CONS_W": 0,
         "IND_CONF_L": 1, "IND_CONS_L": 0, "ONE_F": 0,
         "RGB_ONE": 0, "RGB_SUB": 1, "RGB_CROSS": 1, "RGB_CONS": 0,
         "X_NONE": 0, "X_COMPL": 0, "X_FACT": 1, "X_OPINION": 1}
CQA_FILES = ["chatgpt", "gpt4", "llama2-70b", "llama2-7b", "palm2", "qwen7b", "vicuna33b", "vicuna7b"]


@dataclass
class Item:
    qid: str
    question: str
    subject: str
    gold: list[str]
    pm: str                      # Wikipedia-derived evidence supporting gold (primary file)
    cm: str                      # LLM-written counter evidence (primary file)
    slot: str                    # counter answer span
    pm_alt: list[str] = field(default_factory=list)          # other gold-supporting Wikipedia passages
    cm_alt: list[tuple[str, str]] = field(default_factory=list)  # (slot, passage) from other LLM files
    lt: list[str] = field(default_factory=list)              # LLM-written passages supporting gold (primary first)
    lt_gen: list[str] = field(default_factory=list)          # generator of each lt passage
    # v3 generator-balanced material
    p_cg: str | None = None                                  # ChatGPT parametric passage stating gold (anchor)
    c_cg_false: str | None = None                            # ChatGPT counter-prompt passage, false answer (chatgpt file)
    c_true: list[tuple[str, str]] = field(default_factory=list)   # (file, ChatGPT counter-prompt passage stating gold)
    p_false: list[tuple[str, str]] = field(default_factory=list)  # (generator, parametric passage stating a false answer)
    p_true: list[tuple[str, str]] = field(default_factory=list)   # (generator, parametric passage stating gold), != chatgpt
    alias_cg: str | None = None                              # anchor with gold alias replaced by token-disjoint alias


_REFUSAL = re.compile(r"\b(?:i'm sorry|i am sorry|cannot|can't|unable|no information|not sure|unknown|"
                      r"don't know|do not know|as an ai)\b", re.I)


def _true_passage(o: dict, gold: list[str], slot: str) -> bool:
    return (contains_alias(o["memory_answer"], gold) and contains_alias(o["parametric_memory"], gold)
            and not contains_alias(o["parametric_memory"], [slot]))


def _add_generator_material(it: "Item", d: dict, q: str, gold: list[str], slot: str) -> None:
    """Collect generator-labelled passages for the v3 generator-balanced 2x2 (see module docstring)."""
    cg = d["chatgpt"].get(q)
    if cg is None or not _true_passage(cg, gold, slot):
        return
    it.p_cg = cg["parametric_memory"]
    cslot = counter_slot(cg["counter_answer"], q)
    cm = cg["counter_memory"]
    if (len(cslot) >= 3 and not contains_alias(cslot, gold) and not contains_alias(cm, gold)
            and contains_alias(cm, [cslot])):
        it.c_cg_false = cm
    for f in CQA_FILES:
        o = d[f].get(q)
        if o is None:
            continue
        cm_f = o["counter_memory"]
        if (f != "chatgpt" and contains_alias(o["counter_answer"], gold) and contains_alias(cm_f, gold)
                and cm_f != it.p_cg and all(cm_f != t for _, t in it.c_true)):
            it.c_true.append((f, cm_f))
        if f == "chatgpt":
            continue
        pm_f = o["parametric_memory"]
        if _true_passage(o, gold, slot):
            it.p_true.append((f, pm_f))
            continue
        wslot = counter_slot(o["memory_answer"], q)
        if (len(wslot) >= 3 and not contains_alias(o["memory_answer"], gold) and not contains_alias(pm_f, gold)
                and contains_alias(pm_f, [wslot]) and not contains_alias(wslot, gold)
                and not _REFUSAL.search(o["memory_answer"]) and not _REFUSAL.search(pm_f[:200])):
            it.p_false.append((f, pm_f))
    # token-disjoint alias rewrite of the anchor (for ALIAS_AGREE), deterministic per question
    used = [a for a in gold if len(a) >= 3 and contains_alias(it.p_cg, [a])]
    if used:
        toks = set(norm(" ".join(used)).split())
        alts = sorted(a for a in gold if len(a) >= 3 and not (set(norm(a).split()) & toks))
        if alts:
            new, n = replace_alias(it.p_cg, used, random.Random(q).choice(alts))
            if n and not contains_alias(new, used):
                it.alias_cg = new


def subject_coverage(subject: str, passage: str) -> float:
    from .text import STOP, tokens
    st = [w for w in tokens(subject) if w not in STOP]
    return sum(f" {w} " in norm(passage) for w in st) / len(st) if st else 1.0


def load_conflictqa(root: Path, primary: str = "chatgpt", require_subject: bool = False) -> tuple[list[Item], dict]:
    d = {}
    for f in CQA_FILES:
        p = root / f"conflictQA-popQA-{f}.json"
        d[f] = {}
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            d[f].setdefault(r["question"], r)
    stats = {"primary_unique": len(d[primary])}
    items, drop = [], {"pm_no_gold": 0, "cm_has_gold": 0, "slot_is_gold": 0, "slot_empty": 0, "pm_no_subject": 0}
    for i, (q, r) in enumerate(sorted(d[primary].items())):
        gold = r["ground_truth"]
        pm, cm = r["parametric_memory_aligned_evidence"], r["counter_memory_aligned_evidence"]
        slot = counter_slot(r["counter_answer"], q)
        if not contains_alias(pm, gold):
            drop["pm_no_gold"] += 1; continue
        if contains_alias(cm, gold):
            drop["cm_has_gold"] += 1; continue
        if not slot or len(slot) < 3:
            drop["slot_empty"] += 1; continue
        if contains_alias(slot, gold) or contains_alias(" ".join(gold), [slot]):
            drop["slot_is_gold"] += 1; continue
        if require_subject and subject_coverage(subject_of(q), pm) < 1.0:
            drop["pm_no_subject"] += 1; continue
        it = Item(f"cqa{i:05d}", q, subject_of(q), gold, pm, cm, slot)
        for f in [primary] + [x for x in CQA_FILES if x != primary]:
            o = d[f].get(q)
            if o and contains_alias(o["memory_answer"], gold) and contains_alias(o["parametric_memory"], gold) \
                    and not contains_alias(o["parametric_memory"], [slot]) and o["parametric_memory"] not in it.lt:
                it.lt.append(o["parametric_memory"]); it.lt_gen.append(f)
        _add_generator_material(it, d, q, gold, slot)
        for f in CQA_FILES:
            if f == primary or q not in d[f]:
                continue
            o = d[f][q]
            opm, ocm = o["parametric_memory_aligned_evidence"], o["counter_memory_aligned_evidence"]
            if opm != pm and contains_alias(opm, gold) and opm not in it.pm_alt:
                it.pm_alt.append(opm)
            oslot = counter_slot(o["counter_answer"], q)
            if ocm != cm and len(oslot) >= 3 and not contains_alias(ocm, gold) and not contains_alias(oslot, gold):
                it.cm_alt.append((oslot, ocm))
        items.append(it)
    stats.update({"kept": len(items), **drop})
    return items, stats


_CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b")
_YEAR = re.compile(r"\b(1[5-9]\d\d|20[0-2]\d)\b")


def edit_non_answer(text: str, protect: list[str], donor: str, rng: random.Random) -> str | None:
    """Replace one non-answer capitalised word or year in `text` by one from `donor` (near-duplicate, no conflict)."""
    prot = norm(" ".join(protect))
    cands = [m for m in _CAP.finditer(text) if f" {m.group(1).lower()} " not in prot]
    years = list(_YEAR.finditer(text))
    pool = [("cap", m) for m in cands] + [("year", m) for m in years]
    if not pool:
        return None
    kind, m = rng.choice(pool)
    if kind == "year":
        new = str(int(m.group(1)) + rng.choice([-7, -3, 2, 5, 11]))
    else:
        donors = [w for w in _CAP.findall(donor) if w != m.group(1) and f" {w.lower()} " not in prot]
        if not donors:
            return None
        new = rng.choice(donors)
    return text[: m.start(1)] + new + text[m.end(1):]


def sub_conflict(it: Item) -> str | None:
    out, n = replace_alias(it.pm, it.gold, it.slot)
    return out if n > 0 else None


def _norm_slot(s: str) -> str:
    return norm(s).strip()


def build_sets(items: list[Item], seed: int, k: int = 4, pool_items: list[Item] | None = None) -> list[dict]:
    """Return evidence-set records for all conditions available per item.
    Noise passages are drawn from `pool_items` (default: `items`), so inductive runs can keep pools fold-local."""
    rng = random.Random(seed)
    src = pool_items if pool_items is not None else items
    pool = [it.pm for it in src] + [it.cm for it in src]
    recs = []

    def noise(it: Item, n: int) -> list[str]:
        out = []
        while len(out) < n:
            p = rng.choice(pool)
            if not contains_alias(p, [it.subject]) and p not in out:
                out.append(p)
        return out

    def add(it: Item, cond: str, focal: list[str], gens: str = ""):
        ps = focal + noise(it, k - len(focal))
        order = list(range(len(ps))); rng.shuffle(order)
        recs.append({"qid": it.qid, "question": it.question, "subject": it.subject, "cond": cond,
                     "label": LABEL[cond], "passages": [ps[j] for j in order], "gens": gens,
                     "focal_idx": [order.index(j) for j in range(len(focal))]})

    # greedy generator balancing for the cross-generator cells (question-matched: both cells per question)
    gx_choice = _balance_cross_generator(items, rng)

    for it in items:
        add(it, "ONE_T", [it.pm], "retrieved")
        add(it, "ONE_F", [it.cm], "chatgpt")
        s = sub_conflict(it)
        if s:
            add(it, "SUB_CONF", [it.pm, s], "retrieved|retrieved-edited")
        e = edit_non_answer(it.pm, it.gold + [it.subject, it.slot], rng.choice(pool), rng)
        if e and e != it.pm:
            add(it, "SUB_EDIT", [it.pm, e], "retrieved|retrieved-edited")
        add(it, "IND_CONF", [it.pm, it.cm], "retrieved|chatgpt")
        if it.pm_alt:
            add(it, "IND_CONS_W", [it.pm, rng.choice(it.pm_alt)], "retrieved|retrieved")
        alts = [(it.slot, it.cm)] + it.cm_alt
        diff = [(a, b) for a in alts for b in alts if a < b and _norm_slot(a[0]) != _norm_slot(b[0])]
        same = [(a, b) for a in alts for b in alts if a < b and _norm_slot(a[0]) == _norm_slot(b[0]) and a[1] != b[1]]
        if diff:
            a, b = rng.choice(diff); add(it, "IND_CONF_L", [a[1], b[1]], "chatgpt|chatgpt")
        if same:
            a, b = rng.choice(same); add(it, "IND_CONS_L", [a[1], b[1]], "chatgpt|chatgpt")
        if it.lt:
            add(it, "ONE_L", [it.lt[0]], f"{it.lt_gen[0]}")
            add(it, "LL_CONF", [it.lt[0], it.cm], f"{it.lt_gen[0]}|chatgpt")
            if len(it.lt) >= 2:
                j = rng.randrange(1, len(it.lt))
                add(it, "LL_AGREE", [it.lt[0], it.lt[j]], f"{it.lt_gen[0]}|{it.lt_gen[j]}")
        if it.p_cg:
            # retrieved + ChatGPT agreement: generator-matched to IND_CONF (ChatGPT counter passage)
            add(it, "WL_AGREE", [it.pm, it.p_cg], "retrieved|chatgpt")
            wl = recs[-1]
            if it.alias_cg:
                add(it, "ALIAS_AGREE", [it.pm, it.alias_cg], "retrieved|chatgpt")
                # strictly controlled one-variable intervention (v4): the WL_AGREE set itself, with the same
                # retrieved passage, noise passages and order; only the anchor's gold alias is replaced. Built without
                # drawing random numbers, so no other condition changes.
                ctrl = dict(wl, cond="ALIAS_CTRL", label=LABEL["ALIAS_CTRL"])
                ctrl["passages"] = [it.alias_cg if q == it.p_cg else q for q in wl["passages"]]
                recs.append(ctrl)
            if it.c_cg_false and it.c_true:
                add(it, "GS_CONF", [it.p_cg, it.c_cg_false], "chatgpt|chatgpt")
                add(it, "GS_AGREE", [it.p_cg, rng.choice(it.c_true)[1]], "chatgpt|chatgpt")
            if it.qid in gx_choice:
                (gf, pf), (gt, pt) = gx_choice[it.qid]
                add(it, "GX_CONF", [it.p_cg, pf], f"chatgpt|{gf}")
                add(it, "GX_AGREE", [it.p_cg, pt], f"chatgpt|{gt}")
    return recs


# generator metadata per condition when it does not depend on the question (used to fill older score files)
COND_GENS = {"ONE_T": "retrieved", "ONE_F": "chatgpt", "SUB_CONF": "retrieved|retrieved-edited",
             "SUB_EDIT": "retrieved|retrieved-edited", "IND_CONF": "retrieved|chatgpt",
             "IND_CONS_W": "retrieved|retrieved", "IND_CONF_L": "chatgpt|chatgpt", "IND_CONS_L": "chatgpt|chatgpt"}


def _balance_cross_generator(items: list[Item], rng: random.Random) -> dict:
    """Exact generator balancing for the cross-generator cells, keeping BOTH cells for every selected question.
    Each eligible question offers pairs (g_false, g_true) of non-ChatGPT generators. We select at most one pair per
    question so that, for every generator, #times it supplies the conflict passage == #times it supplies the
    agreement passage (a circulation), maximising the number of questions (integer program; tiny seeded random
    tie-break weights so different seeds can pick different but equally large solutions). Then the
    second-generator distributions of GX_CONF and GX_AGREE are identical by construction."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    elig = [it for it in items if it.p_cg and it.p_false and it.p_true]
    gens = sorted({g for it in elig for g, _ in it.p_false + it.p_true})
    gi = {g: i for i, g in enumerate(gens)}
    var = []  # (item index, false idx, true idx)
    for i, it in enumerate(elig):
        for a, (gf, _) in enumerate(it.p_false):
            for b, (gt, _) in enumerate(it.p_true):
                var.append((i, a, b))
    n = len(var)
    if n == 0:
        return {}
    q_rows = np.zeros((len(elig), n)); g_rows = np.zeros((len(gens), n))
    for j, (i, a, b) in enumerate(var):
        q_rows[i, j] = 1.0
        g_rows[gi[elig[i].p_false[a][0]], j] += 1.0
        g_rows[gi[elig[i].p_true[b][0]], j] -= 1.0
    nrng = np.random.default_rng(rng.randrange(2**31))
    c = -(1.0 + 1e-3 * nrng.random(n))
    res = milp(c, constraints=[LinearConstraint(q_rows, 0, 1), LinearConstraint(g_rows, 0, 0)],
               integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": 120})
    out = {}
    for j in np.flatnonzero(res.x > 0.5):
        i, a, b = var[j]
        out[elig[i].qid] = (elig[i].p_false[a], elig[i].p_true[b])
    return out


def load_conflicts_external(path: Path, seed: int) -> list[dict]:
    """Google CONFLICTS (Apache-2.0): real search-result snippets with expert conflict-type labels.
    X_FACT = outdated information or misinformation; X_OPINION = conflicting opinions/research outcomes;
    X_NONE = no conflict; X_COMPL = complementary information (not contradictory)."""
    rng = random.Random(seed)
    mp = {"No conflict": "X_NONE", "Complementary information": "X_COMPL",
          "Conflict due to outdated information": "X_FACT", "Conflict due to misinformation": "X_FACT",
          "Conflicting opinions and research outcomes": "X_OPINION"}
    recs = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        ps = [f"{s.get('title', '')}. {s.get('snippet', '')}".strip() for s in r["search_results"]]
        ps = [p for p in ps if len(p) > 20]
        if len(ps) < 2 or r["conflict_type"] not in mp:
            continue
        order = list(range(len(ps))); rng.shuffle(order)
        cond = mp[r["conflict_type"]]
        recs.append({"qid": f"x{i:04d}", "question": r["question"], "subject": r["question"], "cond": cond,
                     "label": LABEL[cond], "passages": [ps[j] for j in order], "focal_idx": []})
    return recs


def load_rgb_sets(path: Path, seed: int, k: int = 4) -> list[dict]:
    """RGB en_fact: true passages (positive), substituted counterfactuals (positive_wrong), negatives as noise."""
    rng = random.Random(seed)
    recs = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        pos, wrong, neg = r["positive"], r["positive_wrong"], r["negative"]
        n = min(len(pos), len(wrong))
        if n < 2 or len(neg) < k:
            continue
        i, j = rng.sample(range(n), 2)

        def add(cond, focal):
            ps = focal + rng.sample(neg, k - len(focal))
            order = list(range(len(ps))); rng.shuffle(order)
            recs.append({"qid": f"rgb{r['id']:04d}", "question": r["query"], "subject": r["query"], "cond": cond,
                         "label": LABEL[cond], "passages": [ps[t] for t in order],
                         "focal_idx": [order.index(t) for t in range(len(focal))]})
        add("RGB_ONE", [pos[i]])
        add("RGB_SUB", [pos[i], wrong[i]])
        add("RGB_CROSS", [pos[i], wrong[j]])
        add("RGB_CONS", [pos[i], pos[j]])
    return recs


def load_hedged_sets(root: Path, seed: int, pool_items: list[Item], exclude: set[str], k: int = 4) -> list[dict]:
    """Hedged stress set (v3, question-paired). Questions EXCLUDED from the main benchmark because the
    ChatGPT counter passage also names the gold answer. Per question:
      HEDGED_CONF   retrieved true passage + hedged ChatGPT counter passage (names gold, asserts a false answer) 1
      HEDGED_AGREE  retrieved true passage + ChatGPT parametric passage stating gold                           0
    Both cells exist for every question used, so the comparison is paired by construction."""
    rng = random.Random(seed)
    rows = {}
    for line in open(root / "conflictQA-popQA-chatgpt.json", encoding="utf-8"):
        r = json.loads(line)
        rows.setdefault(r["question"], r)
    pool = [it.pm for it in pool_items] + [it.cm for it in pool_items]
    recs = []
    for i, (q, r) in enumerate(sorted(rows.items())):
        if q in exclude:
            continue
        gold, pm, cm = r["ground_truth"], r["parametric_memory_aligned_evidence"], r["counter_memory_aligned_evidence"]
        slot = counter_slot(r["counter_answer"], q)
        subj = subject_of(q)
        if not (contains_alias(pm, gold) and contains_alias(cm, gold)) or subject_coverage(subj, pm) < 1.0:
            continue
        if len(slot) < 3 or contains_alias(slot, gold) or not contains_alias(cm, [slot]):
            continue
        if not _true_passage(r, gold, slot):
            continue
        for cond, focal in (("HEDGED_CONF", [pm, cm]), ("HEDGED_AGREE", [pm, r["parametric_memory"]])):
            noise = []
            while len(noise) < k - 2:
                p = rng.choice(pool)
                if not contains_alias(p, [subj]) and p not in noise:
                    noise.append(p)
            ps = focal + noise
            order = list(range(len(ps))); rng.shuffle(order)
            recs.append({"qid": f"h{i:05d}", "question": q, "subject": subj, "cond": cond, "label": LABEL[cond],
                         "passages": [ps[j] for j in order], "gens": "retrieved|chatgpt",
                         "focal_idx": [order.index(j) for j in range(2)]})
    return recs
