"""Per-evidence-set features. All CPU, no language model.

Feature groups (names prefixed so ablations can drop a group):
  rel_*   retrieval/QPP signals: BM25 of passages vs question (FailSafe-style relevance statistics)
  coh_*   list coherence between the two most relevant passages (FailSafe-style)
  dup_*   near-duplicate signals (character similarity)
  mm_*    typed mismatch of capitalised entities / numbers / years (EvidenceConflict-style heuristics)
  slot_*  answer-slot agreement (proposed): compares the question-focused sentence of each top passage
          and asks whether the *other* passage supports that sentence's candidate answer tokens
"""
from __future__ import annotations

import difflib
import math
import re
from collections import Counter

import numpy as np

from .bm25 import BM25Okapi  # rank_bm25 if installed, identical fallback otherwise
from .text import STOP, content_tokens, norm, split_sentences, tokens

_CAPSPAN = re.compile(r"\b[A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+)*")
_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_YEAR = re.compile(r"\b(1[5-9]\d\d|20[0-2]\d)\b")


class IDF:
    def __init__(self, docs: list[str]):
        df = Counter()
        for d in docs:
            df.update(set(content_tokens(d)))
        self.n = len(docs)
        self.df = df

    def __call__(self, t: str) -> float:
        return math.log((self.n + 1) / (self.df.get(t, 0) + 1)) + 1.0


def _cos(a: Counter, b: Counter) -> float:
    num = sum(a[t] * b.get(t, 0) for t in a)
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return num / den if den else 0.0


def _typed(text: str, excl: set[str]) -> tuple[set, set, set]:
    caps = {norm(m.group(0)).strip() for m in _CAPSPAN.finditer(text)}
    caps = {c for c in caps if c and not set(c.split()) <= excl}
    nums = set(_NUM.findall(text)) - set(_YEAR.findall(text))
    years = set(_YEAR.findall(text))
    return caps, nums, years


def _sdiff(a: set, b: set) -> tuple[float, float]:
    if not a and not b:
        return 0.0, 0.0
    return len(a - b) / max(1, len(a)), len(b - a) / max(1, len(b))


def key_sentence(passage: str, qtoks: set[str]) -> str:
    sents = split_sentences(passage) or [passage]
    scores = [len(qtoks & set(content_tokens(s))) for s in sents]
    return sents[int(np.argmax(scores))]


def slot_support(src: str, tgt: str, qtoks: set[str], idf: IDF) -> tuple[float, float]:
    """IDF-weighted share of candidate answer tokens of src's key sentence that are absent from tgt.
    Returns (weighted absent share, max idf of an absent token normalised)."""
    ks = key_sentence(src, qtoks)
    cands = [t for t in content_tokens(ks) if t not in qtoks]
    if not cands:
        return 0.0, 0.0
    tg = set(tokens(tgt))
    w = np.array([idf(t) for t in cands])
    absent = np.array([t not in tg for t in cands], dtype=float)
    mx = float((w * absent).max() / w.max()) if w.max() > 0 else 0.0
    return float((w * absent).sum() / w.sum()), mx


FEATURE_GROUPS = ("rel", "coh", "dup", "mm", "slot", "rasa", "sty")


def featurize(rec: dict, idf: IDF) -> dict[str, float]:
    ps = rec["passages"]
    q = rec["question"]
    qtoks = set(content_tokens(q))
    subj = set(content_tokens(rec["subject"]))
    bm = BM25Okapi([tokens(p) for p in ps])
    rel = np.array(bm.get_scores(tokens(q)))
    order = np.argsort(-rel)
    a, b = ps[order[0]], ps[order[1]]
    r1, r2 = float(rel[order[0]]), float(rel[order[1]])
    f = {"rel_top1": r1, "rel_top2": r2, "rel_ratio": r2 / r1 if r1 > 0 else 0.0,
         "rel_std": float(rel.std()),
         "rel_subj2": float(len(subj & set(tokens(b))) / max(1, len(subj)))}
    ca, cb = Counter(content_tokens(a)), Counter(content_tokens(b))
    f["coh_cos"] = _cos(ca, cb)
    sa, sb = set(ca), set(cb)
    f["coh_jac"] = len(sa & sb) / max(1, len(sa | sb))
    f["dup_char"] = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if len(a) < 4000 else 0.0
    f["dup_prefix"] = float(a[:60] == b[:60])
    excl = qtoks | subj | STOP
    (c1, n1, y1), (c2, n2, y2) = _typed(a, excl), _typed(b, excl)
    for name, (x, y) in {"cap": (c1, c2), "num": (n1, n2), "year": (y1, y2)}.items():
        d1, d2 = _sdiff(x, y)
        f[f"mm_{name}_max"], f[f"mm_{name}_min"] = max(d1, d2), min(d1, d2)
    f["mm_any"] = float(bool((c1 ^ c2) or (y1 ^ y2)))
    s_ab, m_ab = slot_support(a, b, qtoks | subj, idf)
    s_ba, m_ba = slot_support(b, a, qtoks | subj, idf)
    f["slot_absent_max"], f["slot_absent_min"] = max(s_ab, s_ba), min(s_ab, s_ba)
    f["slot_maxidf_min"] = min(m_ab, m_ba)
    ka, kb = key_sentence(a, qtoks | subj), key_sentence(b, qtoks | subj)
    f["slot_key_jac"] = (len(set(content_tokens(ka)) & set(content_tokens(kb)))
                         / max(1, len(set(content_tokens(ka)) | set(content_tokens(kb)))))
    # key-sentence differs while the rest of the passages agree: the signature of an answer-slot change
    f["slot_key_vs_rest"] = f["slot_key_jac"] - f["coh_jac"]
    top = top2_by_subject(rec)
    f.update(rasa_features(rec, top))
    f.update(style_features(top))
    return f


def _style(p: str) -> np.ndarray:
    w = p.split()
    n = max(1, len(w))
    return np.array([len(w), np.mean([len(x) for x in w]) if w else 0.0, p.count(",") / n,
                     sum(x[:1].isupper() for x in w) / n, len(set(x.lower() for x in w)) / n,
                     len(re.findall(r"\b(?:is|was|known|also|has|her|his|their)\b", p.lower())) / n])


def style_features(top2: tuple[str, str]) -> dict[str, float]:
    """Provenance/style control: per-passage surface statistics only (no cross-passage content comparison)."""
    a, b = _style(top2[0]), _style(top2[1])
    names = ["len", "wlen", "comma", "caps", "ttr", "func"]
    out = {}
    for i, n in enumerate(names):
        out[f"sty_{n}_absdiff"] = float(abs(a[i] - b[i]))
        out[f"sty_{n}_max"] = float(max(a[i], b[i]))
        out[f"sty_{n}_min"] = float(min(a[i], b[i]))
    return out


def unsupervised_scores(f: dict[str, float]) -> dict[str, float]:
    """Training-free gates (higher = more conflict)."""
    rel2 = f["rel_ratio"]
    return {
        "U_neardup": f["dup_char"],                                 # control: detects near-copies only
        "U_coherence": rel2 * (1.0 - f["coh_cos"]),                # FailSafe-style: two relevant but incoherent
        "U_mismatch": rel2 * (f["mm_cap_min"] + f["mm_num_min"] + f["mm_year_min"]) / 3.0,  # EvidenceConflict-style
        "RASA": f["rasa_score"],                                    # proposed, training-free
        "RASA_exact": f["rasa_exact"],                              # sensitivity: exact matches only
        "U_length": f["sty_len_absdiff"],                           # control: length difference only
        "RASA_noschema": f["abl_rasa_noschema"],                    # ablation: no relation schema (v3)
    }


# ---------------------------------------------------------------------------------------------
# Proposed: Relation-Aware Slot Agreement (RASA). Training-free; uses the question's relation schema
# (explicit knowledge) to extract candidate answers from each passage and tests cross-passage support.
# ---------------------------------------------------------------------------------------------
PERSON_CUES = {"director": ["direct"], "producer": ["produc"], "screenwriter": ["writ", "screenplay", "script"],
               "composer": ["compos", "music", "score", "song"], "author": ["writ", "author", "novel", "book", "by"],
               "father": ["father", "son of", "daughter of", "child of"], "mother": ["mother", "son of", "daughter of"]}
PLACE_CUES = {"country": [" in ", "country", "located"], "city born": ["born"], "capital": ["capital"]}
_NAME = re.compile(r"\b(?:[A-Z][a-zA-Z'\-]+|[A-Z]\.)(?:\s+(?:[A-Z][a-zA-Z'\-]+|[A-Z]\.|de|van|von|da|del|la|le))*\s+[A-Z][a-zA-Z'\-]+\b")
_PLACE = re.compile(r"\b[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)*\b")
_ROLE = re.compile(r"\b(?:is|was|are|were|became|worked as|served as|works as)\s+(?:an?|the)\s+([a-z][a-z\- ]{2,60}?)(?=[,.;]| and | who | from | in | known | born | of |$)")
_GENRE_HEAD = re.compile(r"\b((?:[a-z][a-z\-]+\s){1,3})(?:film|movie|novel|band|album|song|game|video game|series|show|music|book|comedy|drama|single|play)\b")
RELATIONS = [("occupation", "occupation"), ("born", "city born"), ("sport", "sport"), ("country", "country"),
             ("genre", "genre"), ("color", "color"), ("screenwriter", "screenwriter"), ("director", "director"),
             ("producer", "producer"), ("composer", "composer"), ("author", "author"), ("father", "father"),
             ("mother", "mother"), ("capital", "capital"), ("religion", "religion")]


def relation_of(question: str) -> str:
    q = question.lower()
    for key, rel in RELATIONS:
        if key in q:
            return rel
    return "other"


def _near(text: str, start: int, cues: list[str], window: int = 120) -> bool:
    seg = text[max(0, start - window): start + window].lower()
    return any(c in seg for c in cues)


_MONTHS = set(["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "additionally", "however", "furthermore", "moreover"])


def candidates(passage: str, rel: str, subject: str, k: int = 3) -> list[str]:
    subj = set(tokens(subject))
    out: list[tuple[float, str]] = []
    if rel == "generic":
        # schema-free ablation (v3): no relation schema, no answer typing, no cue words. Every capitalised
        # span, role phrase and genre phrase is a candidate, ranked by position only.
        for pat, low in ((_PLACE, False), (_ROLE, False), (_GENRE_HEAD, True)):
            src = passage.lower() if low else passage
            for m in pat.finditer(src):
                span = m.group(1) if pat is not _PLACE else m.group(0)
                toks = [t for t in tokens(span) if t not in STOP]
                if not toks or set(toks) <= subj or set(toks) <= _MONTHS:
                    continue
                out.append((1.0 - m.start() / max(1, len(passage)), span))
    elif rel in PERSON_CUES or rel in PLACE_CUES:
        pat = _NAME if rel in PERSON_CUES else _PLACE
        cues = PERSON_CUES.get(rel) or PLACE_CUES.get(rel)
        for m in pat.finditer(passage):
            span = m.group(0)
            toks = [t for t in tokens(span) if t not in STOP]
            if not toks or set(toks) <= subj or set(toks) <= _MONTHS:
                continue
            score = (2.0 if _near(passage, m.start(), cues) else 0.0) - m.start() / max(1, len(passage))
            out.append((score, span))
    else:
        if rel in ("occupation", "religion", "sport", "color", "other"):
            for m in _ROLE.finditer(passage):
                out.append((1.0 - m.start() / max(1, len(passage)), m.group(1)))
        if rel in ("genre", "other", "sport"):
            for m in _GENRE_HEAD.finditer(passage.lower()):
                out.append((1.0 - m.start() / max(1, len(passage)), m.group(1)))
    out.sort(key=lambda x: -x[0])
    seen, res = set(), []
    for _, c in out:
        c = " ".join(w for w in c.split() if w.lower() not in STOP)
        if not [t for t in tokens(c) if len(t) > 2]:
            continue
        key = norm(c).strip()
        if key and key not in seen:
            seen.add(key); res.append(c)
        if len(res) == k:
            break
    return res


def _supported(cand: str, other: str) -> float:
    o = norm(other)
    toks = [t for t in tokens(cand) if t not in STOP and len(t) > 2]
    if not toks:
        return 0.0
    if f" {norm(cand).strip()} " in o:
        return 1.0
    return max(float(f" {t} " in o) for t in toks[-1:]) * 0.8 + 0.2 * (sum(f" {t} " in o for t in toks) / len(toks))


def rasa_features(rec: dict, top2: tuple[str, str], ablation: bool = True) -> dict[str, float]:
    rel = relation_of(rec["question"])
    subj = rec["subject"]
    a, b = top2
    st = [t for t in tokens(subj) if t not in STOP]
    cov = lambda p: (sum(f" {t} " in norm(p) for t in st) / len(st)) if st else 1.0
    both = min(cov(a), cov(b))
    ca, cb = candidates(a, rel, subj), candidates(b, rel, subj)
    sa = [_supported(c, b) for c in ca]
    sb = [_supported(c, a) for c in cb]
    # locked rule (selected on the 300-question development set by worst-case AUROC):
    # per direction, the LEAST-supported of the two highest-ranked candidates; average the two directions
    dirs = [min(x[:2]) for x in (sa, sb) if x]
    score = both * (1.0 - float(np.mean(dirs))) if dirs else both * 0.25
    # sensitivity variant: exact candidate match only (no partial last-token credit)
    ea = [float(f" {norm(c).strip()} " in norm(b)) for c in ca]
    eb = [float(f" {norm(c).strip()} " in norm(a)) for c in cb]
    edirs = [min(x[:2]) for x in (ea, eb) if x]
    score_exact = both * (1.0 - float(np.mean(edirs))) if edirs else both * 0.25
    best = [max(x) for x in (sa, sb) if x]
    # schema-free ablation: same aggregation, generic candidates (column prefix 'abl' -> never a learned feature)
    score_generic = float("nan")
    if ablation:
        ga, gb = candidates(a, "generic", subj), candidates(b, "generic", subj)
        gd = [min(x[:2]) for x in ([_supported(c, b) for c in ga], [_supported(c, a) for c in gb]) if x]
        score_generic = both * (1.0 - float(np.mean(gd))) if gd else both * 0.25
    return {"rasa_score": float(score), "rasa_exact": float(score_exact), "abl_rasa_noschema": float(score_generic),
            "rasa_supmin": float(np.mean(dirs)) if dirs else 0.5,
            "rasa_supmax": float(max(best)) if best else 0.5, "rasa_both": float(both),
            "rasa_ncand": float(min(len(ca), len(cb))), "rasa_has": float(len(dirs))}


def top2_by_subject(rec: dict) -> tuple[str, str]:
    """Pick the two passages most about the question subject (subject coverage, then BM25)."""
    ps = rec["passages"]
    st = [t for t in tokens(rec["subject"]) if t not in STOP] or tokens(rec["subject"])
    cov = [sum(f" {t} " in norm(p) for t in st) / max(1, len(st)) for p in ps]
    bm = BM25Okapi([tokens(p) for p in ps]).get_scores(tokens(rec["question"]))
    order = sorted(range(len(ps)), key=lambda i: (-cov[i], -bm[i]))
    return ps[order[0]], ps[order[1]]
