"""Text utilities: normalisation, alias matching, subject/slot extraction, sentence split."""
from __future__ import annotations

import re
from collections.abc import Iterable

STOP = set(["a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by", "with", "and", "or", "but", "is", "was", "are", "were", "be", "been", "being", "as", "that", "this", "these", "those", "it", "its", "he", "she", "they", "them", "his", "her", "their", "who", "whom", "whose", "what", "which", "when", "where", "why", "how", "than", "then", "there", "here", "also", "has", "have", "had", "not", "no", "nor", "so", "such", "into", "over", "under", "after", "before", "during", "about", "between", "through", "while", "within", "without", "can", "could", "would", "should", "may", "might", "will", "shall", "do", "does", "did", "one", "two", "many", "much", "most", "more", "other", "some", "any", "each", "every", "all", "both", "either", "neither", "own", "same", "very", "just", "only", "s", "known", "well", "de", "la", "le"])

_TEMPLATES = [
    r"^What is (?P<s>.+?)'s occupation\?$",
    r"^In what city was (?P<s>.+?) born\?$",
    r"^What sport does (?P<s>.+?) play\?$",
    r"^In what country is (?P<s>.+?)\?$",
    r"^What genre is (?P<s>.+?)\?$",
    r"^What color is (?P<s>.+?)\?$",
    r"^Who was the (?:screenwriter for|director of|producer of|composer of) (?P<s>.+?)\?$",
    r"^Who is the (?:author|father|mother) of (?P<s>.+?)\?$",
    r"^What is the (?:capital|religion) of (?P<s>.+?)\?$",
    r"^What is (?P<s>.+?)\?$",
]


def norm(s: str) -> str:
    """Lower-case, strip non-alphanumerics, collapse spaces, pad with spaces for word-boundary search."""
    return " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip() + " "


def tokens(s: str) -> list[str]:
    return norm(s).split()


def content_tokens(s: str) -> list[str]:
    return [t for t in tokens(s) if t not in STOP and len(t) > 1]


def contains_alias(text: str, aliases: Iterable[str], min_len: int = 3) -> bool:
    t = norm(text)
    for a in aliases:
        a = norm(a).strip()
        if len(a) >= min_len and f" {a} " in t:
            return True
    return False


def subject_of(question: str) -> str:
    for pat in _TEMPLATES:
        m = re.match(pat, question.strip())
        if m:
            return m.group("s")
    return question.strip().rstrip("?")


_SLOT_PATTERNS = [
    r"^(?P<a>.+?) (?:is|was|were|are) (?:the |a |an )?(?:director|producer|screenwriter|composer|author|writer|father|mother)s? (?:of|for|behind) ",
    r"^(?P<a>.+?) (?:directed|produced|wrote|composed|authored) ",
    r" (?:is|was) (?:the |a )?capital(?: city)? of (?P<a>.+)$",
    r" (?:was |is )?born in (?P<a>.+)$",
    r" plays? (?P<a>.+)$",
    r"'s occupation (?:is|was) (?P<a>.+)$",
    r"'s religion (?:is|was) (?P<a>.+)$",
    r" (?:is|was) (?:located )?in (?:the country of )?(?P<a>.+)$",
    r" (?:is|was) (?:a |an |the )?(?P<a>.+)$",
]


def counter_slot(counter_answer: str, question: str = "") -> str:
    """Extract the answer span from conflictQA counter answers, e.g.
    "Thampi Kannanthanam is the director of 21." -> "Thampi Kannanthanam";
    "X's occupation is film director." -> "film director"; "Cardiff is the capital of Ozaukee County." -> "Ozaukee County"."""
    s = counter_answer.strip().rstrip(".").strip()
    for pat in _SLOT_PATTERNS:
        m = re.search(pat, s)
        if m:
            a = m.group("a").strip().strip('"').strip()
            subj = subject_of(question) if question else ""
            if subj and norm(a).strip() == norm(subj).strip():
                continue
            return re.sub(r"^(?:the|a|an) ", "", a)
    return s


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    return [p for p in parts if p]


def replace_alias(text: str, aliases: Iterable[str], new: str) -> tuple[str, int]:
    """Replace every case-insensitive word-boundary occurrence of any alias (longest first) by `new`."""
    n = 0
    for a in sorted({a for a in aliases if len(a.strip()) >= 3}, key=len, reverse=True):
        pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(a.strip()) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        text, k = pat.subn(new, text)
        n += k
    return text, n
