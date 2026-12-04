import numpy as np
import pytest

from ccgate.bm25 import FallbackBM25Okapi

CORPUS = [["the", "capital", "of", "france", "is", "paris"], ["paris", "is", "a", "city"],
          ["berlin", "is", "the", "capital", "of", "germany"], ["the", "the", "the"]]


def test_fallback_matches_rank_bm25():
    rb = pytest.importorskip("rank_bm25", exc_type=ImportError)
    for q in (["capital", "france"], ["the"], ["unknown"], ["paris", "is", "city", "the"]):
        a = rb.BM25Okapi(CORPUS).get_scores(q)
        b = FallbackBM25Okapi(CORPUS).get_scores(q)
        assert np.array_equal(a, b)


def test_fallback_ranks_relevant_first():
    s = FallbackBM25Okapi(CORPUS).get_scores(["capital", "france"])
    assert int(np.argmax(s)) == 0
