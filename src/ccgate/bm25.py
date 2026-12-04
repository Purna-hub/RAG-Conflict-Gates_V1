"""BM25Okapi with the exact formula of rank_bm25 0.2.2 (Apache-2.0; k1=1.5, b=0.75, epsilon=0.25 idf floor).

The package uses rank_bm25 when it is installed. This fallback lets the code and tests run where the package index is
unreachable; tests/test_bm25.py checks that both give identical scores.
"""
import math

import numpy as np

try:  # pragma: no cover - depends on the environment
    from rank_bm25 import BM25Okapi as _RankBM25Okapi
except ImportError:  # pragma: no cover
    _RankBM25Okapi = None


class FallbackBM25Okapi:
    def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.doc_freqs, self.doc_len, self.idf = [], [], {}
        nd, total = {}, 0
        for doc in corpus:
            self.doc_len.append(len(doc)); total += len(doc)
            f = {}
            for w in doc:
                f[w] = f.get(w, 0) + 1
            self.doc_freqs.append(f)
            for w in f:
                nd[w] = nd.get(w, 0) + 1
        self.corpus_size = len(self.doc_freqs)
        self.avgdl = total / self.corpus_size
        idf_sum, negative = 0.0, []
        for w, freq in nd.items():
            idf = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
            self.idf[w] = idf; idf_sum += idf
            if idf < 0:
                negative.append(w)
        self.average_idf = idf_sum / len(self.idf)
        for w in negative:
            self.idf[w] = self.epsilon * self.average_idf

    def get_scores(self, query):
        score = np.zeros(self.corpus_size)
        doc_len = np.array(self.doc_len)
        for q in query:
            q_freq = np.array([(doc.get(q) or 0) for doc in self.doc_freqs])
            score += (self.idf.get(q) or 0) * (q_freq * (self.k1 + 1) /
                                               (q_freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)))
        return score


BM25Okapi = _RankBM25Okapi if _RankBM25Okapi is not None else FallbackBM25Okapi
