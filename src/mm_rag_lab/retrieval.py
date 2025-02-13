from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from .vectorizer import cosine, hashing_vector


K1 = 1.5
B = 0.75


def _tokenize(text: str) -> List[str]:
    return [t.strip().lower() for t in text.split() if t.strip()]


def _bm25_score(query: str, doc: Dict[str, object], idf: Dict[str, float], avg_len: float) -> float:
    tf = doc["tf"]
    doc_len = max(int(doc["len"]), 1)
    score = 0.0
    for term in _tokenize(query):
        f = tf.get(term, 0)
        if not f:
            continue
        term_idf = idf.get(term, 0.0)
        denom = f + K1 * (1 - B + B * doc_len / max(avg_len, 1e-6))
        score += term_idf * (f * (K1 + 1)) / denom
    return score


def _rrf(ranks: List[List[Tuple[str, float]]], k: int = 60) -> Dict[str, float]:
    fused: Dict[str, float] = defaultdict(float)
    for ranked in ranks:
        for idx, (doc_id, _) in enumerate(ranked, start=1):
            fused[doc_id] += 1.0 / (k + idx)
    return dict(fused)


def query_index(index: Dict[str, object], text: str, top_k: int = 5) -> List[Dict[str, object]]:
    docs = index["docs"]
    idf = index["idf"]
    avg_len = index["avg_len"]

    qvec = hashing_vector(text)

    lexical_rank = sorted(
        ((d["id"], _bm25_score(text, d, idf, avg_len)) for d in docs),
        key=lambda x: x[1],
        reverse=True,
    )
    semantic_rank = sorted(
        ((d["id"], cosine(qvec, d["vec"])) for d in docs),
        key=lambda x: x[1],
        reverse=True,
    )

    fused = _rrf([lexical_rank[:50], semantic_rank[:50]])
    by_id = {d["id"]: d for d in docs}
    final_rank = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]

    return [{"id": doc_id, "score": score, "record": by_id[doc_id]} for doc_id, score in final_rank]
