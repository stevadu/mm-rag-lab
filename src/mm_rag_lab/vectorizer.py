from __future__ import annotations

import hashlib
import math
from typing import Iterable, List


def _tokenize(text: str) -> List[str]:
    return [t.strip().lower() for t in text.split() if t.strip()]


def hashing_vector(text: str, dim: int = 256) -> List[float]:
    """Dependency-free hashing vector for fast semantic baseline experiments."""
    vec = [0.0] * dim
    for tok in _tokenize(text):
        idx = int(hashlib.sha1(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def cosine(a: Iterable[float], b: Iterable[float]) -> float:
    a_list = list(a)
    b_list = list(b)
    if len(a_list) != len(b_list):
        raise ValueError("vector length mismatch")
    return sum(x * y for x, y in zip(a_list, b_list))
