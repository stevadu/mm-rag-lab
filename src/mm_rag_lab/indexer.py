from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List

from .vectorizer import hashing_vector


Record = Dict[str, object]
Index = Dict[str, object]


def _tokenize(text: str) -> List[str]:
    return [t.strip().lower() for t in text.split() if t.strip()]


def build_index(records: List[Record]) -> Index:
    docs: List[Dict[str, object]] = []
    doc_freq: Counter[str] = Counter()

    for rec in records:
        text = str(rec.get("text", ""))
        tokens = _tokenize(text)
        tf = Counter(tokens)
        for t in set(tokens):
            doc_freq[t] += 1
        docs.append(
            {
                "id": rec.get("id"),
                "text": text,
                "modality": rec.get("modality", "text"),
                "tags": rec.get("tags", []),
                "tf": dict(tf),
                "len": len(tokens),
                "vec": hashing_vector(text + " " + " ".join(rec.get("tags", []))),
            }
        )

    n_docs = max(len(docs), 1)
    avg_len = sum(d["len"] for d in docs) / n_docs
    idf = {
        term: math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        for term, df in doc_freq.items()
    }

    return {"docs": docs, "idf": idf, "avg_len": avg_len}


def load_jsonl(path: str) -> List[Record]:
    items: List[Record] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def save_index(index: Index, path: str) -> None:
    Path(path).write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index(path: str) -> Index:
    return json.loads(Path(path).read_text(encoding="utf-8"))
