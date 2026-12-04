"""How alike two texts are. Lexical always works; meaning-based is used when rl_search's model is installed."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol

from .text import terms


class Similarity(Protocol):
    threshold: float  # scores at or above this mean "about the same thing"

    def scores(self, query: str, texts: Sequence[str]) -> list[float]: ...


class Lexical:
    """Cosine over stemmed content words. No dependencies; exact on every machine."""

    threshold = 0.2

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        q = Counter(terms(query))
        qn = math.sqrt(sum(v * v for v in q.values()))
        out: list[float] = []
        for text in texts:
            d = Counter(terms(text))
            dn = math.sqrt(sum(v * v for v in d.values()))
            out.append(sum(q[t] * d[t] for t in q.keys() & d.keys()) / (qn * dn) if qn and dn else 0.0)
        return out


class Semantic:
    """Averaged static word vectors from rl_search's pinned model (potion-base-8M): `laptop` meets `notebook`."""

    threshold = 0.45

    def __init__(self) -> None:
        import numpy as np
        from rl_search_model import MODEL_DIR
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        self._np: Any = np
        self._table: Any = load_file(str(MODEL_DIR / "model.safetensors"))["embeddings"]
        self._tokenizer: Any = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()
        self._unknown = self._tokenizer.token_to_id("[UNK]")
        self._lexical = Lexical()

    def _embed(self, texts: Sequence[str]) -> Any:
        np = self._np
        out = np.zeros((len(texts), self._table.shape[1]), dtype=np.float64)
        for row, enc in enumerate(self._tokenizer.encode_batch(list(texts), add_special_tokens=False)):
            ids = [i for i in enc.ids if i != self._unknown][:256]
            if ids:
                mean = self._table[ids].astype(np.float64).mean(axis=0)
                norm = float(np.linalg.norm(mean))
                if norm > 0:
                    out[row] = mean / norm
        return out

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        vectors = self._embed([query, *texts])
        meaning = (vectors[1:] @ vectors[0]).tolist()
        # A shared word is strong evidence even when the averaged vectors drift apart on long texts.
        words = self._lexical.scores(query, texts)
        return [max(float(m), w * (self.threshold / Lexical.threshold)) for m, w in zip(meaning, words, strict=True)]


@lru_cache(maxsize=1)
def default_similarity() -> Similarity:
    try:
        return Semantic()
    except Exception:  # model wheel or numpy missing: lexical is the always-available floor
        return Lexical()
