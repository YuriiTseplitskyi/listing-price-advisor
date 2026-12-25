"""A small in-memory BM25 index."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


@dataclass(slots=True)
class BM25Index:
    documents: list[list[str]]
    doc_lengths: np.ndarray
    avgdl: float
    doc_freq: dict[str, int]
    term_freqs: list[dict[str, int]]
    k1: float = 1.5
    b: float = 0.75

    @classmethod
    def from_texts(cls, texts: Iterable[str], *, k1: float = 1.5, b: float = 0.75) -> BM25Index:
        documents = [tokenize(text) for text in texts]
        doc_lengths = np.asarray([len(doc) for doc in documents], dtype=np.float32)
        avgdl = float(np.mean(doc_lengths)) if len(documents) else 0.0
        doc_freq: dict[str, int] = {}
        term_freqs: list[dict[str, int]] = []
        for doc in documents:
            freqs: dict[str, int] = {}
            for token in doc:
                freqs[token] = freqs.get(token, 0) + 1
            term_freqs.append(freqs)
            for token in freqs:
                doc_freq[token] = doc_freq.get(token, 0) + 1
        return cls(
            documents=documents,
            doc_lengths=doc_lengths,
            avgdl=avgdl,
            doc_freq=doc_freq,
            term_freqs=term_freqs,
            k1=k1,
            b=b,
        )

    def score(self, query_text: str) -> np.ndarray:
        if not self.documents:
            return np.zeros((0,), dtype=np.float32)
        query_tokens = tokenize(query_text)
        if not query_tokens:
            return np.zeros((len(self.documents),), dtype=np.float32)
        scores = np.zeros((len(self.documents),), dtype=np.float32)
        total_docs = len(self.documents)
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for doc_index, tf in enumerate(self.term_freqs):
            score = 0.0
            doc_length = float(self.doc_lengths[doc_index])
            length_component = 1.0 - self.b + self.b * (doc_length / avgdl)
            for token in query_tokens:
                freq = tf.get(token, 0)
                if freq <= 0:
                    continue
                df = self.doc_freq.get(token, 0)
                idf = math.log(1.0 + ((total_docs - df + 0.5) / (df + 0.5)))
                numerator = freq * (self.k1 + 1.0)
                denominator = freq + self.k1 * length_component
                score += idf * (numerator / max(denominator, 1e-12))
            scores[doc_index] = float(score)
        return scores
