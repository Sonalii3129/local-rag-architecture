"""Keyword (BM25), vector (Chroma) and hybrid retrieval behind one interface."""

import math
import re
from collections import Counter
from collections.abc import Callable
from typing import Protocol

from rag.chunking import Chunk

STOPWORDS = frozenset(
    "a an and are as at be been being but by can could did do does for from get had has have how i "
    "if in into is it its may me must my of on or our should so that the their them then there "
    "these they this to was we were what when where which who why will with would you your".split()
)


def _stem(word: str) -> str:
    """Strip common endings so 'files' matches 'file' and 'rejected' matches 'reject'."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(word) for word in words if word not in STOPWORDS]


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Chunk]: ...


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.counts = [Counter(tokenize(chunk.searchable)) for chunk in chunks]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.mean_length = sum(self.lengths) / len(chunks)
        self.document_frequency = Counter(term for count in self.counts for term in count)

    def idf(self, term: str) -> float:
        frequency = self.document_frequency[term]
        return math.log(1 + (len(self.chunks) - frequency + 0.5) / (frequency + 0.5))

    def _score(self, terms: set[str], i: int) -> float:
        norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.mean_length)
        return sum(
            self.idf(t) * self.counts[i][t] * (self.k1 + 1) / (self.counts[i][t] + norm)
            for t in terms
            if self.counts[i][t]
        )

    def search(self, query: str, k: int) -> list[Chunk]:
        terms = set(tokenize(query))
        scored = [(self._score(terms, i), i) for i in range(len(self.chunks))]
        ranked = sorted((pair for pair in scored if pair[0] > 0), key=lambda p: (-p[0], p[1]))
        return [self.chunks[i] for _, i in ranked[:k]]

    def coverage(self, query: str, chunks: list[Chunk]) -> float:
        """Share of the question's words found in `chunks`, with rare words counting more."""
        terms = set(tokenize(query))
        total = sum(self.idf(t) for t in terms)
        if not total:
            return 0.0
        found = {t for chunk in chunks for t in tokenize(chunk.searchable)}
        return sum(self.idf(t) for t in terms & found) / total


class ChromaRetriever:
    """Vector search. `embed` maps texts to vectors, so tests need no model."""

    def __init__(self, chunks: list[Chunk], embed: Callable[[list[str]], list[list[float]]]):
        import chromadb

        self.by_id = {chunk.id: chunk for chunk in chunks}
        self.embed = embed
        client = chromadb.EphemeralClient()
        if any(c.name == "chunks" for c in client.list_collections()):
            client.delete_collection("chunks")
        self.collection = client.create_collection(
            "chunks", embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        self.collection.add(
            ids=list(self.by_id), embeddings=embed([chunk.searchable for chunk in chunks])
        )

    def search(self, query: str, k: int) -> list[Chunk]:
        found = self.collection.query(
            query_embeddings=self.embed([query]), n_results=min(k, len(self.by_id))
        )
        return [self.by_id[i] for i in found["ids"][0]]


class HybridRetriever:
    """Reciprocal rank fusion: combines rankings without comparing their raw scores."""

    def __init__(self, retrievers: list[Retriever], constant: int = 60, pool: int = 20):
        self.retrievers = retrievers
        self.constant = constant
        self.pool = pool

    def search(self, query: str, k: int) -> list[Chunk]:
        scores: Counter[str] = Counter()
        chunks: dict[str, Chunk] = {}
        for retriever in self.retrievers:
            for rank, chunk in enumerate(retriever.search(query, self.pool), start=1):
                scores[chunk.id] += 1 / (self.constant + rank)
                chunks[chunk.id] = chunk
        return [chunks[i] for i, _ in scores.most_common(k)]
