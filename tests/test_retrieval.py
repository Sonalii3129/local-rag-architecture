import pytest

from rag.chunking import Chunk
from rag.retrieval import BM25Retriever, ChromaRetriever, HybridRetriever, tokenize

CHUNKS = [
    Chunk("a", "a.md", "Files", "Rejected files are kept for thirty days."),
    Chunk("b", "b.md", "Totals", "Premium totals must match."),
    Chunk("c", "c.md", "Rota", "One analyst is on call each week."),
]


class Fixed:
    def __init__(self, order):
        self.order = order

    def search(self, query, k):
        return [CHUNKS[i] for i in self.order][:k]


def test_word_endings_match():
    assert tokenize("rejecting files") == tokenize("rejected file")


def test_bm25_ranks_the_matching_chunk_first():
    assert BM25Retriever(CHUNKS).search("How long is a rejected file kept?", 2)[0].id == "a"


def test_bm25_returns_nothing_without_shared_words():
    assert BM25Retriever(CHUNKS).search("parental leave", 3) == []


def test_coverage_separates_known_from_unknown():
    bm25 = BM25Retriever(CHUNKS)
    assert bm25.coverage("premium totals", [CHUNKS[1]]) == pytest.approx(1)
    assert bm25.coverage("parental leave", CHUNKS) == 0
    assert bm25.coverage("what is the", CHUNKS) == 0


def test_hybrid_prefers_chunks_both_retrievers_like():
    hybrid = HybridRetriever([Fixed([0, 1]), Fixed([2, 1])])
    assert hybrid.search("anything", 1)[0].id == "b"


def test_chroma_returns_the_nearest_vector():
    pytest.importorskip("chromadb")
    vectors = {"Files": [1.0, 0, 0], "Totals": [0, 1.0, 0], "Rota": [0, 0, 1.0]}

    def embed(texts):
        return [vectors.get(t.split("\n")[0], [0.1, 0.9, 0.0]) for t in texts]

    assert ChromaRetriever(CHUNKS, embed).search("money", 1)[0].id == "b"
