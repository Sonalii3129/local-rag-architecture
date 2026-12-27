"""Builds the pipeline from environment variables."""

import os

from rag.chunking import load_folder
from rag.ollama import Ollama
from rag.pipeline import Pipeline
from rag.retrieval import BM25Retriever, ChromaRetriever, HybridRetriever

MODES = ("bm25", "dense", "hybrid")


def ollama_from_env() -> Ollama:
    return Ollama(
        os.getenv("OLLAMA_URL", "http://localhost:11434"),
        os.getenv("OLLAMA_MODEL", "llama3.2"),
        os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
    )


def build_retriever(mode: str, chunks, keywords: BM25Retriever, ollama: Ollama):
    if mode not in MODES:
        raise ValueError(f"RETRIEVER must be one of {MODES}, got {mode!r}")
    if mode == "bm25":
        return keywords
    dense = ChromaRetriever(chunks, ollama.embed)
    return dense if mode == "dense" else HybridRetriever([keywords, dense])


def build_pipeline() -> Pipeline:
    chunks = load_folder(os.getenv("DOCS_DIR", "docs"))
    keywords = BM25Retriever(chunks)
    ollama = ollama_from_env()
    retriever = build_retriever(os.getenv("RETRIEVER", "bm25"), chunks, keywords, ollama)
    return Pipeline(
        retriever, keywords, ollama.generate, min_coverage=float(os.getenv("MIN_COVERAGE", "0.3"))
    )
