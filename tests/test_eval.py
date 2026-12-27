"""Fails the build if a change makes keyword retrieval worse on the held-out questions."""

from eval.run import evaluate, load_questions
from rag.chunking import load_folder
from rag.pipeline import Pipeline
from rag.retrieval import BM25Retriever

# Measured December 2026, out of 22 answerable questions.
HIT_AT_1 = 17
HIT_AT_4 = 21


def test_questions_point_at_real_sections():
    sections = {c.section for c in load_folder("docs")}
    questions = load_questions("dev") + load_questions("test")
    assert {q["section"] for q in questions if q["section"]} <= sections


def test_retrieval_does_not_regress():
    keywords = BM25Retriever(load_folder("docs"))
    result = evaluate(Pipeline(keywords, keywords, lambda prompt: ""), load_questions("test"))
    assert result["hit@4"] >= HIT_AT_4
    assert result["hit@1"] >= HIT_AT_1
