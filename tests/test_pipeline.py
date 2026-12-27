import pytest

from rag.chunking import load_folder
from rag.pipeline import NOT_FOUND, REFUSAL, Pipeline
from rag.retrieval import BM25Retriever

QUESTION = "How long do rows stay in the reject table?"


def pipeline(reply):
    keywords = BM25Retriever(load_folder("docs"))
    generate = reply if callable(reply) else lambda prompt: reply
    return Pipeline(keywords, keywords, generate)


def test_answer_returns_the_cited_chunk():
    answer = pipeline("They stay for 90 days [1].").ask(QUESTION)
    assert not answer.refused
    assert [c.section for c in answer.citations] == ["Reject Handling > Retention"]


def test_citations_are_renumbered_to_match_the_list():
    p = pipeline("First [3]. Second [1]. Again [3].")
    chunks, _ = p.retrieve(QUESTION)
    answer = p.ask(QUESTION)
    assert answer.text == "First [1]. Second [2]. Again [1]."
    assert answer.citations == [chunks[2], chunks[0]]


def test_model_is_not_called_when_retrieval_is_weak():
    def fail(prompt):
        raise AssertionError("model should not be called")

    answer = pipeline(fail).ask("How do I book a meeting room?")
    assert (answer.refused, answer.reason) == (True, "weak_retrieval")


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (NOT_FOUND, "not_in_sources"),
        ("", "not_in_sources"),
        ("90 days.", "invalid_citations"),
        ("90 days [9].", "invalid_citations"),
        ("90 days [0].", "invalid_citations"),
    ],
)
def test_unusable_replies_become_refusals(reply, reason):
    answer = pipeline(reply).ask(QUESTION)
    assert (answer.text, answer.reason, answer.citations) == (REFUSAL, reason, [])
