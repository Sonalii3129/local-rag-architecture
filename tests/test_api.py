import json

import httpx
import pytest
from fastapi.testclient import TestClient

from rag.api import app, get_pipeline
from rag.chunking import load_folder
from rag.ollama import Ollama, OllamaError
from rag.pipeline import Pipeline
from rag.retrieval import BM25Retriever


def ollama(handler):
    client = Ollama("http://ollama.test", "chat-model", "embed-model")
    client.http = httpx.Client(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    )
    return client


@pytest.fixture
def client_for():
    def make(handler):
        keywords = BM25Retriever(load_folder("docs"))
        pipeline = Pipeline(keywords, keywords, ollama(handler).generate)
        app.dependency_overrides[get_pipeline] = lambda: pipeline
        return TestClient(app)

    yield make
    app.dependency_overrides.clear()


def test_ask_sends_sources_to_ollama_and_returns_citations(client_for):
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"response": "Ninety days [1]."})

    response = client_for(handler).post(
        "/ask", json={"question": "How long do rows stay in the reject table?"}
    )
    body = response.json()
    assert response.status_code == 200
    assert body["citations"][0]["source"] == "reject-handling.md"
    assert "Rows stay in the reject table for 90 days" in sent["prompt"]
    assert sent["options"]["temperature"] == 0


def test_model_outage_is_a_503(client_for):
    response = client_for(lambda request: httpx.Response(500)).post(
        "/ask", json={"question": "How long do rows stay in the reject table?"}
    )
    assert response.status_code == 503


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_bad_questions_are_rejected(client_for, question):
    client = client_for(lambda request: httpx.Response(200, json={}))
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_embed_returns_vectors():
    client = ollama(lambda request: httpx.Response(200, json={"embeddings": [[1.0, 0.0]]}))
    assert client.embed(["text"]) == [[1.0, 0.0]]


def test_connection_failure_is_wrapped():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaError):
        ollama(handler).generate("hi")
