"""Small client for the two Ollama endpoints this project needs."""

import httpx


class OllamaError(RuntimeError):
    pass


class Ollama:
    def __init__(self, base_url: str, model: str, embed_model: str, timeout: float = 120.0):
        self.model = model
        self.embed_model = embed_model
        self.http = httpx.Client(base_url=base_url, timeout=timeout)

    def _post(self, path: str, body: dict) -> dict:
        try:
            response = self.http.post(path, json=body)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise OllamaError(f"Ollama request to {path} failed: {error}") from error

    def generate(self, prompt: str) -> str:
        body = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
        return self._post("/api/generate", body).get("response", "").strip()

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._post("/api/embed", {"model": self.embed_model, "input": texts})["embeddings"]
