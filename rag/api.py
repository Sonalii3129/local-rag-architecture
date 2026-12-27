from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from rag.config import build_pipeline
from rag.ollama import OllamaError
from rag.pipeline import Pipeline

app = FastAPI(title="Local RAG", version="1.0.0")


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


class Citation(BaseModel):
    number: int
    source: str
    section: str
    text: str


class AnswerBody(BaseModel):
    answer: str
    refused: bool
    reason: str | None = Field(description="Why the question was refused, if it was")
    citations: list[Citation]


@lru_cache
def get_pipeline() -> Pipeline:
    return build_pipeline()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question, pipeline: Annotated[Pipeline, Depends(get_pipeline)]) -> AnswerBody:
    try:
        result = pipeline.ask(body.question)
    except OllamaError as error:
        raise HTTPException(503, "The language model is unavailable") from error
    citations = [
        Citation(number=n, source=c.source, section=c.section, text=c.text)
        for n, c in enumerate(result.citations, start=1)
    ]
    return AnswerBody(
        answer=result.text, refused=result.refused, reason=result.reason, citations=citations
    )
