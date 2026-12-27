"""Measure retrieval, and optionally full answers, against eval/questions.jsonl.

python -m eval.run                      keyword retrieval only, no model needed
python -m eval.run --mode hybrid        needs Ollama with an embedding model
python -m eval.run --answers            also generates answers with Ollama
"""

import argparse
import json
from pathlib import Path

from rag.chunking import load_folder
from rag.config import MODES, build_retriever, ollama_from_env
from rag.pipeline import Pipeline
from rag.retrieval import BM25Retriever


def load_questions(split: str) -> list[dict]:
    lines = Path(__file__).with_name("questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [q for q in map(json.loads, lines) if q["split"] == split]


def evaluate(pipeline: Pipeline, questions: list[dict], answers: bool = False) -> dict:
    answerable = [q for q in questions if q["section"]]
    unanswerable = [q for q in questions if not q["section"]]
    ranks, passed = [], 0
    misses = []
    for q in answerable:
        chunks, supported = pipeline.retrieve(q["question"])
        sections = [c.section for c in chunks]
        rank = sections.index(q["section"]) + 1 if q["section"] in sections else None
        ranks.append(rank)
        passed += supported
        if rank != 1 or not supported:
            misses.append({"question": q["question"], "rank": rank, "passed_gate": supported})
    stopped = [not pipeline.retrieve(q["question"])[1] for q in unanswerable]
    result = {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "hit@1": sum(r == 1 for r in ranks),
        f"hit@{pipeline.k}": sum(r is not None for r in ranks),
        "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        "answerable_passing_gate": passed,
        "unanswerable_stopped_by_gate": sum(stopped),
        "misses": misses,
        "let_through": [q["question"] for q, s in zip(unanswerable, stopped, strict=True) if not s],
    }
    if answers:
        replies = [(q, pipeline.ask(q["question"])) for q in questions]
        result["answered_citing_expected_section"] = sum(
            q["section"] in [c.section for c in a.citations] for q, a in replies if q["section"]
        )
        result["answerable_refused"] = sum(a.refused for q, a in replies if q["section"])
        result["unanswerable_refused"] = sum(a.refused for q, a in replies if not q["section"])
        result["replies"] = [
            {
                "question": q["question"],
                "expected": q["section"],
                "answer": a.reason if a.refused else a.text,
                "cited": [c.section for c in a.citations],
            }
            for q, a in replies
        ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--mode", choices=MODES, default="bm25")
    parser.add_argument("--min-coverage", type=float, default=0.3)
    parser.add_argument("--answers", action="store_true")
    args = parser.parse_args()

    chunks = load_folder("docs")
    keywords = BM25Retriever(chunks)
    ollama = ollama_from_env()
    retriever = build_retriever(args.mode, chunks, keywords, ollama)
    pipeline = Pipeline(retriever, keywords, ollama.generate, min_coverage=args.min_coverage)
    result = evaluate(pipeline, load_questions(args.split), args.answers)
    print(json.dumps({"split": args.split, "mode": args.mode, **result}, indent=2))


if __name__ == "__main__":
    main()
