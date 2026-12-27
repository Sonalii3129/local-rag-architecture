# Local RAG

Ask questions about a folder of markdown files. Answers cite the section they came from, and the system refuses when the documents don't cover the question. Everything runs on your machine through [Ollama](https://ollama.com).

```mermaid
flowchart LR
  D[Markdown files] --> C[Chunk by section]
  C --> R[Retrieve top 4]
  Q[Question] --> R
  R --> G{Enough overlap?}
  G -- no --> X[Refuse]
  G -- yes --> L[Local LLM]
  L --> V{Valid citations?}
  V -- no --> X
  V -- yes --> A[Cited answer]
```

## Results

Keyword retrieval on 30 held-out questions (`python -m eval.run`):

| Measure | Result |
|---|---|
| Correct section ranked first | 17 of 22 |
| Correct section in the top 4 | 21 of 22 |
| Answerable questions passed to the model | 19 of 22 |
| Unanswerable questions stopped before the model | 2 of 8 |

**The overlap check is the weak part.** It stopped 4 of 5 unanswerable questions in the development set but only 2 of 8 in the test set. "How many people are on the data team?" shares words with the documents, so it gets through. For those questions, refusing depends on the model following its instructions, and these numbers don't measure that.

The five questions not ranked first mostly use different words from the documents, such as "reload several months of history" for "backfills". That is the case vector search should help with.

Vector, hybrid and full-answer results aren't published yet. The **Full evaluation** workflow in the Actions tab produces them.

The eight documents describe a made-up data team. The documents and questions were written together for this project, so treat the scores as a regression check, not as a prediction for other documents.

## Run it

You need Python 3.11 or later, and Ollama.

```bash
ollama pull llama3.2
pip install -e ".[dense,ui,dev]"
uvicorn rag.api:app
```

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How long do rows stay in the reject table?"}'
```

For the web page, run `streamlit run app.py`. For Docker:

```bash
docker compose up --build -d
docker compose exec ollama ollama pull llama3.2
```

To use your own files, set `DOCS_DIR` to a folder of `.md` files.

| Variable | Default | Purpose |
|---|---|---|
| `DOCS_DIR` | `docs` | Folder to search |
| `RETRIEVER` | `bm25` | `bm25`, `dense` or `hybrid` |
| `OLLAMA_MODEL` | `llama3.2` | Model that writes answers |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Used by `dense` and `hybrid`; pull it first |
| `MIN_COVERAGE` | `0.3` | Overlap needed before the model is called |

## Design choices

- **Chunks follow headings.** A policy section usually answers one question, so splitting there keeps each answer whole and gives citations a readable name.
- **BM25 is the default.** It needs no model, and it is the baseline vector search has to beat.
- **Hybrid search uses reciprocal rank fusion.** BM25 scores and cosine distances aren't on the same scale, so it combines ranks instead.
- **Citations are checked in code.** An answer with no citation, or one pointing at a source that wasn't supplied, becomes a refusal. This proves the source exists, not that it supports the sentence.
- **The threshold was picked on the development questions only.** At 0.3 it blocked no answerable development question.

## Limits

- Markdown only.
- The index is in memory and rebuilt at startup, which suits small folders.
- No authentication, so don't expose the API publicly.

## Tests

```bash
pytest
```

The tests replace Ollama with a fake server, so they run without a model. CI fails if retrieval drops below the results above.
