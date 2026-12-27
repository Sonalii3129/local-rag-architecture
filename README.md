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

Measured on 30 held-out questions, 22 answerable and 8 not, with `llama3.2` and `nomic-embed-text` on CPU ([run, December 2026](https://github.com/Sonalii3129/local-rag-architecture/actions/runs/52181459056)):

| Measure | Keyword | Vector | Hybrid |
|---|---|---|---|
| Correct section ranked first | 17/22 | **21/22** | 17/22 |
| Correct section in the top 4 | 21/22 | 22/22 | 22/22 |
| Answered, citing the correct section | 10/22 | 9/22 | 11/22 |
| Refused a question it could have answered | 12/22 | 13/22 | 11/22 |
| Refused a question it could not answer | 8/8 | 8/8 | 8/8 |

**It doesn't make things up here, but it refuses too often.** All 8 unanswerable questions were refused, and the 30 answers given across the three modes match the documents. The cost is that about half the answerable questions were refused too.

**Finding the right section is not the problem.** Vector search put it in the top 4 every time and still refused 13 questions:

- **5: the model said the answer wasn't there.** All five are yes/no questions, such as "Can we release on a Friday?" The document says Tuesday to Thursday, and the model didn't make that step.
- **4: the reply had no valid citation**, so the code rejected it.
- **4: the word-overlap check stopped them** before the model was called. It compares words, so it blocks questions that vector search had matched by meaning.

The next fixes are to try the overlap check on meaning instead of words, and to ask again when a citation is missing. Both need a fresh set of test questions, because these have now been studied.

The eight documents describe a made-up data team and were written together with the questions. Thirty questions is a small set, so small gaps between columns mean little.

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
- **BM25 is the default.** It needs no embedding model to be pulled first. Vector search ranks better, so use `RETRIEVER=dense` if you have one.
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

The tests replace Ollama with a fake server, so they run without a model. CI fails if keyword retrieval drops below the results above. The **Full evaluation** workflow runs the questions through a real model.
