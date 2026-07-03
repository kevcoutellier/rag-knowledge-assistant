# RAG Knowledge Assistant

Production-style **Retrieval-Augmented Generation** pipeline, built the way I build RAG at work: an explicit **LangGraph** flow with retrieval grading and hallucination checking — not a black-box chain.

[![CI](https://github.com/kevcoutellier/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/kevcoutellier/rag-knowledge-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Why this repo

Most RAG demos are 30 lines of `RetrievalQA`. Real knowledge assistants fail differently: bad chunks get retrieved, answers hallucinate beyond the context, and nobody measures quality. This project addresses those failure modes explicitly:

- **Self-corrective LangGraph flow** — retrieve → grade documents → generate → check groundedness, with a retry loop and honest "I don't know" fallback
- **Hybrid retrieval** — dense (ChromaDB) + sparse (BM25) with score fusion
- **Evaluation as a first-class citizen** — RAGAS metrics (faithfulness, answer relevancy, context precision) on a versioned test set
- **Observability** — optional Langfuse tracing on every node
- **Provider-agnostic** — Azure OpenAI, OpenAI, or local Ollama, switched by env var

## Architecture

```mermaid
graph LR
    Q[Question] --> R[Retrieve<br/>hybrid: dense + BM25]
    R --> G{Grade docs<br/>relevant?}
    G -- yes --> A[Generate answer<br/>grounded in context]
    G -- "no docs relevant" --> F[Fallback:<br/>say so honestly]
    A --> H{Groundedness<br/>check}
    H -- grounded --> OK[Answer + sources]
    H -- hallucination --> RW[Rewrite query] --> R
```

## Quickstart

```bash
git clone https://github.com/kevcoutellier/rag-knowledge-assistant.git
cd rag-knowledge-assistant
pip install -e ".[dev]"
cp .env.example .env        # set your provider + keys

# 1. Ingest documents (pdf, md, txt)
rag ingest ./docs_corpus

# 2. Ask from the CLI
rag ask "What does the maintenance contract cover?"

# 3. Or serve the API
uvicorn rag_assistant.api:app --reload
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "What does the maintenance contract cover?"}'
```

### Docker

```bash
docker compose up --build    # API on :8000, ChromaDB on :8001
```

## Evaluation

```bash
rag eval eval/dataset.example.jsonl
```

Runs the full pipeline against a QA test set and reports **RAGAS** metrics:

| Metric | What it catches |
|---|---|
| Faithfulness | Answers not grounded in retrieved context (hallucination) |
| Answer relevancy | Answers that dodge the question |
| Context precision | Retriever pulling irrelevant chunks |

CI fails if faithfulness drops below the configured threshold — retrieval regressions get caught before merge.

## Configuration

Everything is driven by environment variables (see `.env.example`):

| Variable | Values | Default |
|---|---|---|
| `LLM_PROVIDER` | `azure` / `openai` / `ollama` | `azure` |
| `EMBEDDING_PROVIDER` | `azure` / `openai` / `ollama` | same as LLM |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | ints | `800` / `120` |
| `RETRIEVAL_K` | top-k after fusion | `4` |
| `LANGFUSE_PUBLIC_KEY` … | set to enable tracing | off |

## Project layout

```
src/rag_assistant/
├── config.py        # pydantic-settings, single source of truth
├── llm.py           # provider factory (Azure / OpenAI / Ollama)
├── ingest.py        # loaders + chunking
├── vectorstore.py   # ChromaDB persistence
├── retriever.py     # hybrid dense + BM25 retrieval
├── graph.py         # the LangGraph state machine
├── tracing.py       # optional Langfuse callbacks
├── api.py           # FastAPI (/ask, /ingest, /health)
└── cli.py           # typer CLI (ingest / ask / eval)
eval/                # RAGAS evaluation harness + dataset
tests/               # unit tests (no API key needed — LLM mocked)
```

## Stack

`Python 3.11` · `LangChain` · `LangGraph` · `ChromaDB` · `Azure OpenAI` · `FastAPI` · `RAGAS` · `Langfuse` · `Docker` · `GitHub Actions`

## Author

**Kevin Coutellier** — GenAI Specialist @ Amadeus · MSc AI & Big Data @ Epitech
[LinkedIn](https://www.linkedin.com/in/kevin-coutellier-1b900b7b/) · [Portfolio](https://kevin-coutellier.vercel.app)

MIT License.
