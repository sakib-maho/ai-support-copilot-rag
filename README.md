# AI Support Copilot RAG

<!-- BrandCloud:readme-standard -->
[![Maintained](https://img.shields.io/badge/Maintained-yes-brightgreen.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/sakib-maho/ai-support-copilot-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/sakib-maho/ai-support-copilot-rag/actions/workflows/ci.yml)

Demo backend project for an internal support copilot built with retrieval-augmented generation (RAG) principles.

## Features

- BM25 + cosine hybrid lexical retrieval
- JSON persistence for ingested documents

- document ingestion with configurable chunking
- lexical retrieval across indexed support chunks
- grounded answer response with chunk citations
- API stats endpoint for indexed document/chunk counts
- automated API tests and retrieval evaluation script
- Dockerized runtime and GitHub Actions CI

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
uvicorn copilot_rag.main:app --reload
```

Open: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Docker

```bash
docker build -t ai-support-copilot-rag .
docker run --rm -p 8000:8000 ai-support-copilot-rag
```

## API Example

Ingest:

```bash
curl -X POST "http://127.0.0.1:8000/v1/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "doc_id": "reset-password",
        "title": "Password Reset Guide",
        "content": "Users can reset passwords from account settings. They receive an email with a secure link valid for 30 minutes."
      }
    ]
  }'
```

Query:

```bash
curl -X POST "http://127.0.0.1:8000/v1/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "How long is the password reset link valid?"}'
```

## Quality Checks

Run API tests:

```bash
pytest -q
```

Run retrieval evaluation:

```bash
python scripts/evaluate_retrieval.py
```

## Architecture (Current)

- **API Layer:** FastAPI endpoints (`/v1/ingest`, `/v1/query`, `/v1/stats`)
- **Index Layer:** in-memory chunk store with bag-of-words vectors
- **Retrieval Layer:** cosine similarity ranking for top-k chunks
- **Answer Layer:** deterministic grounded response with citations
- **Quality Layer:** `pytest` API tests + retrieval benchmark script

## License

MIT License.
