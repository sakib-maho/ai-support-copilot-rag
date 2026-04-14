# AI Support Copilot RAG

Production-style backend project for an internal support copilot built with retrieval-augmented generation (RAG) principles.

## Phase

Current capabilities:

- document ingestion with configurable chunking
- lexical retrieval across indexed support chunks
- grounded answer response with chunk citations
- API stats endpoint for indexed document/chunk counts

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
uvicorn copilot_rag.main:app --reload
```

Open: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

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

## License

MIT License.
