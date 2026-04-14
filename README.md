# AI Support Copilot RAG

Production-style backend project for an internal support copilot built with retrieval-augmented generation (RAG) principles.

## Phase

This is the initial scaffold commit. Upcoming commits will add:

- document ingestion and chunking
- retrieval and grounded answer generation
- evaluation scripts and tests
- Docker and CI setup

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
uvicorn copilot_rag.main:app --reload
```

Open: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## License

MIT License.
