"""Optional JSON persistence for the in-memory RAG store."""

from __future__ import annotations

import json
from pathlib import Path

from .models import SupportDocument
from .rag import InMemoryRagStore


def save_documents(path: Path, documents: list[SupportDocument]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [doc.model_dump() for doc in documents]
    path.write_text(json.dumps(payload, indent=2))


def load_documents(path: Path) -> list[SupportDocument]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text())
    return [SupportDocument.model_validate(item) for item in raw]


def bootstrap_store(store: InMemoryRagStore, path: Path, chunk_size: int = 80, overlap: int = 20) -> int:
    docs = load_documents(path)
    if not docs:
        return 0
    return store.ingest(docs, chunk_size=chunk_size, overlap=overlap)
