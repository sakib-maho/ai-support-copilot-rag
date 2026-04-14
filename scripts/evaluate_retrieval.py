"""Simple retrieval evaluation script for the support RAG index."""

from __future__ import annotations

import json
from pathlib import Path

from copilot_rag.models import SupportDocument
from copilot_rag.rag import InMemoryRagStore


def load_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    docs_path = root / "data" / "support_docs.json"
    eval_path = root / "data" / "eval_questions.json"

    docs = [SupportDocument(**item) for item in load_json(docs_path)]
    eval_rows = load_json(eval_path)

    store = InMemoryRagStore()
    store.ingest(documents=docs, chunk_size=120, overlap=20)

    hits = 0
    for row in eval_rows:
        question = row["question"]
        expected = row["expected_doc_id"]
        citations = store.query(question=question, top_k=1)
        predicted = citations[0].doc_id if citations else "none"
        is_hit = predicted == expected
        hits += 1 if is_hit else 0
        status = "hit" if is_hit else "miss"
        print(f"[{status}] expected={expected} predicted={predicted} question={question}")

    total = len(eval_rows)
    score = hits / total if total else 0.0
    print(f"\nTop-1 retrieval accuracy: {hits}/{total} = {score:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
