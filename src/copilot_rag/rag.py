"""In-memory RAG index with lexical retrieval."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import sqrt
import re

from .models import Citation, SupportDocument

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


@dataclass(slots=True)
class IndexedChunk:
    doc_id: str
    title: str
    chunk_id: str
    text: str
    vector: Counter[str]
    norm: float


class InMemoryRagStore:
    """Simple RAG store using bag-of-words cosine similarity."""

    def __init__(self) -> None:
        self._chunks: list[IndexedChunk] = []
        self._doc_count = 0

    def ingest(self, documents: list[SupportDocument], chunk_size: int, overlap: int) -> int:
        if overlap >= chunk_size:
            overlap = max(0, chunk_size // 4)

        new_chunks: list[IndexedChunk] = []
        for document in documents:
            words = document.content.split()
            start = 0
            chunk_no = 1
            while start < len(words):
                end = min(len(words), start + chunk_size)
                chunk_words = words[start:end]
                chunk_text = " ".join(chunk_words).strip()
                if chunk_text:
                    vector = Counter(tokenize(chunk_text))
                    norm = sqrt(sum(value * value for value in vector.values())) or 1.0
                    chunk = IndexedChunk(
                        doc_id=document.doc_id,
                        title=document.title,
                        chunk_id=f"{document.doc_id}-{chunk_no}",
                        text=chunk_text,
                        vector=vector,
                        norm=norm,
                    )
                    new_chunks.append(chunk)
                chunk_no += 1
                if end == len(words):
                    break
                start = max(end - overlap, start + 1)

        self._chunks.extend(new_chunks)
        self._doc_count += len(documents)
        return len(new_chunks)

    def _bm25_score(self, query_tokens: list[str], chunk: IndexedChunk, avgdl: float) -> float:
        """Okapi BM25-inspired lexical score (k1=1.5, b=0.75)."""
        from math import log

        k1 = 1.5
        b = 0.75
        dl = sum(chunk.vector.values()) or 1.0
        score = 0.0
        doc_count = max(1, len(self._chunks))
        for token in set(query_tokens):
            df = sum(1 for item in self._chunks if item.vector.get(token, 0) > 0) or 1
            idf = log(1 + (doc_count - df + 0.5) / (df + 0.5))
            tf = chunk.vector.get(token, 0)
            denom = tf + k1 * (1 - b + b * dl / avgdl)
            score += idf * ((tf * (k1 + 1)) / (denom or 1.0))
        return score

    def query(self, question: str, top_k: int) -> list[Citation]:
        query_tokens = tokenize(question)
        if not query_tokens or not self._chunks:
            return []

        avgdl = sum(sum(chunk.vector.values()) for chunk in self._chunks) / len(self._chunks)
        scored: list[tuple[float, IndexedChunk]] = []

        for chunk in self._chunks:
            bm25 = self._bm25_score(query_tokens, chunk, avgdl=avgdl)
            q_vec = Counter(query_tokens)
            q_norm = sqrt(sum(value * value for value in q_vec.values())) or 1.0
            dot = sum(value * chunk.vector.get(token, 0) for token, value in q_vec.items())
            cosine = dot / (q_norm * chunk.norm)
            score = bm25 + 0.15 * cosine
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[:top_k]

        citations: list[Citation] = []
        for score, chunk in top:
            snippet = chunk.text[:220]
            if len(chunk.text) > 220:
                snippet += "..."
            citations.append(
                Citation(
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    chunk_id=chunk.chunk_id,
                    score=round(score, 4),
                    snippet=snippet,
                )
            )
        return citations

    def stats(self) -> dict[str, int]:
        return {"documents_indexed": self._doc_count, "chunks_indexed": len(self._chunks)}

    def clear(self) -> None:
        """Clear indexed documents and chunks."""
        self._chunks.clear()
        self._doc_count = 0


def build_grounded_answer(question: str, citations: list[Citation]) -> str:
    """Compose a deterministic grounded answer from retrieved chunks."""
    if not citations:
        return (
            "I could not find relevant support content for that question yet. "
            "Please ingest more documentation or rephrase your question."
        )

    lead = f"Based on the indexed support docs, here is the best response to: '{question}'."
    bullets = "\n".join(
        f"- ({citation.chunk_id}) {citation.snippet}" for citation in citations
    )
    return f"{lead}\n\nKey supporting excerpts:\n{bullets}"
