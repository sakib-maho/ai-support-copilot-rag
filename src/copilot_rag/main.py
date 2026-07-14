"""FastAPI app entrypoint for AI Support Copilot RAG."""

from pathlib import Path

from fastapi import FastAPI

from .models import IngestRequest, IngestResponse, QueryRequest, QueryResponse, SupportDocument
from .persist import bootstrap_store, load_documents, save_documents
from .rag import InMemoryRagStore, build_grounded_answer

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "documents.json"

app = FastAPI(
    title="AI Support Copilot RAG",
    version="0.2.0",
    description="Support-focused RAG API with BM25 retrieval, citations, and JSON persistence.",
)

rag_store = InMemoryRagStore()
bootstrap_store(rag_store, DATA_PATH)


@app.get("/", tags=["meta"])
def read_root() -> dict[str, str]:
    return {"service": "ai-support-copilot-rag", "status": "ok"}


@app.get("/health", tags=["meta"])
def health_check() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/v1/ingest", response_model=IngestResponse, tags=["rag"])
def ingest_documents(payload: IngestRequest) -> IngestResponse:
    rag_store.ingest(
        documents=payload.documents,
        chunk_size=payload.chunk_size,
        overlap=payload.overlap,
    )
    existing = {doc.doc_id: doc for doc in load_documents(DATA_PATH)}
    for doc in payload.documents:
        existing[doc.doc_id] = SupportDocument(
            doc_id=doc.doc_id, title=doc.title, content=doc.content
        )
    save_documents(DATA_PATH, list(existing.values()))
    stats = rag_store.stats()
    return IngestResponse(
        documents_indexed=stats["documents_indexed"],
        chunks_indexed=stats["chunks_indexed"],
    )


@app.post("/v1/query", response_model=QueryResponse, tags=["rag"])
def query_support(payload: QueryRequest) -> QueryResponse:
    citations = rag_store.query(question=payload.query, top_k=payload.top_k)
    answer = build_grounded_answer(question=payload.query, citations=citations)
    return QueryResponse(answer=answer, citations=citations)


@app.get("/v1/stats", tags=["meta"])
def index_stats() -> dict[str, int]:
    return rag_store.stats()
