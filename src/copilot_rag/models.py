"""Request and response models for the Copilot RAG API."""

from pydantic import BaseModel, Field


class SupportDocument(BaseModel):
    """Single source document to ingest into the RAG index."""

    doc_id: str = Field(..., description="Unique document identifier.")
    title: str = Field(..., description="Human-readable document title.")
    content: str = Field(..., min_length=1, description="Document body text.")


class IngestRequest(BaseModel):
    """Batch ingestion request."""

    documents: list[SupportDocument] = Field(..., min_length=1)
    chunk_size: int = Field(120, ge=40, le=400)
    overlap: int = Field(20, ge=0, le=120)


class IngestResponse(BaseModel):
    """Ingestion result metadata."""

    documents_indexed: int
    chunks_indexed: int


class QueryRequest(BaseModel):
    """User question request."""

    query: str = Field(..., min_length=2)
    top_k: int = Field(3, ge=1, le=8)


class Citation(BaseModel):
    """Grounding metadata for answer snippets."""

    doc_id: str
    title: str
    chunk_id: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    """Grounded answer with supporting citations."""

    answer: str
    citations: list[Citation]
