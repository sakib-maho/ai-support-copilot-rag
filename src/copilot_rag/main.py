"""FastAPI app entrypoint for AI Support Copilot RAG."""

from fastapi import FastAPI

app = FastAPI(
    title="AI Support Copilot RAG",
    version="0.1.0",
    description="Backend API scaffold for a support-focused RAG copilot.",
)


@app.get("/", tags=["meta"])
def read_root() -> dict[str, str]:
    return {"service": "ai-support-copilot-rag", "status": "ok"}


@app.get("/health", tags=["meta"])
def health_check() -> dict[str, str]:
    return {"status": "healthy"}
