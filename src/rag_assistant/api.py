"""FastAPI service exposing the RAG pipeline."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .graph import ask
from .ingest import chunk_documents, load_documents
from .vectorstore import collection_count, index_documents

app = FastAPI(
    title="RAG Knowledge Assistant",
    version=__version__,
    description="Self-corrective RAG pipeline — LangGraph + hybrid ChromaDB retrieval.",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    grounded: bool
    rewrites: int


class IngestRequest(BaseModel):
    path: str = Field(description="Server-side path to a file or directory to ingest")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "indexed_chunks": collection_count()}


@app.post("/ask", response_model=AskResponse)
def post_ask(req: AskRequest) -> AskResponse:
    if collection_count() == 0:
        raise HTTPException(409, "Knowledge base is empty — ingest documents first.")
    return AskResponse(**ask(req.question))


@app.post("/ingest")
def post_ingest(req: IngestRequest) -> dict:
    path = Path(req.path)
    if not path.exists():
        raise HTTPException(404, f"Path not found: {path}")
    docs = load_documents(path)
    if not docs:
        raise HTTPException(400, "No supported documents found (.pdf, .md, .txt).")
    indexed = index_documents(chunk_documents(docs))
    return {"documents_loaded": len(docs), "chunks_indexed": indexed}
