"""Document loading and chunking.

Supported formats: .pdf, .md, .txt. Chunking is recursive character splitting —
simple, predictable, and easy to reason about when debugging retrieval quality.
"""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_settings

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


def load_documents(path: Path) -> list[Document]:
    """Load every supported file under *path* (file or directory)."""
    files = [path] if path.is_file() else sorted(
        p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    docs: list[Document] = []
    for file in files:
        docs.extend(_load_file(file))
    return docs


def _load_file(file: Path) -> list[Document]:
    if file.suffix.lower() == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        return PyPDFLoader(str(file)).load()
    text = file.read_text(encoding="utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": str(file)})]


def chunk_documents(docs: list[Document]) -> list[Document]:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # Stable IDs so re-ingesting the same corpus is idempotent.
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        chunk.metadata["chunk_id"] = f"{source}::{i}"
    return chunks
