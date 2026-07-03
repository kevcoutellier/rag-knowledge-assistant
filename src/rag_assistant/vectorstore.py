"""ChromaDB persistence layer."""

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .config import get_settings
from .llm import get_embeddings


def get_vectorstore() -> Chroma:
    s = get_settings()
    return Chroma(
        collection_name=s.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=s.chroma_persist_dir,
    )


def index_documents(chunks: list[Document]) -> int:
    """Upsert chunks into the collection. Returns the number indexed."""
    if not chunks:
        return 0
    store = get_vectorstore()
    ids = [c.metadata["chunk_id"] for c in chunks]
    store.add_documents(chunks, ids=ids)
    return len(chunks)


def collection_count() -> int:
    return get_vectorstore()._collection.count()
