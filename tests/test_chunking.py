"""Chunking unit tests — no API key required."""

from pathlib import Path

from langchain_core.documents import Document

from rag_assistant.ingest import SUPPORTED_SUFFIXES, chunk_documents, load_documents


def test_supported_suffixes():
    assert {".pdf", ".md", ".txt"} == SUPPORTED_SUFFIXES


def test_load_documents_from_directory(tmp_path: Path):
    (tmp_path / "a.md").write_text("# Title\n\nSome content here.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Plain text content.", encoding="utf-8")
    (tmp_path / "ignored.docx").write_text("nope", encoding="utf-8")

    docs = load_documents(tmp_path)

    assert len(docs) == 2
    sources = {d.metadata["source"] for d in docs}
    assert any("a.md" in s for s in sources)
    assert not any("ignored" in s for s in sources)


def test_chunk_ids_are_stable_and_unique():
    docs = [Document(page_content="word " * 1000, metadata={"source": "big.txt"})]

    chunks_first = chunk_documents(docs)
    chunks_second = chunk_documents(docs)

    ids_first = [c.metadata["chunk_id"] for c in chunks_first]
    assert len(chunks_first) > 1, "1000 words must produce multiple chunks"
    assert len(set(ids_first)) == len(ids_first), "chunk ids must be unique"
    assert ids_first == [c.metadata["chunk_id"] for c in chunks_second], "ids must be stable"


def test_chunk_respects_size(monkeypatch):
    docs = [Document(page_content="sentence. " * 500, metadata={"source": "s.txt"})]
    chunks = chunk_documents(docs)
    from rag_assistant.config import get_settings

    max_len = get_settings().chunk_size
    assert all(len(c.page_content) <= max_len + 50 for c in chunks)
