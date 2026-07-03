"""The RAG state machine.

    retrieve ──► grade_documents ──► generate ──► check_groundedness ──► END
        ▲              │ (none relevant)              │ (hallucination)
        │              ▼                              │
        └──── rewrite_query ◄─────────────────────────┘
                       │ (rewrite budget exhausted)
                       ▼
                   fallback ──► END

Every decision the pipeline makes is an explicit node — easy to trace,
easy to test, easy to explain in a design review.
"""

from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .config import get_settings
from .llm import get_chat_model


class RagState(TypedDict, total=False):
    question: str
    original_question: str
    documents: list[Document]
    answer: str
    rewrites: int
    grounded: bool


class _Verdict(BaseModel):
    """Structured output for yes/no LLM judgments."""

    verdict: Literal["yes", "no"] = Field(description="'yes' or 'no'")


_GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict relevance grader. Given a user question and a document chunk, "
     "answer 'yes' only if the chunk contains information useful to answer the question."),
    ("human", "Question: {question}\n\nChunk:\n{chunk}"),
])

_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a knowledge assistant. Answer the question using ONLY the provided context. "
     "Cite the source file of each fact in brackets, e.g. [manual.pdf]. "
     "If the context is insufficient, say exactly what is missing instead of guessing."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

_GROUNDED_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a groundedness checker. Answer 'yes' if every factual claim in the answer "
     "is supported by the context, 'no' otherwise."),
    ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
])

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the question to maximise retrieval recall in a document search engine: "
     "expand acronyms, add synonyms, keep it a single question."),
    ("human", "{question}"),
])


def _format_context(docs: list[Document]) -> str:
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        parts.append(f"--- source: {source} ---\n{doc.page_content}")
    return "\n\n".join(parts)


# ── Nodes ──────────────────────────────────────────────────────────────────

def retrieve_node(state: RagState) -> RagState:
    from .retriever import retrieve  # lazy: keeps unit tests free of chromadb

    return {"documents": retrieve(state["question"])}


def make_grade_node(llm: BaseChatModel):
    grader = _GRADE_PROMPT | llm.with_structured_output(_Verdict)

    def grade_documents(state: RagState) -> RagState:
        kept = [
            doc for doc in state["documents"]
            if grader.invoke({"question": state["question"], "chunk": doc.page_content}).verdict
            == "yes"
        ]
        return {"documents": kept}

    return grade_documents


def make_generate_node(llm: BaseChatModel):
    chain = _ANSWER_PROMPT | llm

    def generate(state: RagState) -> RagState:
        context = _format_context(state["documents"])
        answer = chain.invoke({"context": context, "question": state["question"]})
        return {"answer": answer.content}

    return generate


def make_groundedness_node(llm: BaseChatModel):
    checker = _GROUNDED_PROMPT | llm.with_structured_output(_Verdict)

    def check_groundedness(state: RagState) -> RagState:
        context = _format_context(state["documents"])
        verdict = checker.invoke({"context": context, "answer": state["answer"]})
        return {"grounded": verdict.verdict == "yes"}

    return check_groundedness


def make_rewrite_node(llm: BaseChatModel):
    chain = _REWRITE_PROMPT | llm

    def rewrite_query(state: RagState) -> RagState:
        rewritten = chain.invoke({"question": state["original_question"]})
        return {"question": rewritten.content, "rewrites": state.get("rewrites", 0) + 1}

    return rewrite_query


def fallback_node(state: RagState) -> RagState:
    return {
        "answer": (
            "I could not find enough information in the knowledge base to answer this "
            "reliably. Try rephrasing, or check whether the relevant documents are ingested."
        ),
        "grounded": True,
    }


# ── Edges ──────────────────────────────────────────────────────────────────

def _route_after_grading(state: RagState) -> str:
    if state["documents"]:
        return "generate"
    if state.get("rewrites", 0) < get_settings().max_query_rewrites:
        return "rewrite_query"
    return "fallback"


def _route_after_check(state: RagState) -> str:
    if state.get("grounded"):
        return "end"
    if state.get("rewrites", 0) < get_settings().max_query_rewrites:
        return "rewrite_query"
    return "fallback"


# ── Assembly ───────────────────────────────────────────────────────────────

def build_graph(llm: BaseChatModel | None = None):
    from langgraph.graph import END, StateGraph

    llm = llm or get_chat_model()
    graph = StateGraph(RagState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", make_grade_node(llm))
    graph.add_node("generate", make_generate_node(llm))
    graph.add_node("check_groundedness", make_groundedness_node(llm))
    graph.add_node("rewrite_query", make_rewrite_node(llm))
    graph.add_node("fallback", fallback_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges("grade_documents", _route_after_grading, {
        "generate": "generate",
        "rewrite_query": "rewrite_query",
        "fallback": "fallback",
    })
    graph.add_edge("generate", "check_groundedness")
    graph.add_conditional_edges("check_groundedness", _route_after_check, {
        "end": END,
        "rewrite_query": "rewrite_query",
        "fallback": "fallback",
    })
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("fallback", END)

    return graph.compile()


def ask(question: str, llm: BaseChatModel | None = None) -> dict:
    """Run the full pipeline. Returns answer + sources + diagnostics."""
    from .tracing import get_callbacks

    app = build_graph(llm)
    state: RagState = {"question": question, "original_question": question, "rewrites": 0}
    result = app.invoke(state, config={"callbacks": get_callbacks()})
    return {
        "answer": result.get("answer", ""),
        "sources": sorted({
            d.metadata.get("source", "unknown") for d in result.get("documents", [])
        }),
        "rewrites": result.get("rewrites", 0),
        "grounded": result.get("grounded", False),
    }
