"""Graph routing tests with a fake LLM — verifies the state machine logic
without any provider key."""

from langchain_core.documents import Document

from rag_assistant.graph import (
    RagState,
    _route_after_check,
    _route_after_grading,
    fallback_node,
)


def _state(**kwargs) -> RagState:
    base: RagState = {
        "question": "q",
        "original_question": "q",
        "documents": [],
        "rewrites": 0,
    }
    base.update(kwargs)  # type: ignore[typeddict-item]
    return base


def test_grading_routes_to_generate_when_docs_survive():
    state = _state(documents=[Document(page_content="relevant", metadata={})])
    assert _route_after_grading(state) == "generate"


def test_grading_routes_to_rewrite_when_no_docs_and_budget_left():
    assert _route_after_grading(_state(documents=[], rewrites=0)) == "rewrite_query"


def test_grading_routes_to_fallback_when_budget_exhausted():
    assert _route_after_grading(_state(documents=[], rewrites=99)) == "fallback"


def test_check_routes_to_end_when_grounded():
    assert _route_after_check(_state(grounded=True)) == "end"


def test_check_retries_on_hallucination_then_falls_back():
    assert _route_after_check(_state(grounded=False, rewrites=0)) == "rewrite_query"
    assert _route_after_check(_state(grounded=False, rewrites=99)) == "fallback"


def test_fallback_is_honest_and_grounded():
    result = fallback_node(_state())
    assert "could not find" in result["answer"].lower()
    assert result["grounded"] is True
