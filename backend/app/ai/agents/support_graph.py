"""LangGraph workflow for grounded customer support answers."""

import logging
from functools import lru_cache
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.ai.answering import (
    ABSTENTION_MESSAGE,
    DEFAULT_CHAT_MODEL,
    GroundedAnswer,
    generate_grounded_answer,
)
from app.ai.agents.retrieval_agent import rewrite_retrieval_question
from app.ai.agents.router import Route, classify_message
from app.ai.ingestion.vector_store import get_client
from app.ai.retrieval.hybrid import RetrievedChunk, retrieve_hybrid
from app.ai.retrieval.index_cache import bm25_index_cache
from app.db.sync_session import SyncSessionLocal


logger = logging.getLogger(__name__)


class SupportState(TypedDict, total=False):
    question: str
    customer_id: str
    conversation_history: list[dict[str, str]]
    customer_context: list[str]
    route: Route
    route_reason: str
    retrieval_question: str
    chunks: list[RetrievedChunk]
    answer: GroundedAnswer


def load_customer_memory(state: SupportState) -> dict:
    """Recall optional customer memories before routing the message."""
    try:
        from app.memory.client import get_memory

        response = get_memory().search(
            state["question"],
            filters={"user_id": state["customer_id"]},
            top_k=5,
            threshold=0.0,
        )
        results = response.get("results", []) if isinstance(response, dict) else []
        memories = [
            item["memory"].strip()
            for item in results
            if isinstance(item, dict)
            and isinstance(item.get("memory"), str)
            and item["memory"].strip()
        ][:5]

        return {"customer_context": memories}
    except Exception:
        # Memory is optional; a Mem0 failure must not stop support chat.
        logger.exception("Customer memory search failed")
        return {"customer_context": []}


def route_message(state: SupportState) -> dict:
    """Classify the customer's message with the Router agent."""
    decision = classify_message(
        state["question"],
        conversation_history=state.get("conversation_history", []),
    )
    return {
        "route": decision.route,
        "route_reason": decision.reason,
    }


def route_after_router(
    state: SupportState,
) -> Literal["rewrite_question", "handle_non_kb"]:
    """Choose the next node based on the Router's classification."""
    if state.get("route") == "knowledge_base":
        return "rewrite_question"
    return "handle_non_kb"


def rewrite_question(state: SupportState) -> dict:
    """Resolve follow-up references before searching the knowledge base."""
    rewritten = rewrite_retrieval_question(
        state["question"],
        conversation_history=state.get("conversation_history", []),
    )
    return {"retrieval_question": rewritten}


def retrieve_evidence(state: SupportState) -> dict:
    """Retrieve evidence using the cached vector + BM25 hybrid search."""
    search_question = (
        state.get("retrieval_question") or state["question"]
    )

    with SyncSessionLocal() as session:
        index = bm25_index_cache.get(session)
        chunks = retrieve_hybrid(
            session,
            get_client(),
            index,
            search_question,
            limit=10,
            candidate_limit=10,
        )

    return {"chunks": chunks}


def route_after_retrieval(
    state: SupportState,
) -> Literal["generate_answer", "abstain"]:
    """Answer only when retrieval found evidence."""
    if state.get("chunks"):
        return "generate_answer"
    return "abstain"


def generate_answer(state: SupportState) -> dict:
    """Answer the original question using retrieved evidence and memory."""
    answer = generate_grounded_answer(
        state["question"],
        state.get("chunks", []),
        customer_context=state.get("customer_context", []),
        conversation_history=state.get("conversation_history", []),
    )
    return {"answer": answer}


def abstain(state: SupportState) -> dict:
    """Return the safe response when retrieval found no evidence."""
    return {
        "answer": GroundedAnswer(
            content=ABSTENTION_MESSAGE,
            citations=[],
            model_name=DEFAULT_CHAT_MODEL,
        )
    }


def handle_non_kb_route(state: SupportState) -> dict:
    """Respond safely while tool and handoff agents are still being built."""
    route = state.get("route")

    if route == "account_tool":
        content = (
            "I can’t access account-specific records in this chat yet. "
            "Please contact the support team for help with that request."
        )
    elif route in {"human", "sensitive"}:
        content = "Please contact the support team for help with this request."
    else:
        content = (
            "I can help with questions about the supported service, "
            "its policies, and support options."
        )

    return {
        "answer": GroundedAnswer(
            content=content,
            citations=[],
            model_name="deterministic-router",
        )
    }


@lru_cache(maxsize=1)
def _compiled_graph():
    """Compile the workflow once per application process."""
    builder = StateGraph(SupportState)

    builder.add_node("load_customer_memory", load_customer_memory)
    builder.add_node("route_message", route_message)
    builder.add_node("rewrite_question", rewrite_question)
    builder.add_node("retrieve_evidence", retrieve_evidence)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("abstain", abstain)
    builder.add_node("handle_non_kb_route", handle_non_kb_route)

    builder.add_edge(START, "load_customer_memory")
    builder.add_edge("load_customer_memory", "route_message")

    builder.add_conditional_edges(
        "route_message",
        route_after_router,
        {
            "rewrite_question": "rewrite_question",
            "handle_non_kb": "handle_non_kb_route",
        },
    )

    builder.add_edge("rewrite_question", "retrieve_evidence")

    builder.add_conditional_edges(
        "retrieve_evidence",
        route_after_retrieval,
        {
            "generate_answer": "generate_answer",
            "abstain": "abstain",
        },
    )

    builder.add_edge("generate_answer", END)
    builder.add_edge("abstain", END)
    builder.add_edge("handle_non_kb_route", END)

    return builder.compile()


def run_support_graph(
    question: str,
    customer_id: str,
    conversation_history: list[dict[str, str]] | None = None,
) -> GroundedAnswer:
    """Run the support workflow and return its answer."""
    result = _compiled_graph().invoke(
        {
            "question": question,
            "customer_id": customer_id,
            "conversation_history": conversation_history or [],
        }
    )

    answer = result.get("answer")
    if not isinstance(answer, GroundedAnswer):
        raise RuntimeError("Support graph completed without producing an answer.")

    return answer