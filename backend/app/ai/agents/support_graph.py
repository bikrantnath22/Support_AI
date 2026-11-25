"""LangGraph workflow for grounded customer support answers."""

import asyncio
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.ai.answering import (
    ABSTENTION_MESSAGE,
    DEFAULT_CHAT_MODEL,
    GroundedAnswer,
    generate_grounded_answer,
)
from app.ai.agents.critic_agent import (
    CriticVerdict,
    critique_grounded_answer,
)
from app.ai.agents.retrieval_agent import rewrite_retrieval_question
from app.ai.agents.router import HandoffReason, Route, classify_message
from app.ai.agents.tool_agent import run_ticket_tool_agent
from app.ai.ingestion.vector_store import get_client
from app.ai.retrieval.hybrid import RetrievedChunk, retrieve_hybrid
from app.ai.retrieval.index_cache import bm25_index_cache
from app.ai.retrieval.reranker import (
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_CANDIDATE_LIMIT,
    DEFAULT_RERANKER_OUTPUT_LIMIT,
    rerank_chunks,
)
from app.core.config import settings
from app.db.sync_session import SyncSessionLocal
from app.memory.language_preferences import (
    extract_response_language,
    is_response_language_preference_only,
    preference_acknowledgement,
    resolve_response_language,
)


logger = logging.getLogger(__name__)

CRITIC_HANDOFF_MESSAGE = (
    "I couldn't verify a reliable answer from the support documents. "
    "I've sent this to the support team for help."
)


@dataclass(frozen=True)
class SupportAnswer(GroundedAnswer):
    """Answer plus handoff details for the chat API."""

    route: Route | None = None
    needs_handoff: bool = False
    escalation_reason: str | None = None
    ai_summary: str | None = None


class SupportState(TypedDict, total=False):
    question: str
    customer_id: str
    conversation_history: list[dict[str, str]]
    customer_context: list[str]
    response_language: str
    route: Route
    route_reason: str
    route_handoff_reason: HandoffReason
    route_handoff_summary: str
    retrieval_question: str
    chunks: list[RetrievedChunk]
    answer: GroundedAnswer
    answer_attempt: int
    critic_feedback: str
    critic_verdict: CriticVerdict
    handoff_summary: str
    needs_handoff: bool
    escalation_reason: str


def _load_customer_memory_sync(state: SupportState) -> dict:
    """Recall optional memories for the authenticated customer."""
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
        logger.exception("Customer memory search failed")
        return {"customer_context": []}


async def load_customer_memory(state: SupportState) -> dict:
    """Run synchronous Mem0 access outside the async event loop."""
    return await asyncio.to_thread(_load_customer_memory_sync, state)


async def route_message(state: SupportState) -> dict:
    """Classify the customer's message with the Router agent."""
    question = state["question"]
    conversation_history = state.get("conversation_history", [])
    response_language = resolve_response_language(
        question,
        conversation_history,
        state.get("customer_context", []),
    )

    if is_response_language_preference_only(question):
        return {
            "route": "off_topic",
            "route_reason": "response_language_preference",
            "route_handoff_reason": "none",
            "route_handoff_summary": "",
            "response_language": extract_response_language(question),
        }

    decision = await asyncio.to_thread(
        classify_message,
        question,
        conversation_history=conversation_history,
    )
    return {
        "route": decision.route,
        "route_reason": decision.reason,
        "route_handoff_reason": decision.handoff_reason,
        "route_handoff_summary": decision.handoff_summary,
        "response_language": response_language,
    }


def route_after_router(
    state: SupportState,
) -> Literal["rewrite_question", "tool_agent", "handle_non_kb"]:
    """Choose the workflow branch from the Router classification."""
    if state.get("route") == "knowledge_base":
        return "rewrite_question"
    if state.get("route") == "account_tool":
        return "tool_agent"
    return "handle_non_kb"


async def rewrite_question(state: SupportState) -> dict:
    """Resolve follow-up references before knowledge-base retrieval."""
    rewritten = await asyncio.to_thread(
        rewrite_retrieval_question,
        state["question"],
        conversation_history=state.get("conversation_history", []),
    )
    return {"retrieval_question": rewritten}


def _retrieve_hybrid_candidates_sync(question: str) -> list[RetrievedChunk]:
    """Return the production hybrid candidates before any reranking."""
    with SyncSessionLocal() as session:
        index = bm25_index_cache.get(session)
        return retrieve_hybrid(
            session,
            get_client(),
            index,
            question,
            limit=DEFAULT_RERANKER_CANDIDATE_LIMIT,
            candidate_limit=DEFAULT_RERANKER_CANDIDATE_LIMIT,
        )


def _retrieve_evidence_sync(question: str) -> list[RetrievedChunk]:
    chunks = _retrieve_hybrid_candidates_sync(question)
    if not settings.RETRIEVAL_RERANKER_ENABLED or not chunks:
        return chunks

    model_name = settings.RETRIEVAL_RERANKER_MODEL
    try:
        logger.info(
            "RETRIEVAL_CROSS_ENCODER_STARTED model=%s candidates=%d",
            model_name,
            len(chunks),
        )
        ranked_chunks = rerank_chunks(
            question,
            chunks,
            model_name=model_name,
            limit=DEFAULT_RERANKER_OUTPUT_LIMIT,
            batch_size=DEFAULT_RERANKER_BATCH_SIZE,
        )
        logger.info(
            "RETRIEVAL_CROSS_ENCODER_COMPLETED model=%s returned=%d",
            model_name,
            len(ranked_chunks),
        )
        return ranked_chunks
    except Exception:
        logger.exception(
            "RETRIEVAL_CROSS_ENCODER_FAILED using hybrid order model=%s",
            model_name,
        )
        return chunks


async def retrieve_evidence(state: SupportState) -> dict:
    """Run synchronous hybrid search outside the async event loop."""
    search_question = state.get("retrieval_question") or state["question"]
    chunks = await asyncio.to_thread(_retrieve_evidence_sync, search_question)
    return {"chunks": chunks}


def route_after_retrieval(
    state: SupportState,
) -> Literal["generate_answer", "abstain"]:
    if state.get("chunks"):
        return "generate_answer"
    return "abstain"


async def generate_answer(state: SupportState) -> dict:
    """Generate or revise an answer using the same retrieved evidence."""
    attempt = state.get("answer_attempt", 0) + 1
    answer = await asyncio.to_thread(
        generate_grounded_answer,
        state["question"],
        state.get("chunks", []),
        customer_context=state.get("customer_context", []),
        conversation_history=state.get("conversation_history", []),
        critic_feedback=state.get("critic_feedback"),
        response_language=state.get("response_language"),
    )
    return {
        "answer": answer,
        "answer_attempt": attempt,
    }


async def critique_answer(state: SupportState) -> dict:
    """Check the draft against its evidence; fail closed if Critic is unavailable."""
    answer = state.get("answer")
    if answer is None:
        raise RuntimeError("Critic received no draft answer.")

    attempt = state.get("answer_attempt", 0)
    logger.warning("CRITIC_REVIEW_STARTED attempt=%d", attempt)

    try:
        verdict = await asyncio.to_thread(
            critique_grounded_answer,
            state["question"],
            answer,
            state.get("chunks", []),
        )
    except Exception:
        logger.exception("Critic failed; treating the answer as unsupported.")
        verdict = CriticVerdict(
            supported=False,
            feedback=(
                "The Critic could not verify the draft. Revise it using only "
                "the supplied sources and include valid citations."
            ),
            handoff_summary=(
                "The assistant could not verify an answer against the support "
                "documents, so human review is needed."
            ),
        )

    logger.warning(
        "CRITIC_REVIEW_COMPLETED attempt=%d supported=%s",
        attempt,
        verdict.supported,
    )
    return {
        "critic_verdict": verdict,
        "critic_feedback": verdict.feedback,
        "handoff_summary": verdict.handoff_summary,
    }


def route_after_critique(
    state: SupportState,
) -> Literal["accept", "retry", "handoff"]:
    """Accept supported answers, retry once, then hand off."""
    verdict = state.get("critic_verdict")
    if verdict is None:
        return "handoff"
    if verdict.supported:
        return "accept"
    if state.get("answer_attempt", 0) < 2:
        return "retry"
    return "handoff"


def prepare_handoff(state: SupportState) -> dict:
    """Discard an unsupported draft and return a deterministic handoff result."""
    summary = state.get("handoff_summary", "").strip()
    if not summary:
        summary = (
            "The assistant could not verify an answer against the support "
            "documents, so human review is needed."
        )

    return {
        "answer": GroundedAnswer(
            content=CRITIC_HANDOFF_MESSAGE,
            citations=[],
            model_name="deterministic-critic-handoff",
        ),
        "needs_handoff": True,
        "escalation_reason": "critic_rejected",
        "handoff_summary": summary[:2000],
    }


async def run_tool_agent(state: SupportState) -> dict:
    """Run ticket tools using the authenticated customer ID from chat."""
    answer = await run_ticket_tool_agent(
        state["question"],
        state["customer_id"],
        conversation_history=state.get("conversation_history", []),
    )
    return {"answer": answer}


def abstain(state: SupportState) -> dict:
    return {
        "answer": GroundedAnswer(
            content=ABSTENTION_MESSAGE,
            citations=[],
            model_name=DEFAULT_CHAT_MODEL,
        )
    }


def handle_non_kb_route(state: SupportState) -> dict:
    """Respond safely and flag routes that require a human handoff."""
    route = state.get("route")

    if route in {"human", "sensitive"}:
        if route == "sensitive":
            escalation_reason = "sensitive_topic"
            content = (
                "I've sent this sensitive request to the support team "
                "for human review."
            )
            fallback_summary = (
                "The customer raised a sensitive matter requiring human review. "
                "Review the conversation for context."
            )
        elif state.get("route_reason") == "router_unavailable":
            escalation_reason = "tool_failure"
            content = (
                "The assistant couldn't route this request, so I've sent it "
                "to the support team for help."
            )
            fallback_summary = (
                "The message router was unavailable; human review is needed."
            )
        elif state.get("route_handoff_reason") == "user_requested":
            escalation_reason = "user_requested"
            content = (
                "I've sent your request to the support team for a human response."
            )
            fallback_summary = (
                "The customer requested a human support representative. "
                "Review the conversation for context."
            )
        else:
            escalation_reason = "unsupported_action"
            content = (
                "I can't complete this request with the available support tools, "
                "so I've sent it to the support team."
            )
            fallback_summary = (
                "The customer requested an action that is not supported by the "
                "available ticket tools. Review the request and assist."
            )

        summary = (
            state.get("route_handoff_summary", "").strip()
            or fallback_summary
        )[:1000]

        return {
            "answer": GroundedAnswer(
                content=content,
                citations=[],
                model_name="deterministic-router-handoff",
            ),
            "needs_handoff": True,
            "escalation_reason": escalation_reason,
            "handoff_summary": summary,
        }

    if state.get("route_reason") == "response_language_preference":
        language = state.get("response_language") or "English"
        return {
            "answer": GroundedAnswer(
                content=preference_acknowledgement(language),
                citations=[],
                model_name="deterministic-language-preference",
            )
        }

    return {
        "answer": GroundedAnswer(
            content=(
                "I can help with questions about the supported service, "
                "its policies, and support options."
            ),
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
    builder.add_node("critique_answer", critique_answer)
    builder.add_node("prepare_handoff", prepare_handoff)
    builder.add_node("tool_agent", run_tool_agent)
    builder.add_node("abstain", abstain)
    builder.add_node("handle_non_kb_route", handle_non_kb_route)

    builder.add_edge(START, "load_customer_memory")
    builder.add_edge("load_customer_memory", "route_message")

    builder.add_conditional_edges(
        "route_message",
        route_after_router,
        {
            "rewrite_question": "rewrite_question",
            "tool_agent": "tool_agent",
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

    builder.add_edge("generate_answer", "critique_answer")

    builder.add_conditional_edges(
        "critique_answer",
        route_after_critique,
        {
            "accept": END,
            "retry": "generate_answer",
            "handoff": "prepare_handoff",
        },
    )

    builder.add_edge("prepare_handoff", END)
    builder.add_edge("tool_agent", END)
    builder.add_edge("abstain", END)
    builder.add_edge("handle_non_kb_route", END)

    return builder.compile()


async def run_support_graph(
    question: str,
    customer_id: str,
    conversation_history: list[dict[str, str]] | None = None,
) -> SupportAnswer:
    """Run the support workflow asynchronously."""
    result = await _compiled_graph().ainvoke(
        {
            "question": question,
            "customer_id": customer_id,
            "conversation_history": conversation_history or [],
        }
    )

    answer = result.get("answer")
    if not isinstance(answer, GroundedAnswer):
        raise RuntimeError("Support graph completed without producing an answer.")

    return SupportAnswer(
        content=answer.content,
        citations=answer.citations,
        model_name=answer.model_name,
        route=result.get("route"),
        needs_handoff=bool(result.get("needs_handoff", False)),
        escalation_reason=result.get("escalation_reason"),
        ai_summary=result.get("handoff_summary"),
    )
