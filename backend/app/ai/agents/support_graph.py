"""LangGraph workflow for grounded customer support answers."""

import asyncio
import logging
import re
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
from app.ai.langfuse_tracing import get_langfuse_callback_handler
from app.ai.retrieval.answer_cache import (
    get_cached_answer,
    store_approved_answer,
)
from app.ai.usage_tracking import is_transient_provider_error
from app.ai.retrieval.hybrid import (
    RetrievedChunk,
    _knowledge_base_version,
    retrieve_hybrid,
)
from app.ai.retrieval.index_cache import bm25_index_cache
from app.ai.retrieval.reranker import (
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_CANDIDATE_LIMIT,
    DEFAULT_RERANKER_OUTPUT_LIMIT,
    rerank_chunks,
)
from app.ai.usage_tracking import model_usage_capture_active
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

_MEMORY_RECALL_QUESTION = re.compile(
    r"^\s*(?:"
    r"what\s+(?:should|would)\s+you\s+(?:reply|respond|say)\s+when\s+i\s+ask\b"
    r"|what\s+(?:do|did)\s+you\s+remember(?:\s+about\s+me)?\b"
    r"|what\s+did\s+i\s+ask\s+you\s+to\s+remember\b"
    r")",
    re.IGNORECASE,
)
_MEMORY_RECALL_TRIGGER = re.compile(
    r"\bwhen\s+i\s+ask\s+[\"'“‘](?P<trigger>[^\"'”’]+)[\"'”’]",
    re.IGNORECASE,
)
_SAVED_MEMORY_REPLY = re.compile(
    r"\bwhen\s+i\s+ask\s+[\"'“‘](?P<trigger>[^\"'”’]+)[\"'”’]"
    r"\s*[,;:]?\s*(?:then\s+)?(?:reply|respond|answer)\s+exactly\s+"
    r"[\"'“‘](?P<reply>[^\"'”’]+)[\"'”’]",
    re.IGNORECASE,
)


def _normalize_memory_key(value: str) -> str:
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE).casefold()


def _memory_recall_answer(question: str, memories: list[str]) -> str:
    """Answer a customer-owned memory recall without invoking support routing."""
    requested_trigger = _MEMORY_RECALL_TRIGGER.search(question)
    if requested_trigger is not None:
        requested_key = _normalize_memory_key(requested_trigger.group("trigger"))
        for memory in memories:
            saved_reply = _SAVED_MEMORY_REPLY.search(memory)
            if (
                saved_reply is not None
                and _normalize_memory_key(saved_reply.group("trigger"))
                == requested_key
            ):
                return saved_reply.group("reply").strip()
        return "I couldn't find a saved reply for that phrase."

    if not memories:
        return "I don't have a saved memory for you yet."
    return "Here's what I remember: " + memories[0]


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
    knowledge_base_version: str
    answer: GroundedAnswer
    answer_cache_hit: bool
    answer_attempt: int
    critic_feedback: str
    critic_verdict: CriticVerdict
    handoff_summary: str
    needs_handoff: bool
    escalation_reason: str


class RetrievedEvidence(list[RetrievedChunk]):
    """List-compatible retrieval result carrying its corpus fingerprint."""

    def __init__(
        self,
        chunks: list[RetrievedChunk],
        knowledge_base_version: str | None,
    ) -> None:
        super().__init__(chunks)
        self.knowledge_base_version = knowledge_base_version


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
        memories = []
        for item in results:
            if not isinstance(item, dict):
                continue
            text = item.get("memory") or item.get("text")
            if isinstance(text, str) and text.strip():
                memories.append(text.strip())
            if len(memories) == 5:
                break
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

    if _MEMORY_RECALL_QUESTION.match(question):
        return {
            "route": "off_topic",
            "route_reason": "customer_memory_recall",
            "route_handoff_reason": "none",
            "route_handoff_summary": "",
            "response_language": response_language,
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


def _retrieve_hybrid_candidates_sync(question: str) -> RetrievedEvidence:
    """Return the production hybrid candidates before any reranking."""
    with SyncSessionLocal() as session:
        index = bm25_index_cache.get(session)
        chunks = retrieve_hybrid(
            session,
            get_client(),
            index,
            question,
            limit=DEFAULT_RERANKER_CANDIDATE_LIMIT,
            candidate_limit=DEFAULT_RERANKER_CANDIDATE_LIMIT,
        )
        return RetrievedEvidence(chunks, _knowledge_base_version(session))


def _retrieve_evidence_sync(question: str) -> RetrievedEvidence:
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
        return RetrievedEvidence(
            ranked_chunks,
            chunks.knowledge_base_version,
        )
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
    return {
        "chunks": chunks,
        "knowledge_base_version": getattr(
            chunks,
            "knowledge_base_version",
            None,
        ),
    }


def route_after_retrieval(
    state: SupportState,
) -> Literal["lookup_answer_cache", "abstain"]:
    if state.get("chunks"):
        return "lookup_answer_cache"
    return "abstain"


async def lookup_answer_cache(state: SupportState) -> dict:
    """Use a matching approved answer when current evidence still supports it."""
    cache_question = state.get("retrieval_question") or state["question"]
    cached = await asyncio.to_thread(
        get_cached_answer,
        cache_question,
        state.get("chunks", []),
        knowledge_base_version=state.get("knowledge_base_version"),
        response_language=state.get("response_language"),
        customer_context=state.get("customer_context", []),
        conversation_history=state.get("conversation_history", []),
        original_question=state.get("question"),
        model_name=DEFAULT_CHAT_MODEL,
    )
    if cached is None:
        return {"answer_cache_hit": False}

    return {
        "answer": GroundedAnswer(
            content=cached.content,
            citations=cached.citations,
            model_name=cached.model_name,
        ),
        "answer_cache_hit": True,
    }


def route_after_answer_cache(
    state: SupportState,
) -> Literal["cached", "generate_answer"]:
    if state.get("answer_cache_hit"):
        return "cached"
    return "generate_answer"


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
    except Exception as exc:
        if is_transient_provider_error(exc):
            logger.warning(
                "CRITIC_PROVIDER_UNAVAILABLE error=%s",
                type(exc).__name__,
            )
            raise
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


async def store_answer_cache(state: SupportState) -> dict:
    """Cache an answer only after the Critic accepts it."""
    verdict = state.get("critic_verdict")
    cache_question = state.get("retrieval_question") or state["question"]
    await asyncio.to_thread(
        store_approved_answer,
        cache_question,
        state.get("answer"),
        state.get("chunks", []),
        knowledge_base_version=state.get("knowledge_base_version"),
        response_language=state.get("response_language"),
        customer_context=state.get("customer_context", []),
        conversation_history=state.get("conversation_history", []),
        original_question=state.get("question"),
        critic_supported=bool(verdict and verdict.supported),
        needs_handoff=bool(state.get("needs_handoff", False)),
    )
    return {}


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

    if state.get("route_reason") == "customer_memory_recall":
        return {
            "answer": GroundedAnswer(
                content=_memory_recall_answer(
                    state.get("question", ""),
                    state.get("customer_context", []),
                ),
                citations=[],
                model_name="mem0-memory-recall",
            )
        }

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
    builder.add_node("lookup_answer_cache", lookup_answer_cache)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("critique_answer", critique_answer)
    builder.add_node("store_answer_cache", store_answer_cache)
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
            "lookup_answer_cache": "lookup_answer_cache",
            "abstain": "abstain",
        },
    )

    builder.add_conditional_edges(
        "lookup_answer_cache",
        route_after_answer_cache,
        {
            "cached": END,
            "generate_answer": "generate_answer",
        },
    )

    builder.add_edge("generate_answer", "critique_answer")

    builder.add_conditional_edges(
        "critique_answer",
        route_after_critique,
        {
            "accept": "store_answer_cache",
            "retry": "generate_answer",
            "handoff": "prepare_handoff",
        },
    )

    builder.add_edge("store_answer_cache", END)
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
    graph_input = {
        "question": question,
        "customer_id": customer_id,
        "conversation_history": conversation_history or [],
    }
    callback = (
        get_langfuse_callback_handler()
        if model_usage_capture_active()
        else None
    )
    if callback is None:
        result = await _compiled_graph().ainvoke(graph_input)
    else:
        result = await _compiled_graph().ainvoke(
            graph_input,
            config={"callbacks": [callback], "run_name": "support-chat-turn"},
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
