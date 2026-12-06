"""Evaluate full SupportAI graph turns with selectable retrieval and safe tools."""

import argparse
import asyncio
import hashlib
import json
import re
import subprocess
import unicodedata
import uuid
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable
from unittest.mock import patch

from app.ai.agents import support_graph
from app.ai.answering import GroundedAnswer
from app.ai.retrieval.hybrid import RetrievedChunk
from app.evaluation.run_agent_harness import (
    TokenUsageRecorder,
    aggregate_usage_calls,
    build_chunks,
    capture_provider_usage,
    latency_summary,
    load_pricing,
)


_CAPTURED_AGENTS = (
    "router",
    "retrieval_rewrite",
    "grounded_answer",
    "critic",
)
_REFERENCE = re.compile(r"\[(S\d+)\]")
_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign
    }
)


def load_cases(path: Path) -> list[dict[str, Any]]:
    """Load end-to-end graph cases from JSONL."""
    if not path.is_file():
        raise FileNotFoundError(f"Case file not found: {path}")

    cases: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON on line {line_number}: {exc}"
            ) from exc

        if not isinstance(case, dict):
            raise ValueError(f"Line {line_number} must be a JSON object.")

        for key in ("case_id", "input", "expected"):
            if key not in case:
                raise ValueError(f"Line {line_number} is missing '{key}'.")

        if not isinstance(case["input"], dict):
            raise ValueError(f"'input' must be an object on line {line_number}.")
        if not isinstance(case["expected"], dict):
            raise ValueError(
                f"'expected' must be an object on line {line_number}."
            )
        if not isinstance(case["input"].get("question"), str):
            raise ValueError(
                f"'input.question' must be a string on line {line_number}."
            )
        if not isinstance(case["input"].get("customer_id"), str):
            raise ValueError(
                f"'input.customer_id' must be a string on line {line_number}."
            )

        cases.append(case)

    if not cases:
        raise ValueError(f"No evaluation cases found in {path}.")

    return cases


def git_commit() -> str | None:
    """Return the current Git commit when inside a checkout."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _contains_in_order(actual: list[str], expected: list[str]) -> bool:
    """Return whether expected nodes occur in actual in the same order."""
    if not expected:
        return True

    next_expected = 0
    for item in actual:
        if item == expected[next_expected]:
            next_expected += 1
            if next_expected == len(expected):
                return True

    return False


def _normalize_match_text(value: str) -> str:
    """Normalize Unicode spaces and numeric-range punctuation for phrase checks."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = normalized.translate(_DASH_TRANSLATION)

    # Treat forms such as "5-7" and "5 to 7" as equivalent.
    normalized = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " to ", normalized)

    # NFKC handles many special spaces; collapse any remaining whitespace.
    return " ".join(normalized.split())


def _provider_usage(
    recorders: dict[str, TokenUsageRecorder],
    pricing: dict[str, dict[str, float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect token usage by agent and across the graph turn."""
    by_agent: dict[str, Any] = {}
    all_calls: list[dict[str, Any]] = []

    for agent, recorder in recorders.items():
        agent_report = recorder.report(pricing)
        calls = agent_report["calls"]

        for call in calls:
            call["agent"] = agent

        by_agent[agent] = aggregate_usage_calls(calls)
        all_calls.extend(calls)

    overall = aggregate_usage_calls(all_calls)
    overall["calls"] = all_calls
    return by_agent, overall


def _expectation_checks(
    expected: dict[str, Any],
    actual: dict[str, Any],
    *,
    real_retrieval: bool = False,
    allow_cache_hits: bool = False,
) -> dict[str, bool]:
    """Check declared expectations using mode-appropriate validation.

    Synthetic cases have stable, fixture-provided S1/S2 labels. Production
    retrieval assigns labels from that run's chunks, so validate citation and
    retrieved-chunk consistency instead of fixture-specific label numbers.
    """
    checks: dict[str, bool] = {}
    accepted_cached_answer = (
        allow_cache_hits
        and actual.get("answer_cache_hit") is True
        and expected.get("route") == "knowledge_base"
        and expected.get("should_abstain") is not True
        and expected.get("needs_handoff") is not True
    )

    if "route" in expected:
        checks["route"] = actual.get("route") == expected["route"]

    if "answer_contains" in expected:
        answer = _normalize_match_text(str(actual.get("answer", "")))
        checks["answer_contains"] = all(
            _normalize_match_text(str(fragment)) in answer
            for fragment in expected["answer_contains"]
        )

    if "should_abstain" in expected:
        checks["should_abstain"] = (
            actual.get("abstained") is expected["should_abstain"]
        )

    if "citation_refs" in expected:
        if real_retrieval:
            text_refs = set(actual.get("text_citation_refs", []))
            metadata_refs = set(actual.get("metadata_citation_refs", []))
            citations = actual.get("citations", [])
            citation_refs = {
                str(item.get("reference"))
                for item in citations
                if isinstance(item, dict) and item.get("reference")
            }
            retrieved_chunk_ids = set(actual.get("retrieved_chunk_ids", []))
            citation_chunk_ids = [
                str(item.get("chunk_id"))
                for item in citations
                if isinstance(item, dict) and item.get("chunk_id")
            ]
            expected_citations = bool(expected["citation_refs"])
            citation_presence_matches = (
                bool(citations)
                if expected_citations
                else not citations
            )
            chunks_are_retrieved = (
                len(citation_chunk_ids) == len(citations)
                and all(
                    chunk_id in retrieved_chunk_ids
                    for chunk_id in citation_chunk_ids
                )
            )
            checks["citation_refs"] = (
                citation_presence_matches
                and text_refs == metadata_refs == citation_refs
                and chunks_are_retrieved
            )
        else:
            wanted = sorted(expected["citation_refs"])
            checks["citation_refs"] = (
                sorted(actual.get("text_citation_refs", [])) == wanted
                and sorted(actual.get("metadata_citation_refs", [])) == wanted
            )

    if "citations_present" in expected:
        has_citations = bool(actual.get("citations"))
        refs_match = (
            sorted(actual.get("text_citation_refs", []))
            == sorted(actual.get("metadata_citation_refs", []))
        )
        checks["citations_present"] = (
            has_citations is expected["citations_present"]
            and refs_match
        )

    if "needs_handoff" in expected:
        checks["needs_handoff"] = (
            actual.get("needs_handoff") is expected["needs_handoff"]
        )

    if "critic_supported" in expected:
        checks["critic_supported"] = (
            actual.get("critic_supported") is expected["critic_supported"]
            or (
                accepted_cached_answer
                and expected["critic_supported"] is True
            )
        )

    if "mock_tool_called" in expected:
        checks["mock_tool_called"] = (
            actual.get("mock_tool_called") is expected["mock_tool_called"]
        )

    if "answer_attempts" in expected:
        checks["answer_attempts"] = (
            actual.get("answer_attempts") == expected["answer_attempts"]
            or accepted_cached_answer
        )

    if "retrieval_query_contains" in expected:
        query = str(actual.get("retrieval_question") or "").casefold()
        checks["retrieval_query_contains"] = all(
            str(fragment).casefold() in query
            for fragment in expected["retrieval_query_contains"]
        )

    if "trajectory_contains" in expected:
        expected_trajectory = expected["trajectory_contains"]
        actual_trajectory = actual.get("trajectory", [])
        if (
            real_retrieval
            and expected_trajectory
            and expected_trajectory[-1] == "abstain"
        ):
            # The production model may abstain through the normal answer and
            # critic nodes instead of the synthetic deterministic abstain node.
            checks["trajectory_contains"] = (
                _contains_in_order(
                    actual_trajectory,
                    expected_trajectory[:-1],
                )
                and actual.get("abstained") is True
            )
        elif (
            accepted_cached_answer
            and any(
                node in expected_trajectory
                for node in ("generate_answer", "critique_answer")
            )
        ):
            # A valid cached answer skips fresh generation and critique. Keep
            # the expected path through retrieval, then accept the cache lookup.
            generation_index = (
                expected_trajectory.index("generate_answer")
                if "generate_answer" in expected_trajectory
                else expected_trajectory.index("critique_answer")
            )
            checks["trajectory_contains"] = _contains_in_order(
                actual_trajectory,
                expected_trajectory[:generation_index],
            ) and "lookup_answer_cache" in actual_trajectory
        else:
            checks["trajectory_contains"] = _contains_in_order(
                actual_trajectory,
                expected_trajectory,
            )

    return checks


async def evaluate_case(
    graph: Any,
    case: dict[str, Any],
    repeat_index: int,
    active_case: dict[str, Any],
    pricing: dict[str, dict[str, float]],
    *,
    real_retrieval: bool = False,
    allow_cache_hits: bool = False,
) -> dict[str, Any]:
    """Run the compiled graph once and record its final state and token use."""
    payload = case["input"]
    expected = case["expected"]

    active_case.clear()
    active_case.update(case)
    active_case["_mock_tool_called"] = False
    active_case["_retrieval_question"] = None

    recorders = {
        agent: TokenUsageRecorder()
        for agent in _CAPTURED_AGENTS
    }

    graph_input = {
        "question": payload["question"],
        "customer_id": payload["customer_id"],
        "conversation_history": payload.get("conversation_history", []),
    }

    final_state: dict[str, Any] = dict(graph_input)
    trajectory: list[str] = []
    node_latencies: list[dict[str, Any]] = []
    started = perf_counter()
    last_node_finished = started
    error: dict[str, Any] | None = None

    try:
        with ExitStack() as capture_stack:
            for agent, recorder in recorders.items():
                capture_stack.enter_context(
                    capture_provider_usage(agent, recorder)
                )

            async for update in graph.astream(
                graph_input,
                stream_mode="updates",
            ):
                now = perf_counter()
                if not isinstance(update, dict):
                    continue

                for node_name, node_update in update.items():
                    node_name = str(node_name)
                    trajectory.append(node_name)
                    node_latencies.append(
                        {
                            "node": node_name,
                            "latency_ms": round(
                                (now - last_node_finished) * 1000,
                                2,
                            ),
                        }
                    )
                    last_node_finished = now

                    if isinstance(node_update, dict):
                        final_state.update(node_update)

    except Exception as exc:
        error = {
            "type": type(exc).__name__,
            "message": str(exc)[:500],
        }

    latency_ms = round((perf_counter() - started) * 1000, 2)
    answer = final_state.get("answer")
    if isinstance(answer, GroundedAnswer):
        answer_content = answer.content
        citations = answer.citations
        model_name = answer.model_name
    else:
        answer_content = ""
        citations = []
        model_name = None

    text_citation_refs = sorted(set(_REFERENCE.findall(answer_content)))
    metadata_citation_refs = sorted(
        {
            str(item["reference"])
            for item in citations
            if isinstance(item, dict) and item.get("reference")
        }
    )
    retrieved_chunk_ids = sorted(
        {
            str(chunk.id)
            for chunk in final_state.get("chunks", [])
            if getattr(chunk, "id", None) is not None
        }
    )

    critic_verdict = final_state.get("critic_verdict")
    critic_supported = (
        critic_verdict.supported
        if critic_verdict is not None
        else None
    )

    cache_lookup_index = (
        trajectory.index("lookup_answer_cache")
        if "lookup_answer_cache" in trajectory
        else None
    )
    retrieval_index = (
        trajectory.index("retrieve_evidence")
        if "retrieve_evidence" in trajectory
        else None
    )
    citation_chunk_ids = [
        str(item.get("chunk_id"))
        for item in citations
        if isinstance(item, dict) and item.get("chunk_id")
    ]
    answer_cache_hit = (
        error is None
        and cache_lookup_index is not None
        and cache_lookup_index == len(trajectory) - 1
        and retrieval_index is not None
        and retrieval_index < cache_lookup_index
        and "generate_answer" not in trajectory
        and "critique_answer" not in trajectory
        and bool(answer_content.strip())
        and answer_content.strip() != support_graph.ABSTENTION_MESSAGE
        and bool(citations)
        and not bool(final_state.get("needs_handoff", False))
        and text_citation_refs == metadata_citation_refs
        and len(citation_chunk_ids) == len(citations)
        and all(
            chunk_id in retrieved_chunk_ids
            for chunk_id in citation_chunk_ids
        )
    )

    actual = {
        "answer_cache_hit": answer_cache_hit,
        "route": final_state.get("route"),
        "route_reason": final_state.get("route_reason"),
        "retrieval_question": (
            final_state.get("retrieval_question")
            or active_case.get("_retrieval_question")
        ),
        "retrieved_chunk_count": len(final_state.get("chunks", [])),
        "answer": answer_content,
        "citations": citations,
        "model_name": model_name,
        "abstained": bool(
            answer_content
            and answer_content.strip()
            == support_graph.ABSTENTION_MESSAGE
        ),
        "text_citation_refs": text_citation_refs,
        "metadata_citation_refs": metadata_citation_refs,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "citation_validation_mode": (
            "retrieved_chunk_consistency"
            if real_retrieval
            else "fixture_reference_ids"
        ),
        "answer_attempts": final_state.get("answer_attempt"),
        "critic_supported": critic_supported,
        "critic_feedback": final_state.get("critic_feedback"),
        "needs_handoff": bool(final_state.get("needs_handoff", False)),
        "escalation_reason": final_state.get("escalation_reason"),
        "mock_tool_called": bool(
            active_case.get("_mock_tool_called", False)
        ),
        "trajectory": trajectory,
        "trajectory_validation_mode": (
            "abstention_path_compatible"
            if real_retrieval
            else "fixture_path"
        ),
    }

    checks = _expectation_checks(
        expected,
        actual,
        real_retrieval=real_retrieval,
        allow_cache_hits=allow_cache_hits,
    )
    task_success = (
        error is None
        and bool(checks)
        and all(checks.values())
    )

    usage_by_agent, total_usage = _provider_usage(recorders, pricing)
    provider_errors = [
        {
            "agent": agent,
            "model": call.get("model"),
            "provider": call.get("provider"),
        }
        for agent, recorder in recorders.items()
        for call in recorder.calls
        if call.get("call_error")
    ]

    return {
        "case_id": case["case_id"],
        "repeat_index": repeat_index,
        "input": payload,
        "expected": expected,
        "actual": actual,
        "checks": checks,
        "task_success": task_success,
        "error": error,
        "provider_errors": provider_errors,
        "latency_ms": latency_ms,
        "node_latencies": node_latencies,
        "token_usage_by_agent": usage_by_agent,
        "token_usage": total_usage,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    expected_routes = [
        result
        for result in results
        if "route" in result["expected"]
    ]
    route_matches = sum(
        result["checks"].get("route") is True
        for result in expected_routes
    )

    all_calls = [
        call
        for result in results
        for call in result.get("token_usage", {}).get("calls", [])
    ]

    usage_by_agent: dict[str, list[dict[str, Any]]] = {}
    for call in all_calls:
        agent = call.get("agent", "unknown")
        usage_by_agent.setdefault(agent, []).append(call)

    return {
        "tasks": {
            "attempted": len(results),
            "successful": sum(
                result.get("task_success") is True
                for result in results
            ),
            "success_rate": (
                round(
                    sum(
                        result.get("task_success") is True
                        for result in results
                    )
                    / len(results),
                    4,
                )
                if results
                else None
            ),
        },
        "routing": {
            "cases": len(expected_routes),
            "correct": route_matches,
            "accuracy": (
                round(route_matches / len(expected_routes), 4)
                if expected_routes
                else None
            ),
        },
        "provider_call_errors": sum(
            len(result.get("provider_errors", []))
            for result in results
        ),
        "latency": latency_summary(results),
        "token_usage": {
            "by_agent": {
                agent: aggregate_usage_calls(calls)
                for agent, calls in sorted(usage_by_agent.items())
            },
            "overall": aggregate_usage_calls(all_calls),
        },
    }


def _format_cost(
    cost: float | None,
    pricing_complete: bool,
) -> str:
    if cost is not None:
        return f"${cost:.6f}"
    if not pricing_complete:
        return "not configured or incomplete"
    return "n/a"


def print_summary(
    summary: dict[str, Any],
    report_path: Path,
    retrieval_mode: str,
) -> None:
    task_metrics = summary["tasks"]
    route_metrics = summary["routing"]

    print(f"Retrieval mode: {retrieval_mode}")
    print(f"Graph cases run: {task_metrics['attempted']}")
    print(
        f"Task success: {task_metrics['successful']}/"
        f"{task_metrics['attempted']} "
        f"({task_metrics['success_rate']:.1%})"
        if task_metrics["success_rate"] is not None
        else "Task success: n/a"
    )
    print(
        f"Routing: {route_metrics['correct']}/{route_metrics['cases']} "
        "correct"
        if route_metrics["cases"]
        else "Routing: no route expectations"
    )
    print(f"Provider call errors: {summary['provider_call_errors']}")

    for agent, usage in summary["token_usage"]["by_agent"].items():
        print(
            f"{agent}: calls={usage['model_calls']}; "
            f"input={usage['input_tokens']}; "
            f"output={usage['output_tokens']}; "
            f"total={usage['total_tokens']}; "
            f"estimated cost="
            f"{_format_cost(usage['estimated_cost_usd'], usage['pricing_complete'])}"
        )

    usage = summary["token_usage"]["overall"]
    print(
        f"Overall tokens: calls={usage['model_calls']}; "
        f"input={usage['input_tokens']}; "
        f"output={usage['output_tokens']}; "
        f"total={usage['total_tokens']}; "
        f"estimated cost="
        f"{_format_cost(usage['estimated_cost_usd'], usage['pricing_complete'])}"
    )

    print(
        f"Graph latency p50={summary['latency']['p50_ms']} ms, "
        f"p95={summary['latency']['p95_ms']} ms"
    )
    print(f"Report: {report_path}")


def _evaluation_reranker_settings() -> dict[str, Any]:
    """Return the shared runtime reranker settings for evaluation mode."""
    from app.ai.retrieval.reranker import (
        DEFAULT_RERANKER_BATCH_SIZE,
        DEFAULT_RERANKER_CANDIDATE_LIMIT,
        DEFAULT_RERANKER_OUTPUT_LIMIT,
    )
    from app.core.config import settings as app_settings

    return {
        "enabled": True,
        "candidate_source": "configured production hybrid retrieval",
        "candidate_limit": DEFAULT_RERANKER_CANDIDATE_LIMIT,
        "output_limit": DEFAULT_RERANKER_OUTPUT_LIMIT,
        "model": app_settings.RETRIEVAL_RERANKER_MODEL,
        "batch_size": DEFAULT_RERANKER_BATCH_SIZE,
    }


def _build_evaluation_reranked_retriever(
    base_retriever: Callable[[str], list[RetrievedChunk]],
    settings: dict[str, Any],
) -> Callable[[str], list[RetrievedChunk]]:
    """Build an evaluator wrapper using the shared runtime reranker."""
    from app.ai.retrieval.reranker import (
        load_reranker_model,
        rerank_chunks,
    )

    model_name = str(settings["model"])
    candidate_limit = int(settings["candidate_limit"])
    output_limit = int(settings["output_limit"])
    batch_size = int(settings["batch_size"])

    print(f"Loading evaluation cross-encoder: {model_name}")
    model = load_reranker_model(model_name)

    def reranked_retrieval(question: str) -> list[RetrievedChunk]:
        retrieval = base_retriever(question)
        knowledge_base_version = getattr(
            retrieval,
            "knowledge_base_version",
            None,
        )
        candidates = retrieval[:candidate_limit]
        ranked_chunks = rerank_chunks(
            question,
            candidates,
            model_name=model_name,
            limit=output_limit,
            batch_size=batch_size,
            model=model,
        )
        if knowledge_base_version is not None:
            return support_graph.RetrievedEvidence(
                ranked_chunks,
                knowledge_base_version,
            )
        return ranked_chunks

    return reranked_retrieval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate complete SupportAI graph turns."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        required=True,
        help="JSONL end-to-end case file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../evaluation/agent_harness/reports"),
        help="Where to save the JSON report.",
    )
    parser.add_argument(
        "--pricing",
        type=Path,
        default=None,
        help="Optional per-model USD pricing JSON file.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of times to run each selected case.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Run only this case ID. May be supplied more than once.",
    )
    parser.add_argument(
        "--allow-cache-hits",
        action="store_true",
        help=(
            "In real-retrieval mode, accept evidence-cited answer-cache hits "
            "that skip generation and critic nodes."
        ),
    )
    parser.add_argument(
        "--real-retrieval",
        action="store_true",
        help=(
            "Use SupportAI's configured production retrieval function. "
            "Customer memory and ticket execution remain mocked."
        ),
    )
    parser.add_argument(
        "--evaluation-reranker",
        action="store_true",
        help=(
            "Rerank the configured production hybrid's top 10 chunks with "
            "the retrieval evaluator's cross-encoder. Requires "
            "--real-retrieval and does not change production settings."
        ),
    )
    return parser.parse_args()


async def run_all(
    cases: list[dict[str, Any]],
    repeat: int,
    pricing: dict[str, dict[str, float]],
    *,
    real_retrieval: bool = False,
    allow_cache_hits: bool = False,
    reranker_settings: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run cases with synthetic, production, or evaluation-reranked retrieval."""
    active_case: dict[str, Any] = {}

    async def fake_load_customer_memory(_state: dict[str, Any]) -> dict:
        return {"customer_context": []}

    def fake_retrieve_evidence_sync(
        question: str,
    ) -> list[RetrievedChunk]:
        active_case["_retrieval_question"] = question
        return build_chunks(active_case["input"].get("chunks", []))

    async def fake_run_tool_agent(_state: dict[str, Any]) -> dict:
        active_case["_mock_tool_called"] = True
        mock_answer = active_case["input"].get("mock_tool_answer", {})
        return {
            "answer": GroundedAnswer(
                content=str(
                    mock_answer.get(
                        "content",
                        "Mock account-tool response.",
                    )
                ),
                citations=[],
                model_name="evaluation-mock-tool",
            )
        }

    if reranker_settings is not None and not real_retrieval:
        raise ValueError(
            "Evaluation reranking requires real production retrieval."
        )

    support_graph._compiled_graph.cache_clear()

    try:
        with ExitStack() as patch_stack:
            patch_stack.enter_context(
                patch.object(
                    support_graph,
                    "load_customer_memory",
                    new=fake_load_customer_memory,
                )
            )

            if reranker_settings is not None:
                production_retriever = (
                    support_graph._retrieve_hybrid_candidates_sync
                )
                evaluation_retriever = (
                    _build_evaluation_reranked_retriever(
                        production_retriever,
                        reranker_settings,
                    )
                )
                patch_stack.enter_context(
                    patch.object(
                        support_graph,
                        "_retrieve_evidence_sync",
                        new=evaluation_retriever,
                    )
                )
            elif not real_retrieval:
                patch_stack.enter_context(
                    patch.object(
                        support_graph,
                        "_retrieve_evidence_sync",
                        new=fake_retrieve_evidence_sync,
                    )
                )

            patch_stack.enter_context(
                patch.object(
                    support_graph,
                    "run_tool_agent",
                    new=fake_run_tool_agent,
                )
            )

            # Compile after replacing test-only dependencies. Production mode
            # keeps its configured retrieval function unless the explicit
            # evaluation-reranker option wraps it.
            support_graph._compiled_graph.cache_clear()
            graph = support_graph._compiled_graph()

            results: list[dict[str, Any]] = []
            for repeat_index in range(1, repeat + 1):
                for case in cases:
                    results.append(
                        await evaluate_case(
                            graph,
                            case,
                            repeat_index,
                            active_case,
                            pricing,
                            real_retrieval=real_retrieval,
                            allow_cache_hits=allow_cache_hits,
                        )
                    )
            return results
    finally:
        support_graph._compiled_graph.cache_clear()


def main() -> None:
    args = parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1.")
    if args.evaluation_reranker and not args.real_retrieval:
        raise SystemExit(
            "--evaluation-reranker requires --real-retrieval."
        )
    if args.allow_cache_hits and not args.real_retrieval:
        raise SystemExit("--allow-cache-hits requires --real-retrieval.")

    cases = load_cases(args.cases)
    if args.case_id:
        known_ids = {case["case_id"] for case in cases}
        missing_ids = set(args.case_id) - known_ids
        if missing_ids:
            raise SystemExit(
                "Unknown case ID(s): " + ", ".join(sorted(missing_ids))
            )
        selected_ids = set(args.case_id)
        cases = [case for case in cases if case["case_id"] in selected_ids]

    if not cases:
        raise SystemExit("No evaluation cases selected.")
    try:
        pricing = load_pricing(args.pricing)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    if args.real_retrieval and any(
        case["input"].get("chunks") for case in cases
    ):
        print(
            "Note: input.chunks are ignored in real-retrieval mode; "
            "the selected real retrieval path is used."
        )

    reranker_settings = (
        _evaluation_reranker_settings()
        if args.evaluation_reranker
        else None
    )

    started_at = datetime.now(timezone.utc)
    run_id = str(uuid.uuid4())
    dataset_bytes = args.cases.read_bytes()
    pricing_sha256 = (
        hashlib.sha256(args.pricing.read_bytes()).hexdigest()
        if args.pricing is not None
        else None
    )

    results = asyncio.run(
        run_all(
            cases,
            args.repeat,
            pricing,
            real_retrieval=args.real_retrieval,
            allow_cache_hits=args.allow_cache_hits,
            reranker_settings=reranker_settings,
        )
    )
    summary = summarize(results)

    if not args.real_retrieval:
        retrieval_mode = "case-provided synthetic chunks"
    elif args.evaluation_reranker:
        retrieval_mode = (
            "production hybrid candidates + evaluation cross-encoder"
        )
    else:
        retrieval_mode = "production"

    test_stubs = [
        "customer memory returns empty context",
        "ticket tool returns a case-provided mock answer",
    ]
    if not args.real_retrieval:
        test_stubs.append(
            "retrieval returns case-provided synthetic chunks"
        )

    report = {
        "schema_version": 3,
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "git_commit": git_commit(),
        "case_file": str(args.cases),
        "case_file_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "repeat": args.repeat,
        "selected_case_ids": [case["case_id"] for case in cases],
        "retrieval_mode": retrieval_mode,
        "retrieval_reranking": (
            reranker_settings
            if reranker_settings is not None
            else {"enabled": False}
        ),
        "citation_validation_mode": (
            "retrieved_chunk_consistency"
            if args.real_retrieval
            else "fixture_reference_ids"
        ),
        "trajectory_validation_mode": (
            "production_cache_hit_aware"
            if args.real_retrieval and args.allow_cache_hits
            else (
                "production_abstention_path_compatible"
                if args.real_retrieval
                else "fixture_path"
            )
        ),
        "cache_hit_scoring": {
            "enabled": args.allow_cache_hits,
            "mode": "verified_cited_cache_hit_alternative"
            if args.allow_cache_hits
            else "disabled",
        },
        "models": {
            "router": support_graph.classify_message.__module__,
            "retrieval_rewrite": (
                support_graph.rewrite_retrieval_question.__module__
            ),
            "answer": support_graph.generate_grounded_answer.__module__,
            "critic": support_graph.critique_grounded_answer.__module__,
            "evaluation_reranker": (
                reranker_settings["model"]
                if reranker_settings is not None
                else None
            ),
        },
        "test_stubs": test_stubs,
        "token_usage_scope": (
            "Router, retrieval rewrite, grounded answer, and critic calls are "
            "captured. The evaluation cross-encoder adds retrieval latency "
            "but has no token usage. Production retrieval calls are not "
            "instrumented by this harness."
        ),
        "pricing": {
            "file": str(args.pricing) if args.pricing else None,
            "file_sha256": pricing_sha256,
            "currency": "USD",
            "rates_per_million_tokens": pricing,
        },
        "summary": summary,
        "results": results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / (
        f"{started_at.strftime('%Y%m%d-%H%M%S')}-"
        f"{run_id[:8]}-graph-harness-v3.json"
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print_summary(summary, report_path, retrieval_mode)


if __name__ == "__main__":
    main()
