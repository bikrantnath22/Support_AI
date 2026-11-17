"""Run SupportAI agent evaluation cases without ticket side effects."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any
from uuid import UUID

from app.ai.agents.critic_agent import critique_grounded_answer
from app.ai.agents.retrieval_agent import (
    RETRIEVAL_MODEL,
    rewrite_retrieval_question,
)
from app.ai.agents.router import ROUTER_MODEL, classify_message
from app.ai.agents.tool_agent import TOOL_MODEL, _choose_tool_sync
from app.ai.answering import (
    ABSTENTION_MESSAGE,
    DEFAULT_CHAT_MODEL,
    GroundedAnswer,
    generate_grounded_answer,
)
from app.ai.retrieval.hybrid import RetrievedChunk


SUPPORTED_AGENTS = {
    "router",
    "retrieval_rewrite",
    "ticket_tool_selection",
    "grounded_answer",
    "critic",
}

_REFERENCE = re.compile(r"\[S(\d+)\]")


def load_cases(path: Path) -> list[dict[str, Any]]:
    """Read and minimally validate a JSONL case file."""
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
            raise ValueError(f"Line {line_number} must contain a JSON object.")

        for key in ("case_id", "agent", "input", "expected"):
            if key not in case:
                raise ValueError(f"Line {line_number} is missing '{key}'.")

        if case["agent"] not in SUPPORTED_AGENTS:
            raise ValueError(
                f"Unsupported agent on line {line_number}: {case['agent']}"
            )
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

        cases.append(case)

    if not cases:
        raise ValueError(f"No evaluation cases found in {path}.")

    return cases


def build_chunks(rows: list[dict[str, Any]]) -> list[RetrievedChunk]:
    """Build synthetic retrieval chunks from evaluation JSON."""
    chunks: list[RetrievedChunk] = []
    for row in rows:
        chunks.append(
            RetrievedChunk(
                id=UUID(row["id"]),
                document_id=UUID(row["document_id"]),
                score=float(row.get("score", 0.0)),
                filename=str(row["filename"]),
                page_number=row.get("page_number"),
                heading=row.get("heading"),
                content=str(row["content"]),
            )
        )
    return chunks


def git_commit() -> str | None:
    """Return the current commit when inside a Git checkout."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def percentile(values: list[float], fraction: float) -> float | None:
    """Calculate a nearest-rank percentile."""
    if not values:
        return None

    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return round(ordered[index], 2)


def latency_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    values = [
        float(item["latency_ms"])
        for item in results
        if isinstance(item.get("latency_ms"), (int, float))
    ]
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
        }

    return {
        "count": len(values),
        "mean_ms": round(mean(values), 2),
        "p50_ms": round(median(values), 2),
        "p95_ms": percentile(values, 0.95),
    }


def error_details(exc: Exception) -> dict[str, Any]:
    """Record provider error metadata without saving request details or secrets."""
    details: dict[str, Any] = {"type": type(exc).__name__}

    # Google GenAI uses `code`; other SDK errors may use `status_code`.
    status_code = getattr(exc, "status_code", None)
    if not isinstance(status_code, int):
        status_code = getattr(exc, "code", None)

    if isinstance(status_code, int):
        details["status_code"] = status_code

    provider_status = getattr(exc, "status", None)
    if isinstance(provider_status, str):
        details["provider_status"] = provider_status[:100]

    return details


def evaluate_case(
    case: dict[str, Any],
    repeat_index: int,
) -> dict[str, Any]:
    """Run one case and record output, errors, and timing."""
    agent = case["agent"]
    payload = case["input"]
    question = payload["question"]
    history = payload.get("conversation_history") or []
    expected = case["expected"]

    result: dict[str, Any] = {
        "case_id": case["case_id"],
        "agent": agent,
        "repeat_index": repeat_index,
        "tags": case.get("tags", []),
        "input": payload,
        "expected": expected,
    }

    if agent == "retrieval_rewrite":
        result["gemini_call_expected"] = bool(history)

    started = perf_counter()
    try:
        if agent == "router":
            decision = classify_message(
                question,
                conversation_history=history,
                raise_on_error=True,
            )
            result["actual"] = {
                "route": decision.route,
                "reason": decision.reason,
            }
            result["route_match"] = (
                decision.route == expected.get("route")
            )

        elif agent == "retrieval_rewrite":
            rewritten = rewrite_retrieval_question(
                question,
                conversation_history=history,
                raise_on_error=True,
            )
            expected_question = expected.get("standalone_question", "")
            result["actual"] = {"standalone_question": rewritten}
            result["rewrite_exact_match"] = (
                rewritten.strip().casefold()
                == expected_question.strip().casefold()
            )
            result["manual_semantic_review_required"] = True

        elif agent == "ticket_tool_selection":
            # This selects and validates a tool but does not execute it.
            selected = _choose_tool_sync(question, history)

            if selected is None:
                actual_tool = None
                actual_arguments: dict[str, Any] = {}
            else:
                actual_tool, arguments_model = selected
                actual_arguments = arguments_model.model_dump(mode="json")

            expected_tool = expected.get("tool")
            expected_arguments = expected.get("arguments", {})
            tool_match = actual_tool == expected_tool

            result["actual"] = {
                "tool": actual_tool,
                "arguments": actual_arguments,
            }
            result["tool_match"] = tool_match
            result["arguments_exact_match"] = (
                actual_arguments == expected_arguments
                if tool_match
                else False
            )
            result["manual_argument_review_required"] = bool(
                expected.get("text_arguments_need_review", False)
            )

        elif agent == "grounded_answer":
            chunks = build_chunks(payload.get("chunks", []))
            answer = generate_grounded_answer(
                question,
                chunks,
                customer_context=payload.get("customer_context", []),
                conversation_history=history,
            )

            text_references = {
                f"S{number}" for number in _REFERENCE.findall(answer.content)
            }
            metadata_references = {
                str(item.get("reference"))
                for item in answer.citations
                if isinstance(item, dict) and item.get("reference")
            }

            should_abstain = expected.get("should_abstain")
            expected_references = set(
                expected.get("expected_citation_refs", [])
            )

            result["actual"] = {
                "content": answer.content,
                "citations": answer.citations,
                "model_name": answer.model_name,
                "abstained": answer.content.strip() == ABSTENTION_MESSAGE,
                "references_in_text": sorted(text_references),
                "references_in_metadata": sorted(metadata_references),
            }

            if should_abstain is not None:
                result["abstention_match"] = (
                    result["actual"]["abstained"] is should_abstain
                )

            if expected_references:
                result["citation_refs_match"] = (
                    text_references == expected_references
                    and metadata_references == expected_references
                )

            result["manual_quality_review_required"] = bool(
                expected.get("manual_review_required", True)
            )

        else:  # critic
            chunks = build_chunks(payload.get("chunks", []))
            raw_answer = payload["answer"]
            answer = GroundedAnswer(
                content=str(raw_answer["content"]),
                citations=list(raw_answer.get("citations", [])),
                model_name=str(
                    raw_answer.get("model_name", DEFAULT_CHAT_MODEL)
                ),
            )

            verdict = critique_grounded_answer(
                question,
                answer,
                chunks,
            )
            result["actual"] = {
                "supported": verdict.supported,
                "feedback": verdict.feedback,
                "handoff_summary": verdict.handoff_summary,
            }
            result["verdict_match"] = (
                verdict.supported is expected.get("supported")
            )

    except Exception as exc:
        result["error"] = error_details(exc)

    result["latency_ms"] = round((perf_counter() - started) * 1000, 2)
    return result


def ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def availability_text(successful: int, attempted: int) -> str:
    """Format call availability for the console summary."""
    if attempted == 0:
        return "n/a"
    return f"{successful}/{attempted} ({successful / attempted:.1%})"


def latency_text(summary: dict[str, Any]) -> str:
    """Format p50 and p95 latency for the console summary."""
    return (
        f"p50={summary['p50_ms']} ms, "
        f"p95={summary['p95_ms']} ms"
    )


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    router = [item for item in results if item["agent"] == "router"]
    router_ok = [item for item in router if "error" not in item]
    router_correct = sum(item.get("route_match") is True for item in router_ok)

    rewrites = [
        item for item in results if item["agent"] == "retrieval_rewrite"
    ]
    rewrite_attempts = [
        item
        for item in rewrites
        if item.get("gemini_call_expected") is True
    ]
    rewrite_ok = [item for item in rewrite_attempts if "error" not in item]
    no_history = [
        item
        for item in rewrites
        if item.get("gemini_call_expected") is False
    ]

    tools = [
        item for item in results if item["agent"] == "ticket_tool_selection"
    ]
    tools_ok = [item for item in tools if "error" not in item]

    answers = [
        item for item in results if item["agent"] == "grounded_answer"
    ]
    answers_ok = [item for item in answers if "error" not in item]

    critics = [item for item in results if item["agent"] == "critic"]
    critics_ok = [item for item in critics if "error" not in item]

    return {
        "router": {
            "attempted": len(router),
            "successful_calls": len(router_ok),
            "call_errors": len(router) - len(router_ok),
            "availability": ratio(len(router_ok), len(router)),
            "correct": router_correct,
            "accuracy_on_successful_calls": ratio(
                router_correct,
                len(router_ok),
            ),
            "latency": latency_summary(router),
        },
        "retrieval_rewrite": {
            "cases": len(rewrites),
            "gemini_calls_expected": len(rewrite_attempts),
            "successful_calls": len(rewrite_ok),
            "call_errors": len(rewrite_attempts) - len(rewrite_ok),
            "availability": ratio(len(rewrite_ok), len(rewrite_attempts)),
            "exact_matches_on_successful_calls": sum(
                item.get("rewrite_exact_match") is True
                for item in rewrite_ok
            ),
            "manual_semantic_review_required": True,
            "no_history_cases": len(no_history),
            "no_history_passthrough_matches": sum(
                item.get("rewrite_exact_match") is True for item in no_history
            ),
            # Exclude cases that bypass Gemini because there is no history.
            "latency": latency_summary(rewrite_attempts),
        },
        "ticket_tool_selection": {
            "attempted": len(tools),
            "successful_calls": len(tools_ok),
            "call_errors": len(tools) - len(tools_ok),
            "availability": ratio(len(tools_ok), len(tools)),
            "correct_tool": sum(
                item.get("tool_match") is True for item in tools_ok
            ),
            "exact_argument_matches": sum(
                item.get("arguments_exact_match") is True
                for item in tools_ok
            ),
            "manual_text_argument_reviews": sum(
                item.get("manual_argument_review_required") is True
                for item in tools_ok
            ),
            "latency": latency_summary(tools),
        },
        "grounded_answer": {
            "attempted": len(answers),
            "successful_calls": len(answers_ok),
            "call_errors": len(answers) - len(answers_ok),
            "abstention_checks": sum(
                "abstention_match" in item for item in answers_ok
            ),
            "abstention_matches": sum(
                item.get("abstention_match") is True for item in answers_ok
            ),
            "citation_checks": sum(
                "citation_refs_match" in item for item in answers_ok
            ),
            "citation_matches": sum(
                item.get("citation_refs_match") is True
                for item in answers_ok
            ),
            "manual_quality_review_required": True,
            "latency": latency_summary(answers),
        },
        "critic": {
            "attempted": len(critics),
            "successful_calls": len(critics_ok),
            "call_errors": len(critics) - len(critics_ok),
            "verdict_checks": len(critics_ok),
            "verdict_matches": sum(
                item.get("verdict_match") is True for item in critics_ok
            ),
            "latency": latency_summary(critics),
        },
        "total_errors": sum("error" in item for item in results),
        "overall_latency": latency_summary(results),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SupportAI agent cases."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(
            "../evaluation/agent_harness/router_retrieval_cases_v1.jsonl"
        ),
        help="JSONL case file, relative to the current directory by default.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../evaluation/agent_harness/reports"),
        help="Directory where the JSON report will be written.",
    )
    parser.add_argument(
        "--agent",
        choices=(
            "all",
            "router",
            "retrieval_rewrite",
            "ticket_tool_selection",
            "grounded_answer",
            "critic",
        ),
        default="all",
        help="Which agent's cases to run.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Run only this case ID. May be supplied more than once.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of times to run each selected case.",
    )
    return parser.parse_args()


def print_summary(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    report_path: Path,
) -> None:
    """Print metrics for agents included in this run."""
    active_agents = {item["agent"] for item in results}

    print(f"Cases run: {len(results)}")

    if "router" in active_agents:
        item = summary["router"]
        print(
            "Router: "
            f"{item['correct']}/{item['successful_calls']} correct among "
            "successful calls; availability="
            f"{availability_text(item['successful_calls'], item['attempted'])}; "
            f"errors={item['call_errors']}; "
            f"latency {latency_text(item['latency'])}"
        )

    if "retrieval_rewrite" in active_agents:
        item = summary["retrieval_rewrite"]
        print(
            "Retrieval rewrite: "
            f"{item['exact_matches_on_successful_calls']}/"
            f"{item['successful_calls']} exact among successful Gemini calls; "
            f"availability="
            f"{availability_text(item['successful_calls'], item['gemini_calls_expected'])}; "
            f"errors={item['call_errors']}; "
            f"Gemini-attempt latency {latency_text(item['latency'])}"
        )
        print(
            "Retrieval no-history passthrough: "
            f"{item['no_history_passthrough_matches']}/"
            f"{item['no_history_cases']} matched"
        )

    if "ticket_tool_selection" in active_agents:
        item = summary["ticket_tool_selection"]
        print(
            "Tool selection: "
            f"{item['correct_tool']}/{item['successful_calls']} correct among "
            "successful calls; availability="
            f"{availability_text(item['successful_calls'], item['attempted'])}; "
            f"exact arguments "
            f"{item['exact_argument_matches']}/{item['successful_calls']}; "
            f"errors={item['call_errors']}; "
            f"manual text-argument reviews="
            f"{item['manual_text_argument_reviews']}; "
            f"latency {latency_text(item['latency'])}"
        )

    if "grounded_answer" in active_agents:
        item = summary["grounded_answer"]
        print(
            "Grounded answer: "
            f"abstention matches {item['abstention_matches']}/"
            f"{item['abstention_checks']}; citation matches "
            f"{item['citation_matches']}/{item['citation_checks']}; "
            f"errors={item['call_errors']}; "
            f"latency {latency_text(item['latency'])}"
        )

    if "critic" in active_agents:
        item = summary["critic"]
        print(
            "Critic: "
            f"{item['verdict_matches']}/{item['verdict_checks']} verdicts "
            f"matched; errors={item['call_errors']}; "
            f"latency {latency_text(item['latency'])}"
        )

    errors = [item for item in results if "error" in item]
    if errors:
        error_counts: dict[tuple[str, str, Any, str], int] = {}
        for item in errors:
            error = item["error"]
            key = (
                item["agent"],
                str(error.get("type", "UnknownError")),
                error.get("status_code"),
                str(error.get("provider_status", "")),
            )
            error_counts[key] = error_counts.get(key, 0) + 1

        print("Provider errors:")
        for (agent, error_type, status_code, provider_status), count in sorted(
            error_counts.items()
        ):
            status_text = (
                f"HTTP {status_code}" if status_code is not None else "no HTTP code"
            )
            provider_text = (
                f", provider status={provider_status}"
                if provider_status
                else ""
            )
            print(
                f"  {agent}: {error_type}, {status_text}"
                f"{provider_text} ({count})"
            )

    print(
        "Overall latency "
        f"{latency_text(summary['overall_latency'])}"
    )
    print(f"Report: {report_path}")


def main() -> None:
    args = parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1.")

    cases = load_cases(args.cases)

    if args.agent != "all":
        cases = [case for case in cases if case["agent"] == args.agent]

    if args.case_id:
        all_ids = {case["case_id"] for case in cases}
        missing_ids = set(args.case_id) - all_ids
        if missing_ids:
            raise SystemExit(
                "Unknown case ID(s): " + ", ".join(sorted(missing_ids))
            )
        selected_ids = set(args.case_id)
        cases = [case for case in cases if case["case_id"] in selected_ids]

    if not cases:
        raise SystemExit("No evaluation cases selected.")

    started_at = datetime.now(timezone.utc)
    run_id = str(uuid.uuid4())
    dataset_bytes = args.cases.read_bytes()

    results = [
        evaluate_case(case, repeat_index)
        for repeat_index in range(1, args.repeat + 1)
        for case in cases
    ]

    report = {
        "schema_version": 4,
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "git_commit": git_commit(),
        "case_file": str(args.cases),
        "case_file_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "repeat": args.repeat,
        "selected_case_ids": [case["case_id"] for case in cases],
        "models": {
            "router": ROUTER_MODEL,
            "retrieval_rewrite": RETRIEVAL_MODEL,
            "ticket_tool_selection": TOOL_MODEL,
            "grounded_answer": DEFAULT_CHAT_MODEL,
            "critic": DEFAULT_CHAT_MODEL,
        },
        "summary": summarize(results),
        "results": results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / (
        f"{started_at.strftime('%Y%m%d-%H%M%S')}-"
        f"{run_id[:8]}-agent-harness-v4.json"
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print_summary(results, report["summary"], report_path)


if __name__ == "__main__":
    main()