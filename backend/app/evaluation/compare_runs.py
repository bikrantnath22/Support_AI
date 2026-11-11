"""Compare two retrieval evaluation JSON reports question by question."""

import argparse
import json
from pathlib import Path


METRICS = ("hit@1", "hit@3", "mrr@10", "ndcg@10")


def load_report(path: Path) -> tuple[dict, dict[str, dict]]:
    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read report {path}: {error}") from error

    if not isinstance(report, dict):
        raise ValueError(f"{path} must contain a JSON object.")

    dataset = report.get("dataset")
    if not isinstance(dataset, dict) or not dataset.get("name") or not dataset.get("version"):
        raise ValueError(f"{path} is missing dataset name or version.")

    questions = report.get("questions")
    if not isinstance(questions, list):
        raise ValueError(f"{path} is missing its questions list.")

    by_id = {}
    for question in questions:
        if not isinstance(question, dict) or not isinstance(question.get("id"), str):
            raise ValueError(f"{path} contains a question without a string id.")
        question_id = question["id"]
        if question_id in by_id:
            raise ValueError(f"{path} contains duplicate question id {question_id}.")
        if not isinstance(question.get("metrics"), dict):
            raise ValueError(f"{path}: question {question_id} is missing metrics.")
        by_id[question_id] = question

    return report, by_id


def metric(question: dict, name: str) -> float | None:
    value = question.get("metrics", {}).get(name)
    return None if value is None else float(value)


def changed(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left != right
    return abs(left - right) > 1e-9


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def print_question_changes(
    title: str,
    question_ids: list[str],
    baseline: dict[str, dict],
    candidate: dict[str, dict],
    metric_names: tuple[str, ...],
) -> None:
    print(f"\n{title}: {len(question_ids)}")
    if not question_ids:
        print("  none")
        return

    for question_id in question_ids:
        before = baseline[question_id]
        after = candidate[question_id]
        changes = []
        for name in metric_names:
            old_value = metric(before, name)
            new_value = metric(after, name)
            if changed(old_value, new_value):
                changes.append(f"{name} {fmt(old_value)} -> {fmt(new_value)}")

        question_text = after.get("question") or before.get("question") or ""
        change_text = "; ".join(changes) or "no metric change"
        print(f"  {question_id}: {change_text} | {question_text}")


def compare_reports(baseline_path: Path, candidate_path: Path) -> None:
    baseline_report, baseline_questions = load_report(baseline_path)
    candidate_report, candidate_questions = load_report(candidate_path)

    baseline_dataset = baseline_report["dataset"]
    candidate_dataset = candidate_report["dataset"]
    if (
        baseline_dataset["name"] != candidate_dataset["name"]
        or baseline_dataset["version"] != candidate_dataset["version"]
    ):
        raise ValueError(
            "These reports use different datasets: "
            f"{baseline_dataset['name']}@{baseline_dataset['version']} vs "
            f"{candidate_dataset['name']}@{candidate_dataset['version']}. "
            "Compare runs only when the dataset name and version match."
        )

    shared_ids = sorted(baseline_questions.keys() & candidate_questions.keys())
    only_baseline = sorted(baseline_questions.keys() - candidate_questions.keys())
    only_candidate = sorted(candidate_questions.keys() - baseline_questions.keys())

    improved = []
    regressed = []
    rank_only = []

    for question_id in shared_ids:
        before = baseline_questions[question_id]
        after = candidate_questions[question_id]
        old_hit3 = metric(before, "hit@3")
        new_hit3 = metric(after, "hit@3")

        if old_hit3 is not None and new_hit3 is not None:
            if new_hit3 > old_hit3:
                improved.append(question_id)
            elif new_hit3 < old_hit3:
                regressed.append(question_id)
            elif any(
                changed(metric(before, name), metric(after, name))
                for name in ("hit@1", "mrr@10", "ndcg@10")
            ):
                rank_only.append(question_id)

    print(
        f"Baseline: {baseline_report.get('name', '?')} "
        f"(run {baseline_report.get('run_id', '?')})"
    )
    print(
        f"Candidate: {candidate_report.get('name', '?')} "
        f"(run {candidate_report.get('run_id', '?')})"
    )
    print(f"Dataset: {baseline_dataset['name']}@{baseline_dataset['version']}")
    print(
        f"Questions: {len(shared_ids)} shared, "
        f"{len(only_baseline)} only in baseline, "
        f"{len(only_candidate)} only in candidate"
    )

    print_question_changes(
        "Top-3 evidence gained",
        improved,
        baseline_questions,
        candidate_questions,
        METRICS,
    )
    print_question_changes(
        "Top-3 evidence lost",
        regressed,
        baseline_questions,
        candidate_questions,
        METRICS,
    )
    print_question_changes(
        "Other ranking changes (same hit@3)",
        rank_only,
        baseline_questions,
        candidate_questions,
        ("hit@1", "mrr@10", "ndcg@10"),
    )

    if only_baseline:
        print(f"\nOnly in baseline: {', '.join(only_baseline)}")
    if only_candidate:
        print(f"\nOnly in candidate: {', '.join(only_candidate)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare two retrieval evaluation JSON reports."
    )
    parser.add_argument("baseline", type=Path, help="baseline report JSON")
    parser.add_argument("candidate", type=Path, help="candidate report JSON")
    args = parser.parse_args()

    try:
        compare_reports(args.baseline, args.candidate)
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())