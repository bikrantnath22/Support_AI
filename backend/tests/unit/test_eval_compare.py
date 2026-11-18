import json
import uuid

import pytest

from app.evaluation.compare import (
    AmbiguousReport,
    CategoryRow,
    ReportNotFound,
    compare_reports,
    find_report,
    format_comparison,
    list_reports,
    sign_test_p,
)


def metrics_for(rank):
    scores = {
        f"hit@{k}": 1.0 if rank is not None and rank <= k else 0.0
        for k in (1, 3, 5, 10)
    }
    scores["precision@5"] = (
        1.0 / 5 if rank is not None and rank <= 5 else 0.0
    )
    scores["precision@10"] = (
        1.0 / 10 if rank is not None and rank <= 10 else 0.0
    )
    scores["recall@5"] = scores["hit@5"]
    scores["recall@10"] = scores["hit@10"]
    scores["mrr@10"] = 1.0 / rank if rank else 0.0
    scores["ndcg@10"] = scores["mrr@10"]
    return scores


def q(qid, rank, category="direct"):
    return {
        "id": qid,
        "category": category,
        "question": f"Question {qid}?",
        "n_evidence": 1,
        "expected": ["file.md: quote"],
        "metrics": metrics_for(rank),
        "first_ranks": [rank],
        "top": [],
    }


def report(
    name,
    questions,
    run_id=None,
    version="aaa111",
    git="a" * 40,
    config=None,
    unreachable=0,
):
    return {
        "run_id": run_id or str(uuid.uuid4()),
        "name": name,
        "dataset": {"name": "kb-v2", "version": version},
        "git_commit": git,
        "config": {
            "retriever": "vector",
            "embedding_model": "m",
            "git_dirty": False,
            **(config or {}),
        },
        "summary": {},
        "unreachable": [{"question": "q999"}] * unreachable,
        "skipped": [],
        "questions": questions,
    }


def save(directory, filename, rep):
    path = directory / filename
    path.write_text(json.dumps(rep), encoding="utf-8")
    return path


# ---------- finding reports ----------


def test_find_report_by_name_returns_the_newest(tmp_path):
    save(
        tmp_path,
        "20261101-100000-baseline.json",
        report(
            "baseline",
            [q("q001", 1)],
            run_id="11111111-aaaa-bbbb-cccc-000000000001",
        ),
    )
    save(
        tmp_path,
        "20261102-100000-baseline.json",
        report(
            "baseline",
            [q("q001", 2)],
            run_id="22222222-aaaa-bbbb-cccc-000000000002",
        ),
    )
    save(
        tmp_path,
        "20261102-110000-other.json",
        report("other", [q("q001", 3)]),
    )

    assert find_report("baseline", tmp_path)["run_id"].startswith("22222222")


def test_find_report_by_id_prefix_and_by_path(tmp_path):
    path = save(
        tmp_path,
        "20261101-100000-a.json",
        report(
            "a",
            [q("q001", 1)],
            run_id="abcdef12-0000-0000-0000-000000000001",
        ),
    )
    save(
        tmp_path,
        "20261101-110000-b.json",
        report(
            "b",
            [q("q001", 1)],
            run_id="123456ab-0000-0000-0000-000000000002",
        ),
    )

    assert find_report("abcdef", tmp_path)["name"] == "a"
    assert find_report("ABCDEF12-0000", tmp_path)["name"] == "a"
    assert find_report(str(path), tmp_path / "elsewhere")["name"] == "a"


def test_find_report_rejects_unknown_short_and_ambiguous_references(tmp_path):
    save(
        tmp_path,
        "20261101-100000-a.json",
        report(
            "a",
            [q("q001", 1)],
            run_id="abcdef12-0000-0000-0000-000000000001",
        ),
    )
    save(
        tmp_path,
        "20261101-110000-b.json",
        report(
            "b",
            [q("q001", 1)],
            run_id="abcdef34-0000-0000-0000-000000000002",
        ),
    )

    with pytest.raises(ReportNotFound):
        find_report("missing", tmp_path)
    with pytest.raises(ReportNotFound):
        find_report("abc", tmp_path)  # too short to be treated as an id
    with pytest.raises(AmbiguousReport):
        find_report("abcdef", tmp_path)
    with pytest.raises(ReportNotFound):
        find_report("anything", tmp_path / "does-not-exist")


# ---------- comparing ----------


def test_questions_are_classified():
    base = report(
        "base",
        [
            q("q001", None),
            q("q002", 1),
            q("q003", 2),
            q("q004", 1),
            q("q005", 1),
            q("q006", 5),
        ],
    )
    new = report(
        "new",
        [
            q("q001", 2),
            q("q002", None),
            q("q003", 1),
            q("q004", 3),
            q("q005", 1),
            q("q006", 8),
        ],
    )

    c = compare_reports(base, new)

    assert {d.id: d.status for d in c.deltas} == {
        "q001": "fixed",
        "q002": "broken",
        "q003": "up",
        "q004": "down",
        "q005": "same",
        "q006": "down",
    }
    assert (c.fixed, c.broken) == (1, 1)

    first = next(d for d in c.deltas if d.id == "q001")
    assert (first.base_rank, first.new_rank) == (None, 2)


def test_overall_metrics_use_only_the_common_questions():
    base = report(
        "base",
        [
            q("q001", 1),
            q("q002", 3),
            q("q003", None),
            q("q004", 1),
        ],
    )
    new = report(
        "new",
        [
            q("q001", 1),
            q("q002", 1),
            q("q003", 2),
            q("q005", 1),
        ],
    )

    c = compare_reports(base, new)

    assert (c.common, c.only_base, c.only_new) == (3, 1, 1)
    assert c.base_overall["hit@1"] == pytest.approx(1 / 3)
    assert c.new_overall["hit@1"] == pytest.approx(2 / 3)
    assert c.base_overall["mrr@10"] == pytest.approx(4 / 9)
    assert c.new_overall["mrr@10"] == pytest.approx(5 / 6)
    assert c.base_overall["precision@5"] == pytest.approx(2 / 15)
    assert c.new_overall["precision@5"] == pytest.approx(0.2)


def test_category_rows():
    base = report(
        "base",
        [
            q("q001", 1),
            q("q002", None, "paraphrase"),
            q("q003", 1, "paraphrase"),
        ],
    )
    new = report(
        "new",
        [
            q("q001", 1),
            q("q002", 2, "paraphrase"),
            q("q003", 1, "paraphrase"),
        ],
    )

    c = compare_reports(base, new)

    assert c.by_category["paraphrase"] == CategoryRow(
        n=2,
        base_hit3=0.5,
        new_hit3=1.0,
        base_mrr=0.5,
        new_mrr=0.75,
    )


def test_sign_test():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 0) == pytest.approx(0.0625)
    assert sign_test_p(0, 5) == pytest.approx(0.0625)
    assert sign_test_p(6, 0) == pytest.approx(0.03125)
    assert sign_test_p(3, 3) == 1.0
    assert sign_test_p(1, 5) == pytest.approx(0.21875)


def test_warnings_for_different_datasets_uncommitted_code_and_unreachable_evidence():
    base = report(
        "base",
        [q("q001", 1)],
        version="aaa111",
        config={"git_dirty": True},
    )
    new = report("new", [q("q001", 1)], version="bbb222", unreachable=2)

    text = " ".join(compare_reports(base, new).warnings)

    assert "datasets differ" in text
    assert "uncommitted" in text
    assert "unreachable" in text


def test_identical_settings_are_flagged_as_noise():
    base = report("a", [q("q001", 1)], git="c" * 40)
    new = report("b", [q("q001", 1)], git="c" * 40)

    assert any("noise" in warning for warning in compare_reports(base, new).warnings)


def test_config_changes_are_listed():
    base = report("base", [q("q001", 1)])
    new = report(
        "new",
        [q("q001", 1)],
        config={
            "retriever": "hybrid",
            "rerank": True,
            "git_dirty": True,
        },
    )

    changes = compare_reports(base, new).config_changes

    assert "retriever: vector -> hybrid" in changes
    assert "rerank: (not set) -> true" in changes
    assert not any(change.startswith("git_dirty") for change in changes)


def test_runs_without_common_questions_are_rejected():
    with pytest.raises(ValueError):
        compare_reports(
            report("a", [q("q001", 1)]),
            report("b", [q("q002", 1)]),
        )


def test_report_text_names_the_flips():
    base = report("base", [q("q001", None), q("q002", 1)])
    new = report("new", [q("q001", 2), q("q002", None)])

    text = format_comparison(compare_reports(base, new))

    assert "fixed 1" in text and "broken 1" in text
    assert "q001" in text and "q002" in text
    assert "miss -> 2" in text
    assert "1 -> miss" in text
    assert "p=" in text


def test_list_reports(tmp_path):
    save(
        tmp_path,
        "20261101-100000-baseline.json",
        report("baseline", [q("q001", 1), q("q002", 2)]),
    )
    save(
        tmp_path,
        "20261102-100000-hybrid.json",
        report("hybrid", [q("q001", 1)]),
    )
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")

    lines = list_reports(tmp_path)

    assert len(lines) == 2
    assert any(
        "baseline" in line and "n=2" in line and "kb-v2@aaa111" in line
        for line in lines
    )
    assert list_reports(tmp_path / "missing") == []