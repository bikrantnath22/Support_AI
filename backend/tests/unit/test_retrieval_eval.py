import uuid

from app.evaluation.dataset import GoldEvidence, GoldQuestion
from app.evaluation.retrieval_eval import (
    RetrievalEvaluation,
    Retrieved,
    evaluate_retrieval,
    make_chunk,
    relevant_chunk_ids,
)

REFUND = make_chunk(
    uuid.uuid4(),
    "refunds.md",
    None,
    "How refunds are processed",
    "## How refunds are processed\n\nApproved refunds are returned to the original payment "
    "method within 5 to 7 business days.\nRefunds for payments made by bank transfer can take "
    "up to 10 business days.",
)
FAILED = make_chunk(
    uuid.uuid4(),
    "refunds.md",
    None,
    "Failed payments",
    "## Failed payments\n\nIf a payment fails, the customer is notified by email and the account "
    "stays active for 3 days.\nTo fix a failed payment, update the card under Billing > "
    "Payment methods.",
)
SHIPPING = make_chunk(
    uuid.uuid4(),
    "shipping.md",
    None,
    "Shipping",
    "Standard delivery takes 5 to 7 business days. Express delivery takes 2 business days.",
)
PDF3 = make_chunk(
    uuid.uuid4(),
    "manual.pdf",
    3,
    None,
    "Employees may carry over at most 80 hours of leave into the next year.",
)
PDF4 = make_chunk(
    uuid.uuid4(),
    "manual.pdf",
    4,
    None,
    "Employees may carry over at most 80 hours of leave into the next year.",
)
CHUNKS = [REFUND, FAILED, SHIPPING, PDF3, PDF4]

REFUND_QUOTE = "Approved refunds are returned to the original payment method"


def ev(file, quote, page=None):
    return {"file": file, "quote": quote, "page": page}


def gq(qid, text, gold, category="direct", behavior="answer"):
    data = {
        "id": qid,
        "question": text,
        "category": category,
        "expected_behavior": behavior,
        "gold": gold,
    }
    if behavior == "answer":
        data["reference_answer"] = "x"
    return GoldQuestion.model_validate(data)


def retriever_for(mapping):
    def retrieve(question):
        return [
            Retrieved(chunk.id, score)
            for chunk, score in mapping[question]
        ]

    return retrieve


# ---------- which chunks count as holding the evidence ----------


def test_finds_the_chunk_that_holds_the_quote():
    evidence = GoldEvidence(
        file="refunds.md",
        quote="approved refunds are returned to the ORIGINAL payment method",
    )
    assert relevant_chunk_ids(evidence, CHUNKS) == {REFUND.id}


def test_quote_in_another_file_does_not_count():
    evidence = GoldEvidence(
        file="refunds.md",
        quote="Express delivery takes 2 business days",
    )
    assert relevant_chunk_ids(evidence, CHUNKS) == set()


def test_page_must_match():
    quote = "Employees may carry over at most 80 hours of leave"
    assert relevant_chunk_ids(
        GoldEvidence(file="manual.pdf", quote=quote, page=3),
        CHUNKS,
    ) == {PDF3.id}
    assert relevant_chunk_ids(
        GoldEvidence(file="manual.pdf", quote=quote, page=4),
        CHUNKS,
    ) == {PDF4.id}
    assert relevant_chunk_ids(
        GoldEvidence(file="manual.pdf", quote=quote, page=5),
        CHUNKS,
    ) == set()


def test_quote_split_by_a_chunk_boundary_matches_the_larger_part():
    quote = (
        "Approved refunds are returned to the original payment method "
        "within 5 to 7 business days."
    )
    first = make_chunk(
        uuid.uuid4(),
        "refunds.md",
        None,
        None,
        "Intro text. Approved refunds are returned to the original payment method",
    )
    second = make_chunk(
        uuid.uuid4(),
        "refunds.md",
        None,
        None,
        "within 5 to 7 business days. More text.",
    )
    evidence = GoldEvidence(file="refunds.md", quote=quote)
    assert relevant_chunk_ids(evidence, [first, second]) == {first.id}


def test_quote_with_only_a_sliver_is_unreachable():
    quote = (
        "Approved refunds are returned to the original payment method "
        "within 5 to 7 business days."
    )
    sliver = make_chunk(
        uuid.uuid4(),
        "refunds.md",
        None,
        None,
        "business days.",
    )
    assert relevant_chunk_ids(
        GoldEvidence(file="refunds.md", quote=quote),
        [sliver],
    ) == set()


# ---------- scoring a retriever ----------


def test_perfect_evidence_ranking_reports_precision_for_returned_chunks():
    questions = [
        gq(
            "q001",
            "How are refunds paid out?",
            [ev("refunds.md", REFUND_QUOTE)],
        ),
        gq(
            "q002",
            "How long is express delivery?",
            [ev("shipping.md", "Express delivery takes 2 business days")],
            category="detail",
        ),
    ]
    retriever = retriever_for(
        {
            "How are refunds paid out?": [
                (REFUND, 0.8),
                (FAILED, 0.5),
            ],
            "How long is express delivery?": [
                (SHIPPING, 0.9),
                (REFUND, 0.4),
            ],
        }
    )
    summary = evaluate_retrieval(questions, CHUNKS, retriever).summary()

    assert summary["questions_scored"] == 2
    assert set(summary["by_category"]) == {"direct", "detail"}

    # Each query returns one relevant chunk. Precision uses the requested k
    # as its denominator, even though these test rankings contain only 2 chunks.
    assert summary["overall"]["precision@5"] == 0.2
    assert summary["overall"]["precision@10"] == 0.1

    for name, value in summary["overall"].items():
        if name not in {"precision@5", "precision@10"}:
            assert value == 1.0


def test_correct_chunk_at_rank_two():
    question = gq(
        "q001",
        "How are refunds paid out?",
        [ev("refunds.md", REFUND_QUOTE)],
    )
    retriever = retriever_for(
        {
            "How are refunds paid out?": [
                (FAILED, 0.7),
                (REFUND, 0.6),
            ]
        }
    )
    result = evaluate_retrieval([question], CHUNKS, retriever).results[0]

    assert result.first_ranks == [2]
    assert result.metrics["hit@1"] == 0.0
    assert result.metrics["hit@3"] == 1.0
    assert result.metrics["precision@5"] == 0.2
    assert result.metrics["precision@10"] == 0.1
    assert result.metrics["mrr@10"] == 0.5


def test_total_miss_is_reported_with_what_ranked_instead():
    question = gq(
        "q001",
        "How are refunds paid out?",
        [ev("refunds.md", REFUND_QUOTE)],
    )
    retriever = retriever_for(
        {
            "How are refunds paid out?": [
                (SHIPPING, 0.6),
                (FAILED, 0.5),
            ]
        }
    )
    evaluation = evaluate_retrieval([question], CHUNKS, retriever)

    assert [result.id for result in evaluation.misses] == ["q001"]
    result = evaluation.results[0]
    assert result.metrics["hit@10"] == 0.0
    assert result.metrics["precision@5"] == 0.0
    assert result.metrics["precision@10"] == 0.0
    assert result.first_ranks == [None]
    assert result.top[0]["file"] == "shipping.md"
    assert result.top[0]["preview"].startswith("Standard delivery")
    assert "refunds.md" in result.expected[0]


def test_only_the_first_ten_results_count_and_are_saved():
    question = gq(
        "q001",
        "How are refunds paid out?",
        [ev("refunds.md", REFUND_QUOTE)],
    )

    def retriever(_):
        return [
            Retrieved(uuid.uuid4(), 0.5)
            for _ in range(11)
        ] + [Retrieved(REFUND.id, 0.4)]

    result = evaluate_retrieval([question], CHUNKS, retriever).results[0]

    assert result.metrics["hit@10"] == 0.0
    assert result.metrics["precision@10"] == 0.0
    assert result.first_ranks == [None]
    assert len(result.top) == 10
    assert result.top[0]["file"] is None


def test_questions_without_reachable_evidence_are_skipped():
    def retriever(_):
        raise AssertionError(
            "must not search for a question that cannot be scored"
        )

    question = gq(
        "q001",
        "Where is the ghost policy kept?",
        [ev("ghost.md", "This quote exists in no ingested file")],
    )
    evaluation = evaluate_retrieval([question], CHUNKS, retriever)

    assert evaluation.results == []
    assert evaluation.skipped == ["q001"]
    assert evaluation.unreachable == [
        {
            "question": "q001",
            "file": "ghost.md",
            "page": None,
            "quote": "This quote exists in no ingested file",
        }
    ]


def test_multi_evidence_question_keeps_its_reachable_evidence():
    question = gq(
        "q001",
        "How are refunds paid out?",
        [
            ev("refunds.md", REFUND_QUOTE),
            ev("ghost.md", "This quote exists in no ingested file"),
        ],
        category="multi_evidence",
    )
    retriever = retriever_for(
        {"How are refunds paid out?": [(REFUND, 0.8)]}
    )
    evaluation = evaluate_retrieval([question], CHUNKS, retriever)

    assert evaluation.results[0].n_evidence == 1
    assert evaluation.results[0].metrics["hit@1"] == 1.0
    assert evaluation.results[0].metrics["precision@5"] == 0.2
    assert evaluation.results[0].metrics["precision@10"] == 0.1
    assert len(evaluation.unreachable) == 1
    assert evaluation.skipped == []


def test_non_answer_questions_are_not_scored_but_top_scores_are_kept():
    questions = [
        gq(
            "q001",
            "How are refunds paid out?",
            [ev("refunds.md", REFUND_QUOTE)],
        ),
        gq(
            "q002",
            "Do you offer student discounts?",
            [],
            category="unanswerable",
            behavior="abstain",
        ),
        gq(
            "q003",
            "I want to talk to a real person.",
            [],
            category="needs_human",
            behavior="escalate",
        ),
    ]
    retriever = retriever_for(
        {
            "How are refunds paid out?": [(REFUND, 0.80)],
            "Do you offer student discounts?": [
                (SHIPPING, 0.55),
                (FAILED, 0.50),
            ],
            "I want to talk to a real person.": [(FAILED, 0.40)],
        }
    )
    summary = evaluate_retrieval(questions, CHUNKS, retriever).summary()

    assert summary["questions_scored"] == 1
    assert summary["top1_score_median"] == {
        "answer": 0.8,
        "abstain": 0.55,
        "escalate": 0.4,
    }


def test_category_averages_include_precision():
    questions = [
        gq(
            "q001",
            "How are refunds paid out?",
            [ev("refunds.md", REFUND_QUOTE)],
        ),
        gq(
            "q002",
            "What happens when a payment fails?",
            [
                ev(
                    "refunds.md",
                    "update the card under Billing > Payment methods",
                )
            ],
        ),
    ]
    retriever = retriever_for(
        {
            "How are refunds paid out?": [
                (REFUND, 0.8),
                (FAILED, 0.5),
            ],
            "What happens when a payment fails?": [
                (REFUND, 0.7),
                (FAILED, 0.6),
            ],
        }
    )
    row = evaluate_retrieval(
        questions, CHUNKS, retriever
    ).summary()["by_category"]["direct"]

    assert row["n"] == 2
    assert row["hit@1"] == 0.5
    assert row["hit@3"] == 1.0
    assert row["precision@5"] == 0.2
    assert row["precision@10"] == 0.1
    assert row["mrr@10"] == 0.75


def test_empty_evaluation_summarizes_without_errors():
    assert RetrievalEvaluation().summary() == {
        "questions_scored": 0,
        "questions_skipped": 0,
        "evidences_unreachable": 0,
        "overall": {},
        "by_category": {},
        "top1_score_median": {
            "answer": None,
            "abstain": None,
            "escalate": None,
        },
    }