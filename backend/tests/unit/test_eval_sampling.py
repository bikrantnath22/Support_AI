from app.evaluation.corpus import CorpusSection, normalize
from app.evaluation.sampling import candidate_sentences, sample_candidates

PROSE = (
    "Employees must submit the leave request form to their supervisor at least five days in advance. "
    "The supervisor will review the request and respond within three working days."
)


def make_corpus(pages: int, extra: dict[int, str] | None = None) -> dict[str, list[CorpusSection]]:
    texts = {
        page: (
            f"Employees on page {page} must submit the form to their supervisor in advance. "
            f"The supervisor on page {page} will respond to the request within three days."
        )
        for page in range(1, pages + 1)
    }
    texts.update(extra or {})
    return {
        "manual.pdf": [
            CorpusSection("manual.pdf", page, None, text, normalize(text))
            for page, text in sorted(texts.items())
        ]
    }


def test_candidates_are_complete_prose_sentences():
    assert candidate_sentences(PROSE) == [
        "Employees must submit the leave request form to their supervisor at least five days in advance.",
        "The supervisor will review the request and respond within three working days.",
    ]


def test_short_numeric_and_unfinished_lines_are_skipped():
    junk = (
        "Section 5-15 5.30 Revised 05-2022\n\nShort sentence here.\n\n"
        + " ".join(str(n) for n in range(1, 31))
        + "."
    )
    assert candidate_sentences(junk) == []
    assert candidate_sentences(
        "This line has plenty of words but never ends with punctuation of any kind at all"
    ) == []


def test_very_long_sentences_are_skipped():
    assert candidate_sentences("word " * 100 + "end.") == []


def test_sampling_is_reproducible_and_sorted_by_page():
    corpus = make_corpus(30)
    picks = sample_candidates(corpus, "manual.pdf", 5, seed=1)
    assert picks == sample_candidates(corpus, "manual.pdf", 5, seed=1)
    pages = [c.page for c in picks]
    assert pages == sorted(pages)
    assert len(set(pages)) == 5


def test_different_seeds_pick_different_pages():
    corpus = make_corpus(50)
    first = [c.page for c in sample_candidates(corpus, "manual.pdf", 5, seed=1)]
    second = [c.page for c in sample_candidates(corpus, "manual.pdf", 5, seed=2)]
    assert first != second


def test_pages_without_prose_are_skipped():
    corpus = make_corpus(3, extra={99: "Contents 1 2 3"})
    picks = sample_candidates(corpus, "manual.pdf", 10, seed=1)
    assert sorted(c.page for c in picks) == [1, 2, 3]


def test_every_candidate_is_a_quote_the_validator_will_find():
    corpus = make_corpus(20)
    by_page = {s.page: s.normalized for s in corpus["manual.pdf"]}
    for c in sample_candidates(corpus, "manual.pdf", 8, seed=3):
        assert normalize(c.sentence) in by_page[c.page]