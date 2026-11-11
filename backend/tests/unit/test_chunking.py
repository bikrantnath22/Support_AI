import pytest

from app.ai.ingestion.chunking import ChunkingConfig, _SEPARATORS, _atomize, chunk_sections
from app.ai.ingestion.parsers import ParsedSection, parse_document

POLICY_MD = """# Refund Policy

Refunds are available within 30 days of purchase for annual plans.
Monthly plans can be cancelled at any time, but the current month is not refunded.

## How refunds are processed

Approved refunds are returned to the original payment method within 5 to 7 business days.
Refunds for payments made by bank transfer can take up to 10 business days.

## Failed payments

If a payment fails, the customer is notified by email and the account stays active for 3 days.
To fix a failed payment, update the card under Billing > Payment methods.
"""


def section(text, page=None, heading=None):
    return ParsedSection(text=text, page_number=page, heading=heading)


def chunks_of(text, size=100, overlap=0, **kwargs):
    config = ChunkingConfig(chunk_size=size, chunk_overlap=overlap, **kwargs)
    return list(chunk_sections([section(text)], config))


def shared_length(a: str, b: str) -> int:
    """Length of the longest ending of `a` that is also the beginning of `b`."""
    for k in range(min(len(a), len(b)), 0, -1):
        if a.endswith(b[:k]):
            return k
    return 0


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, -1), (100, 100), (100, 150)])
def test_config_rejects_invalid_values(size, overlap):
    with pytest.raises(ValueError):
        ChunkingConfig(chunk_size=size, chunk_overlap=overlap)


def test_short_section_becomes_one_chunk_with_metadata():
    text = "Refunds take 7 business days to process."
    result = list(chunk_sections([section(text, page=3, heading="Refunds")]))
    assert len(result) == 1
    c = result[0]
    assert (c.index, c.text, c.page_number, c.heading) == (0, text, 3, "Refunds")


def test_chunks_never_exceed_the_size_limit():
    text = " ".join(f"word{i}" for i in range(2000))
    for size, overlap in ((100, 0), (100, 30), (500, 100)):
        for c in chunks_of(text, size, overlap):
            assert len(c.text) <= size


def test_no_words_are_lost():
    words = [f"w{i}" for i in range(500)]
    got = set(" ".join(c.text for c in chunks_of(" ".join(words), 100, 20)).split())
    assert got == set(words)


def test_consecutive_chunks_overlap():
    result = chunks_of(" ".join(f"w{i}" for i in range(500)), 100, 20)
    assert len(result) > 3
    for a, b in zip(result, result[1:]):
        assert 0 < shared_length(a.text, b.text) <= 20


def test_zero_overlap_means_no_shared_text():
    result = chunks_of(" ".join(f"w{i}" for i in range(500)), 100, 0)
    assert len(result) > 3
    assert all(shared_length(a.text, b.text) == 0 for a, b in zip(result, result[1:]))


def test_paragraph_boundaries_are_preferred():
    paragraphs = [f"Paragraph {i} " + "x" * 45 for i in (1, 2, 3)]
    result = chunks_of("\n\n".join(paragraphs), 130, 0)
    assert [c.text for c in result] == [f"{paragraphs[0]}\n\n{paragraphs[1]}", paragraphs[2]]


def test_sentence_boundaries_are_preferred_inside_long_paragraphs():
    sentences = [f"Sentence number {i} ends here." for i in range(12)]
    result = chunks_of(" ".join(sentences), 100, 0)
    assert len(result) > 1
    assert all(c.text.endswith("here.") for c in result)
    assert all(len(c.text) <= 100 for c in result)


def test_text_without_separators_is_cut_at_the_size_limit():
    text = "a" * 250
    result = chunks_of(text, 100, 0)
    assert [len(c.text) for c in result] == [100, 100, 50]
    assert "".join(c.text for c in result) == text


@pytest.mark.parametrize(
    "text",
    [
        "One. Two? Three! Four; five, six seven\neight\n\nnine ten " * 30,
        "x" * 1000,
        "  leading and trailing  \n\n\n  odd   spacing, here.  " * 20,
    ],
)
def test_splitting_is_lossless(text):
    units = _atomize(text, 50, _SEPARATORS)
    assert "".join(units) == text
    assert all(len(u) <= 50 for u in units)


def test_metadata_and_indexes_across_sections():
    sections = [
        section("alpha " * 60, page=1),
        section("beta " * 60, page=2, heading="Second"),
    ]
    result = list(chunk_sections(sections, ChunkingConfig(chunk_size=100, chunk_overlap=20)))
    assert [c.index for c in result] == list(range(len(result)))
    page1 = [c for c in result if c.page_number == 1]
    page2 = [c for c in result if c.page_number == 2]
    assert len(page1) > 1 and len(page2) > 1
    assert len(page1) + len(page2) == len(result)
    assert all("beta" not in c.text for c in page1)
    assert all("alpha" not in c.text for c in page2)
    assert all(c.heading is None for c in page1)
    assert all(c.heading == "Second" for c in page2)


def test_tiny_sections_are_dropped_and_indexes_stay_consecutive():
    sections = [
        section("This page has a perfectly normal amount of text on it.", page=1),
        section("12", page=2),
        section("   ", page=3),
        section("Another normal page with enough words to be kept.", page=4),
    ]
    result = list(chunk_sections(sections))
    assert [(c.index, c.page_number) for c in result] == [(0, 1), (1, 4)]


def test_chunking_is_lazy_so_big_documents_never_sit_in_memory():
    consumed = []

    def source():
        for page in range(1, 1001):
            consumed.append(page)
            yield section(f"Page {page} has a reasonable amount of text for a chunk.", page=page)

    stream = chunk_sections(source())
    first = next(stream)
    assert first.page_number == 1
    assert consumed == [1]  # the other 999 pages were not read


def test_token_estimate_is_about_a_quarter_of_the_characters():
    text = ("word " * 20).strip()  # 99 characters
    c = chunks_of(text, 200, 0)[0]
    assert c.token_estimate == len(c.text) // 4 == 24
    tiny = chunks_of("a", 100, 0, min_chunk_chars=1)[0]
    assert tiny.token_estimate == 1


def test_chunking_parsed_markdown_keeps_headings(tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(POLICY_MD, encoding="utf-8")
    config = ChunkingConfig(chunk_size=300, chunk_overlap=50)
    result = list(chunk_sections(parse_document(path, "md"), config))

    assert all(len(c.text) <= 300 for c in result)
    assert [c.index for c in result] == list(range(len(result)))
    processed = next(c for c in result if "10 business days" in c.text)
    assert processed.heading == "How refunds are processed"
    failed = next(c for c in result if "update the card" in c.text)
    assert failed.heading == "Failed payments"