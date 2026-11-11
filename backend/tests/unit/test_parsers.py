import io

import pytest
from docx import Document
from pypdf import PageObject, PdfReader, PdfWriter

from app.ai.ingestion import parsers
from app.ai.ingestion.parsers import NoTextFound, ParseError, clean_text, parse_document

SAMPLE_MD = """# Refund Policy

Refunds are available within 30 days of purchase for annual plans.
Monthly plans can be cancelled at any time, but the current month is not refunded.

## How refunds are processed

Approved refunds are returned to the original payment method within 5 to 7 business days.
Refunds for payments made by bank transfer can take up to 10 business days.

## Failed payments

If a payment fails, the customer is notified by email and the account stays active for 3 days.
To fix a failed payment, update the card under Billing > Payment methods.
"""


def make_pdf(pages: list[str]) -> bytes:
    """Build a small real PDF with one line of text per page (no extra libraries needed)."""
    n = len(pages)
    page_ids = [4 + 2 * i for i in range(n)]
    content_ids = [5 + 2 * i for i in range(n)]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)

    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for cid, text in zip(content_ids, pages):
        objs.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {cid} 0 R "
                "/Resources << /Font << /F1 3 0 R >> >> >>"
            ).encode()
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out


# ---------- clean_text ----------


def test_clean_text_removes_nul_control_and_invisible_characters():
    assert clean_text("a\x00b\x07c\u00add\u200be") == "abcde"


def test_clean_text_joins_words_split_by_a_line_break_hyphen():
    assert clean_text("The refund was proc-\nessed and well-known.") == (
        "The refund was processed and well-known."
    )


def test_clean_text_normalizes_ligatures_and_spaces():
    assert clean_text("\ufb01ne  \t print") == "fine print"


def test_clean_text_keeps_paragraph_breaks():
    assert clean_text("first line\n\n\n\n second paragraph") == "first line\n\nsecond paragraph"


def test_clean_text_of_blank_input_is_empty():
    assert clean_text("  \n\n \t") == ""


# ---------- Markdown ----------


def test_markdown_is_split_by_heading_with_heading_metadata(tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(SAMPLE_MD, encoding="utf-8")

    sections = list(parse_document(path, "md"))
    assert [s.heading for s in sections] == [
        "Refund Policy",
        "How refunds are processed",
        "Failed payments",
    ]
    assert all(s.page_number is None for s in sections)
    assert "10 business days" in sections[1].text
    assert "3 days" in sections[2].text


def test_markdown_parent_heading_joins_the_next_section(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# Guide\n\n## Setup\n\nInstall it.\n", encoding="utf-8")

    sections = list(parse_document(path, "md"))
    assert len(sections) == 1
    assert sections[0].heading == "Setup"
    assert sections[0].text.startswith("# Guide")
    assert "Install it." in sections[0].text


def test_markdown_hash_lines_inside_code_fences_are_not_headings(tmp_path):
    path = tmp_path / "code.md"
    path.write_text("# Title\n\ntext\n\n```bash\n# not a heading\nls\n```\n", encoding="utf-8")

    sections = list(parse_document(path, "md"))
    assert len(sections) == 1
    assert sections[0].heading == "Title"
    assert "# not a heading" in sections[0].text


def test_long_text_is_cut_at_paragraph_breaks(tmp_path, monkeypatch):
    monkeypatch.setattr(parsers, "SECTION_TARGET_CHARS", 100)
    paragraphs = [f"Paragraph {i} " + "word " * 10 for i in range(10)]
    path = tmp_path / "long.txt"
    path.write_text("\n\n".join(paragraphs), encoding="utf-8")

    sections = list(parse_document(path, "txt"))
    assert len(sections) > 1
    assert all(len(s.text) < 400 for s in sections)
    combined = "\n".join(s.text for s in sections)
    positions = [combined.index(f"Paragraph {i} ") for i in range(10)]
    assert positions == sorted(positions)  # nothing lost, nothing reordered


# ---------- TXT ----------


def test_txt_single_block(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("Hello world\n\nSecond paragraph", encoding="utf-8")
    sections = list(parse_document(path, "txt"))
    assert [(s.text, s.heading, s.page_number) for s in sections] == [
        ("Hello world\n\nSecond paragraph", None, None)
    ]


def test_txt_whitespace_only_has_no_text(tmp_path):
    path = tmp_path / "blank.txt"
    path.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(NoTextFound):
        list(parse_document(path, "txt"))


def test_txt_byte_order_mark_is_removed(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfHello")
    assert list(parse_document(path, "txt"))[0].text == "Hello"


def test_txt_nul_bytes_are_stripped_because_postgres_rejects_them(tmp_path):
    path = tmp_path / "nul.txt"
    path.write_bytes(b"hello\x00world")  # valid UTF-8, so the upload check lets it through
    assert list(parse_document(path, "txt"))[0].text == "helloworld"


# ---------- DOCX ----------


def test_docx_headings_paragraphs_and_tables_stay_in_order(tmp_path):
    doc = Document()
    doc.add_heading("Billing", level=1)
    doc.add_paragraph("Invoices are sent monthly.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Plan"
    table.cell(0, 1).text = "Price"
    table.cell(1, 0).text = "Pro"
    table.cell(1, 1).text = "$20"
    doc.add_heading("Refunds", level=1)
    doc.add_paragraph("Refunds take 7 days.")
    path = tmp_path / "guide.docx"
    doc.save(path)

    sections = list(parse_document(path, "docx"))
    assert [s.heading for s in sections] == ["Billing", "Refunds"]
    assert all(s.page_number is None for s in sections)
    first = sections[0].text
    assert first.index("Invoices are sent monthly.") < first.index("Plan | Price") < first.index("Pro | $20")
    assert "Refunds take 7 days." in sections[1].text


def test_docx_that_is_corrupt_is_rejected(tmp_path):
    path = tmp_path / "bad.docx"
    path.write_bytes(b"PK\x03\x04 this is not a real document")
    with pytest.raises(ParseError):
        list(parse_document(path, "docx"))


def test_docx_without_text_has_no_text(tmp_path):
    path = tmp_path / "empty.docx"
    Document().save(path)
    with pytest.raises(NoTextFound):
        list(parse_document(path, "docx"))


# ---------- PDF ----------


def test_pdf_yields_one_section_per_page_with_page_numbers(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf(["Refunds are processed within 7 days.", "", "Monthly plans can be cancelled."]))

    sections = list(parse_document(path, "pdf"))
    assert [s.page_number for s in sections] == [1, 3]  # the empty page 2 is skipped
    assert "Refunds are processed within 7 days" in sections[0].text
    assert "Monthly plans" in sections[1].text
    assert all(s.heading is None for s in sections)

def test_pdf_reports_pages_that_could_not_be_read(tmp_path, monkeypatch):
    path = tmp_path / "three.pdf"
    path.write_bytes(make_pdf(["First page text.", "Second page text.", "Third page text."]))
    original = PageObject.extract_text
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("cannot decode this page")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PageObject, "extract_text", flaky)
    skipped: list[int] = []
    sections = list(parse_document(path, "pdf", skipped_pages=skipped))
    assert skipped == [2]
    assert [s.page_number for s in sections] == [1, 3]


def test_pdf_with_many_pages_streams_in_order(tmp_path):
    path = tmp_path / "big.pdf"
    path.write_bytes(make_pdf([f"Page number {i}" for i in range(1, 201)]))

    stream = parse_document(path, "pdf")
    first = next(stream)  # a generator: the first page arrives before the rest are read
    assert (first.page_number, first.text) == (1, "Page number 1")

    rest = list(stream)
    assert [s.page_number for s in rest] == list(range(2, 201))
    assert rest[-1].text == "Page number 200"


def test_pdf_without_a_text_layer_has_no_text(tmp_path):
    path = tmp_path / "scan.pdf"
    path.write_bytes(make_pdf(["", ""]))
    with pytest.raises(NoTextFound, match="scan"):
        list(parse_document(path, "pdf"))


def test_corrupt_pdf_is_rejected(tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"%PDF-1.4\ngarbage that is not a pdf")
    with pytest.raises(ParseError):
        list(parse_document(path, "pdf"))


def test_pdf_with_only_an_owner_password_still_parses(tmp_path):
    reader = PdfReader(io.BytesIO(make_pdf(["Hello from an encrypted file"])))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt(user_password="", owner_password="owner", algorithm="AES-256")
    buffer = io.BytesIO()
    writer.write(buffer)
    path = tmp_path / "owner-only.pdf"
    path.write_bytes(buffer.getvalue())

    sections = list(parse_document(path, "pdf"))
    assert "Hello from an encrypted file" in sections[0].text


def test_pdf_with_a_user_password_is_rejected(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.encrypt(user_password="secret", algorithm="AES-256")
    buffer = io.BytesIO()
    writer.write(buffer)
    path = tmp_path / "locked.pdf"
    path.write_bytes(buffer.getvalue())

    with pytest.raises(ParseError, match="password"):
        list(parse_document(path, "pdf"))


# ---------- dispatch ----------


def test_unsupported_type_is_rejected(tmp_path):
    path = tmp_path / "a.exe"
    path.write_bytes(b"x")
    with pytest.raises(ParseError):
        list(parse_document(path, "exe"))