"""Turn uploaded files into clean text sections.

Every parser is a generator: it yields one section at a time (a PDF page, a Markdown
section, a block of a Word document), so a 1,000-page file never has to sit in memory.
"""

import logging
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SECTION_TARGET_CHARS = 20_000  # text/Word blocks are cut at a paragraph break after this size


class ParseError(Exception):
    """The file could not be turned into text."""


class NoTextFound(ParseError):
    """The file was readable but contains no text (for example a scanned PDF)."""


@dataclass(frozen=True)
class ParsedSection:
    text: str
    page_number: int | None = None  # 1-based; None for formats without fixed pages
    heading: str | None = None


# ---------- cleaning ----------

_INVISIBLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b-\u200d\ufeff]")
_HYPHEN_BREAK = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw)       # ligatures like "fi" become "fi"
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", text)                 # NUL, control chars, soft hyphens
    text = _HYPHEN_BREAK.sub("", text)              # "proc-\nessed" -> "processed"
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES.sub("\n\n", text)           # keep paragraph breaks, drop the rest
    return text.strip()


# ---------- TXT and Markdown ----------

_MD_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")


def _section(lines: list[str], heading: str | None) -> ParsedSection | None:
    text = clean_text("".join(lines))
    return ParsedSection(text=text, heading=heading) if text else None


def _has_body(lines: list[str]) -> bool:
    return any(ln.strip() and not _MD_HEADING.match(ln.rstrip("\n")) for ln in lines)


def _iter_text_file(path: Path, markdown: bool) -> Iterator[ParsedSection]:
    heading: str | None = None
    block_heading: str | None = None
    in_fence = False
    lines: list[str] = []
    size = 0
    yielded = 0

    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if markdown and line.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
            elif markdown and not in_fence:
                match = _MD_HEADING.match(line.rstrip("\n"))
                if match:
                    # A heading with no text under it yet (a parent heading) stays attached to
                    # the next section instead of becoming a tiny section of its own.
                    if _has_body(lines):
                        section = _section(lines, block_heading)
                        if section:
                            yielded += 1
                            yield section
                        lines, size = [], 0
                    heading = block_heading = match.group(2).strip()
                    lines.append(line)
                    size += len(line)
                    continue

            if not lines:
                block_heading = heading
            lines.append(line)
            size += len(line)

            if size >= SECTION_TARGET_CHARS and not line.strip():
                section = _section(lines, block_heading)
                if section:
                    yielded += 1
                    yield section
                lines, size = [], 0

    section = _section(lines, block_heading)
    if section:
        yielded += 1
        yield section
    if yielded == 0:
        raise NoTextFound("The file contains no text")


# ---------- PDF ----------


def _iter_pdf(path: Path, skipped_pages: list[int] | None = None) -> Iterator[ParsedSection]:
    try:
        reader = PdfReader(path, strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("PDF is password-protected and cannot be read")
        total = len(reader.pages)
    except ParseError:
        raise
    except Exception as e:
        raise ParseError("PDF could not be read; it may be corrupt or encrypted") from e

    yielded = 0
    for number in range(1, total + 1):
        try:
            raw = reader.pages[number - 1].extract_text() or ""
        except Exception:
            logger.warning("Skipping unreadable page %d of %s", number, path.name)
            if skipped_pages is not None:
                skipped_pages.append(number)
            continue
        text = clean_text(raw)
        if text:
            yielded += 1
            yield ParsedSection(text=text, page_number=number)

    if yielded == 0:
        raise NoTextFound(
            "No extractable text found. The PDF may be a scan; OCR is not supported yet"
        )


# ---------- DOCX ----------


def _style_name(paragraph: Paragraph) -> str:
    try:
        return paragraph.style.name or ""
    except Exception:
        return ""


def _table_lines(table: Table) -> list[str]:
    lines: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            value = cell.text.strip().replace("\n", " ")
            if value and (not cells or cells[-1] != value):  # merged cells repeat their text
                cells.append(value)
        if cells:
            lines.append(" | ".join(cells))
    return lines


def _docx_section(parts: list[str], heading: str | None) -> ParsedSection | None:
    text = clean_text("\n".join(parts))
    return ParsedSection(text=text, heading=heading) if text else None


def _iter_docx(path: Path) -> Iterator[ParsedSection]:
    try:
        doc = Document(str(path))
    except Exception as e:
        raise ParseError("DOCX could not be read; it may be corrupt") from e

    heading: str | None = None
    block_heading: str | None = None
    parts: list[str] = []
    size = 0
    has_body = False
    yielded = 0

    for block in doc.iter_inner_content():  # paragraphs and tables, in document order
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            if _style_name(block).startswith(("Heading", "Title")):
                if has_body:
                    section = _docx_section(parts, block_heading)
                    if section:
                        yielded += 1
                        yield section
                    parts, size, has_body = [], 0, False
                heading = block_heading = text
                parts.append(text)
                size += len(text)
                continue
            new_lines = [text]
        elif isinstance(block, Table):
            new_lines = _table_lines(block)
            if not new_lines:
                continue
        else:
            continue

        if not parts:
            block_heading = heading
        parts.extend(new_lines)
        size += sum(len(ln) for ln in new_lines)
        has_body = True

        if size >= SECTION_TARGET_CHARS:
            section = _docx_section(parts, block_heading)
            if section:
                yielded += 1
                yield section
            parts, size, has_body = [], 0, False

    section = _docx_section(parts, block_heading)
    if section:
        yielded += 1
        yield section
    if yielded == 0:
        raise NoTextFound("The document contains no text")


# ---------- public entry point ----------


def parse_document(
    path: Path, file_type: str, skipped_pages: list[int] | None = None
) -> Iterator[ParsedSection]:
    """Yield the file's text one section at a time. Raises ParseError on unreadable files."""
    if file_type == "pdf":
        return _iter_pdf(path, skipped_pages)
    if file_type == "docx":
        return _iter_docx(path)
    if file_type == "txt":
        return _iter_text_file(path, markdown=False)
    if file_type == "md":
        return _iter_text_file(path, markdown=True)
    raise ParseError(f"Unsupported file type: {file_type}")