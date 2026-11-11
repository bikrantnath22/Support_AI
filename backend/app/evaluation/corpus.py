"""The documents the golden dataset is written against.

Parsed with the same parsers as ingestion, so a quote found here is text the pipeline can read.
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from app.ai.ingestion.parsers import parse_document
from app.core.config import ROOT_DIR

CORPUS_DIR = ROOT_DIR / "evaluation" / "corpus"
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}

_PUNCTUATION = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)


def normalize(text: str) -> str:
    """Lowercase, straighten quotes and dashes, collapse whitespace. Used to compare quotes."""
    text = unicodedata.normalize("NFKC", text).translate(_PUNCTUATION).lower()
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class CorpusSection:
    file: str
    page: int | None
    heading: str | None
    text: str
    normalized: str


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> dict[str, list[CorpusSection]]:
    """Parse every supported file in the folder. Keys are file names."""
    corpus: dict[str, list[CorpusSection]] = {}
    for path in sorted(corpus_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        file_type = path.suffix.lower().lstrip(".")
        corpus[path.name] = [
            CorpusSection(path.name, s.page_number, s.heading, s.text, normalize(s.text))
            for s in parse_document(path, file_type)
        ]
    return corpus