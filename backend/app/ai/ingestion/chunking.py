"""Cut parsed sections into overlapping chunks for embedding.

Streaming: sections are consumed one at a time and chunks are yielded one at a time.
Chunks never cross a section boundary, so each chunk keeps an exact page or heading.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from app.ai.ingestion.parsers import ParsedSection

# Tried in this order: paragraph, line, sentence, clause, word.
_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 1000       # maximum characters per chunk (about 250 tokens)
    chunk_overlap: int = 150     # characters repeated from the end of the previous chunk
    min_chunk_chars: int = 30    # sections shorter than this (page numbers etc.) are dropped

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")
        if self.min_chunk_chars < 0:
            raise ValueError("min_chunk_chars cannot be negative")


@dataclass(frozen=True)
class Chunk:
    index: int                   # position in the document, 0-based and consecutive
    text: str
    page_number: int | None
    heading: str | None
    token_estimate: int


def _split_keep(text: str, sep: str) -> list[str]:
    """Split on sep but keep it at the end of each piece, so joining the pieces gives the text back."""
    parts = text.split(sep)
    units = [part + sep for part in parts[:-1]] + [parts[-1]]
    return [u for u in units if u]


def _atomize(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    """Break text into units of at most `size` characters, preferring the highest-level separator.

    Lossless: "".join(result) == text.
    """
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(separators):
        if sep in text:
            units: list[str] = []
            for unit in _split_keep(text, sep):
                if len(unit) <= size:
                    units.append(unit)
                else:
                    units.extend(_atomize(unit, size, separators[i + 1:]))
            return units
    return [text[i:i + size] for i in range(0, len(text), size)]  # no separator left: hard cut


def _pack(units: list[str], size: int, overlap: int) -> list[str]:
    """Greedily pack units into chunks of at most `size`, each starting with the previous tail."""
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in units:
        if current and length + len(unit) > size:
            chunks.append("".join(current))
            while current and (length > overlap or length + len(unit) > size):
                length -= len(current.pop(0))
        current.append(unit)
        length += len(unit)
    if current:
        chunks.append("".join(current))
    return chunks


def chunk_sections(
    sections: Iterable[ParsedSection], config: ChunkingConfig | None = None
) -> Iterator[Chunk]:
    config = config or ChunkingConfig()
    index = 0
    for section in sections:
        if len(section.text.strip()) < config.min_chunk_chars:
            continue
        units = _atomize(section.text, config.chunk_size, _SEPARATORS)
        for piece in _pack(units, config.chunk_size, config.chunk_overlap):
            text = piece.strip()
            if not text:
                continue
            yield Chunk(
                index=index,
                text=text,
                page_number=section.page_number,
                heading=section.heading,
                token_estimate=max(1, len(text) // 4),
            )
            index += 1