"""Pick random prose sentences from a paged document, as starting points for new questions."""

import random
import re
from dataclasses import dataclass

from app.evaluation.corpus import CorpusSection

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
MIN_CHARS, MAX_CHARS, MIN_WORDS = 60, 300, 9
MIN_LETTER_SHARE = 0.75  # filters out numbers, schedules and reference lists


@dataclass(frozen=True)
class Candidate:
    file: str
    page: int | None
    heading: str | None
    sentence: str


def candidate_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    found = []
    for sentence in _SENTENCE_SPLIT.split(flat):
        sentence = sentence.strip()
        letters = sum(ch.isalpha() for ch in sentence)
        if (
            MIN_CHARS <= len(sentence) <= MAX_CHARS
            and len(sentence.split()) >= MIN_WORDS
            and sentence.endswith((".", "!", "?"))
            and letters / len(sentence) >= MIN_LETTER_SHARE
        ):
            found.append(sentence)
    return found


def sample_candidates(
    corpus: dict[str, list[CorpusSection]], file: str, count: int, seed: int
) -> list[Candidate]:
    """One sentence from each of `count` random pages that hold real prose, in page order."""
    rng = random.Random(seed)
    pool = []
    for section in corpus[file]:
        sentences = candidate_sentences(section.text)
        if len(sentences) >= 2:  # skip contents pages, forms and tables
            pool.append((section, sentences))
    rng.shuffle(pool)
    picks = [
        Candidate(s.file, s.page, s.heading, rng.choice(sentences)) for s, sentences in pool[:count]
    ]
    return sorted(picks, key=lambda c: c.page or 0)