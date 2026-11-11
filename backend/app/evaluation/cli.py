"""Tools for the golden dataset.

    uv run python -m app.evaluation.cli validate
    uv run python -m app.evaluation.cli find "short-term disability"
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from app.core.config import ROOT_DIR
from app.evaluation.corpus import CORPUS_DIR, load_corpus, normalize
from app.evaluation.dataset import DatasetError, check_against_corpus, load_dataset

DEFAULT_DATASET = ROOT_DIR / "evaluation" / "datasets" / "kb-v1.jsonl"


def validate(args: argparse.Namespace) -> int:
    try:
        questions = load_dataset(Path(args.dataset))
    except DatasetError as e:
        print(f"{len(e.problems)} problem(s) in {args.dataset}:")
        for problem in e.problems:
            print(f"  - {problem}")
        return 1

    errors, warnings = check_against_corpus(questions, load_corpus(Path(args.corpus)))
    for warning in warnings:
        print(f"warning: {warning}")
    if errors:
        print(f"{len(errors)} problem(s) with the evidence:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(f"{len(questions)} questions OK; every gold quote was found in the corpus.")
    for title, counter in (
        ("category", Counter(q.category for q in questions)),
        ("behavior", Counter(q.expected_behavior for q in questions)),
        ("evidence file", Counter(g.file for q in questions for g in q.gold)),
    ):
        print(f"  by {title}: " + ", ".join(f"{k} {v}" for k, v in sorted(counter.items())))
    return 0


def find(args: argparse.Namespace) -> int:
    """Search the corpus the way quotes are matched, to help write new questions."""
    needle = normalize(args.text)
    shown = 0
    for file, sections in load_corpus(Path(args.corpus)).items():
        for s in sections:
            pos = s.normalized.find(needle)
            if pos == -1:
                continue
            where = f"page {s.page}" if s.page is not None else (s.heading or "-")
            start = max(0, pos - 120)
            end = min(len(s.normalized), pos + len(needle) + 120)
            print(f"{file} | {where}\n  ...{s.normalized[start:end]}...\n")
            shown += 1
            if shown >= args.limit:
                return 0
    if shown == 0:
        print("no matches")
        return 1
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles choke on odd characters
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check the dataset against the corpus")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--corpus", default=str(CORPUS_DIR))
    p.set_defaults(func=validate)

    p = sub.add_parser("find", help="search the corpus for a phrase")
    p.add_argument("text")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--corpus", default=str(CORPUS_DIR))
    p.set_defaults(func=find)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())