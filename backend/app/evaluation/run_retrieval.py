"""Run the retrieval evaluation against the real database and the real Qdrant collection.

    uv run python -m app.evaluation.run_retrieval --name baseline-vector
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import QdrantClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.ingestion.embeddings import embed_query
from app.ai.ingestion.vector_store import get_client, search_vectors
from app.core.config import ROOT_DIR, settings
from app.db.sync_session import SyncSessionLocal
from app.evaluation.dataset import load_dataset
from app.evaluation.retrieval_eval import (
    DEPTH,
    METRIC_NAMES,
    ChunkRecord,
    RetrievalEvaluation,
    Retrieved,
    Retriever,
    evaluate_retrieval,
    make_chunk,
)
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk
from app.models.eval_run import EvalRun, EvalStatus

DEFAULT_DATASET = ROOT_DIR / "evaluation" / "datasets" / "kb-v1.jsonl"
REPORTS_DIR = ROOT_DIR / "evaluation" / "reports"


@dataclass
class RunOutcome:
    run: EvalRun
    evaluation: RetrievalEvaluation
    report_path: Path


def load_chunks(session: Session) -> list[ChunkRecord]:
    """Every chunk of every document that is ready to be searched."""
    rows = session.execute(
        select(
            DocumentChunk.id,
            Document.filename,
            DocumentChunk.page_number,
            DocumentChunk.heading,
            DocumentChunk.content,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == DocumentStatus.ready)
    ).all()
    return [make_chunk(*row) for row in rows]


def vector_retriever(client: QdrantClient, collection: str | None = None) -> Retriever:
    def retrieve(question: str) -> list[Retrieved]:
        hits = search_vectors(client, embed_query(question), limit=DEPTH, collection=collection)
        return [Retrieved(h.id, h.score) for h in hits]

    return retrieve


def git_info() -> tuple[str | None, bool]:
    """The current commit and whether tracked files have uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT_DIR, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return sha, bool(changes)
    except (OSError, subprocess.CalledProcessError):
        return None, False


def indexing_configs(session: Session) -> list[dict]:
    """How the searchable documents were chunked and embedded (distinct settings only)."""
    seen: dict[str, dict] = {}
    configs = session.execute(
        select(Document.ingest_config).where(Document.status == DocumentStatus.ready)
    ).scalars()
    for config in configs:
        if not config:
            continue
        clean = {k: v for k, v in config.items() if k != "skipped_pages"}
        seen[json.dumps(clean, sort_keys=True)] = clean
    return list(seen.values())


def write_report(
    reports_dir: Path, run: EvalRun, evaluation: RetrievalEvaluation, summary: dict
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", run.name).strip("-") or "run"
    path = reports_dir / f"{stamp}-{slug}.json"
    payload = {
        "run_id": str(run.id),
        "name": run.name,
        "dataset": {"name": run.dataset_name, "version": run.dataset_version},
        "git_commit": run.git_commit,
        "config": run.config,
        "summary": summary,
        "unreachable": evaluation.unreachable,
        "skipped": evaluation.skipped,
        "questions": [asdict(r) for r in evaluation.results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def run_retrieval_eval(
    session: Session,
    qdrant: QdrantClient,
    dataset_path: Path,
    name: str,
    retriever: Retriever | None = None,
    reports_dir: Path = REPORTS_DIR,
    collection: str | None = None,
) -> RunOutcome:
    questions = load_dataset(dataset_path)
    sha, dirty = git_info()
    run = EvalRun(
        name=name[:120],
        dataset_name=dataset_path.stem,
        dataset_version=hashlib.sha256(dataset_path.read_bytes()).hexdigest()[:12],
        git_commit=sha,
        num_cases=len(questions),
        config={
            "retriever": "vector",
            "embedding_model": settings.EMBEDDING_MODEL,
            "collection": collection or settings.QDRANT_COLLECTION,
            "depth": DEPTH,
            "git_dirty": dirty,
            "indexing": indexing_configs(session),
        },
        status=EvalStatus.running,
    )
    session.add(run)
    session.commit()

    try:
        chunks = load_chunks(session)
        evaluation = evaluate_retrieval(
            questions, chunks, retriever or vector_retriever(qdrant, collection)
        )
        if not evaluation.results:
            raise RuntimeError("No question could be scored; is the knowledge base ingested?")
        summary = evaluation.summary()
        report_path = write_report(reports_dir, run, evaluation, summary)
    except Exception as error:
        session.rollback()
        run.status = EvalStatus.failed
        run.error_message = f"{type(error).__name__}: {error}"[:500]
        run.finished_at = datetime.now(timezone.utc)
        session.commit()
        raise

    run.metrics = summary
    run.status = EvalStatus.completed
    run.finished_at = datetime.now(timezone.utc)
    session.commit()
    return RunOutcome(run, evaluation, report_path)


def print_outcome(outcome: RunOutcome) -> None:
    run, evaluation, m = outcome.run, outcome.evaluation, outcome.run.metrics
    uncommitted = " (uncommitted changes)" if run.config.get("git_dirty") else ""
    print(f"run '{run.name}' {run.status.value}  (id {run.id})")
    print(f"dataset {run.dataset_name} @ {run.dataset_version} | git {str(run.git_commit)[:8]}{uncommitted}")
    print(
        f"scored {m['questions_scored']} questions | skipped {m['questions_skipped']} | "
        f"unreachable evidence {m['evidences_unreachable']}"
    )
    if m["evidences_unreachable"]:
        print("WARNING: some gold evidence could not be matched to any chunk, so this run is not")
        print("         comparable to a run with none. Is every corpus file ingested?")
        for u in evaluation.unreachable[:5]:
            print(f"         {u['question']}: {u['file']} {u['quote'][:50]!r}")

    print("\noverall")
    for name in METRIC_NAMES:
        print(f"  {name:<10} {m['overall'][name]:.3f}")

    print("\nby category")
    print(f"  {'category':<16}{'n':>3}  {'hit@1':>6} {'hit@3':>6} {'mrr@10':>7} {'ndcg@10':>8}")
    for cat, row in m["by_category"].items():
        print(
            f"  {cat:<16}{row['n']:>3}  {row['hit@1']:>6.2f} {row['hit@3']:>6.2f} "
            f"{row['mrr@10']:>7.2f} {row['ndcg@10']:>8.2f}"
        )

    print("\ntop-1 similarity score, median per expected behavior")
    for behavior, value in m["top1_score_median"].items():
        print(f"  {behavior:<9} {value if value is not None else '-'}")

    misses = evaluation.misses
    print(f"\nmisses (evidence not in the top 3): {len(misses)}")
    for r in misses:
        print(f"  {r.id} [{r.category}] {r.question}")
        for line in r.expected:
            print(f"      expected: {line}")
        for t in r.top[:3]:
            where = f"page {t['page']}" if t["page"] else (t["heading"] or "-")
            print(f"      got {t['score']:.3f} {t['file']} [{where}] {t['preview']!r}")

    print(f"\nreport: {outcome.report_path}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--name", required=True, help="a label for this run, e.g. baseline-vector")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--collection", default=None, help="Qdrant collection (default from settings)")
    args = parser.parse_args()

    with SyncSessionLocal() as session:
        outcome = run_retrieval_eval(
            session, get_client(), Path(args.dataset), args.name, collection=args.collection
        )
    print_outcome(outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())