"""Run retrieval evaluation against the database and configured retriever.

Examples:
    uv run python -m app.evaluation.run_retrieval --name baseline-vector
    uv run python -m app.evaluation.run_retrieval --name keyword-v1 --retriever postgres-keyword
    uv run python -m app.evaluation.run_retrieval --name bm25-v1 --retriever bm25
    uv run python -m app.evaluation.run_retrieval --name hybrid-rrf-postgres-v1 --retriever hybrid-rrf
    uv run python -m app.evaluation.run_retrieval --name hybrid-rrf-bm25-v1 --retriever hybrid-bm25-rrf
    uv run python -m app.evaluation.run_retrieval --name hybrid-bm25-reranked-v1 --retriever hybrid-bm25-rrf-reranked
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
from app.evaluation.bm25 import bm25_retriever
from app.evaluation.cross_encoder import (
    DEFAULT_RERANKER_MODEL,
    cross_encoder_reranker,
)
from app.evaluation.dataset import load_dataset
from app.evaluation.hybrid_retrieval import reciprocal_rank_fusion
from app.evaluation.postgres_keyword import postgres_keyword_retriever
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


DEFAULT_DATASET = ROOT_DIR / "evaluation" / "datasets" / "kb-v2.jsonl"
REPORTS_DIR = ROOT_DIR / "evaluation" / "reports"
RRF_RANK_CONSTANT = 60
RERANKER_BATCH_SIZE = 16


@dataclass
class RunOutcome:
    run: EvalRun
    evaluation: RetrievalEvaluation
    report_path: Path


def load_chunks(session: Session) -> list[ChunkRecord]:
    """Load every chunk belonging to a ready document."""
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


def vector_retriever(
    client: QdrantClient,
    collection: str | None = None,
) -> Retriever:
    def retrieve(question: str) -> list[Retrieved]:
        hits = search_vectors(
            client,
            embed_query(question),
            limit=DEPTH,
            collection=collection,
        )
        return [Retrieved(hit.id, hit.score) for hit in hits]

    return retrieve


def git_info() -> tuple[str | None, bool]:
    """Return the current commit and whether tracked files have changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha, bool(changes)
    except (OSError, subprocess.CalledProcessError):
        return None, False


def indexing_configs(session: Session) -> list[dict]:
    """Return distinct searchable-document chunking and embedding settings."""
    seen: dict[str, dict] = {}
    configs = session.execute(
        select(Document.ingest_config).where(
            Document.status == DocumentStatus.ready
        )
    ).scalars()

    for config in configs:
        if not config:
            continue
        clean = {
            key: value
            for key, value in config.items()
            if key != "skipped_pages"
        }
        seen[json.dumps(clean, sort_keys=True)] = clean

    return list(seen.values())


def write_report(
    reports_dir: Path,
    run: EvalRun,
    evaluation: RetrievalEvaluation,
    summary: dict,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", run.name).strip("-") or "run"
    path = reports_dir / f"{stamp}-{slug}.json"

    payload = {
        "run_id": str(run.id),
        "name": run.name,
        "dataset": {
            "name": run.dataset_name,
            "version": run.dataset_version,
        },
        "git_commit": run.git_commit,
        "config": run.config,
        "summary": summary,
        "unreachable": evaluation.unreachable,
        "skipped": evaluation.skipped,
        "questions": [asdict(result) for result in evaluation.results],
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def run_retrieval_eval(
    session: Session,
    qdrant: QdrantClient | None,
    dataset_path: Path,
    name: str,
    retriever: Retriever | None = None,
    reports_dir: Path = REPORTS_DIR,
    collection: str | None = None,
    retriever_name: str = "vector",
) -> RunOutcome:
    questions = load_dataset(dataset_path)
    sha, dirty = git_info()

    reranked_retriever_name = "hybrid-bm25-rrf-reranked"
    bm25_hybrid_names = {
        "hybrid-bm25-rrf",
        reranked_retriever_name,
    }
    hybrid_names = {
        "hybrid-rrf",
        *bm25_hybrid_names,
    }

    uses_vector = retriever_name in {"vector", *hybrid_names}
    uses_fusion = retriever_name in hybrid_names
    uses_reranker = retriever_name == reranked_retriever_name
    uses_bm25 = retriever_name in bm25_hybrid_names

    lexical_retriever_name = (
        "bm25" if uses_bm25 else "postgres-keyword"
    )

    run = EvalRun(
        name=name[:120],
        dataset_name=dataset_path.stem,
        dataset_version=hashlib.sha256(
            dataset_path.read_bytes()
        ).hexdigest()[:12],
        git_commit=sha,
        num_cases=len(questions),
        config={
            "retriever": retriever_name,
            "embedding_model": (
                settings.EMBEDDING_MODEL if uses_vector else None
            ),
            "collection": (
                (collection or settings.QDRANT_COLLECTION)
                if uses_vector
                else None
            ),
            "fusion": (
                {
                    "method": "reciprocal_rank_fusion",
                    "rank_constant": RRF_RANK_CONSTANT,
                    "lexical_retriever": lexical_retriever_name,
                }
                if uses_fusion
                else None
            ),
            "reranker": (
                {
                    "model": DEFAULT_RERANKER_MODEL,
                    "candidate_limit": DEPTH,
                    "batch_size": RERANKER_BATCH_SIZE,
                }
                if uses_reranker
                else None
            ),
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

        active_retriever = retriever
        if active_retriever is None:
            if retriever_name == "vector":
                if qdrant is None:
                    raise ValueError(
                        "The vector retriever requires a Qdrant client."
                    )
                active_retriever = vector_retriever(qdrant, collection)

            elif retriever_name == "postgres-keyword":
                active_retriever = postgres_keyword_retriever(session)

            elif retriever_name == "bm25":
                active_retriever = bm25_retriever(session)

            elif retriever_name in hybrid_names:
                if qdrant is None:
                    raise ValueError(
                        "The hybrid retriever requires a Qdrant client."
                    )

                vector = vector_retriever(qdrant, collection)

                if retriever_name in bm25_hybrid_names:
                    lexical = bm25_retriever(session)
                else:
                    lexical = postgres_keyword_retriever(session)

                fused = reciprocal_rank_fusion(
                    (vector, lexical),
                    limit=DEPTH,
                    rank_constant=RRF_RANK_CONSTANT,
                )

                if uses_reranker:
                    active_retriever = cross_encoder_reranker(
                        session,
                        fused,
                        model_name=DEFAULT_RERANKER_MODEL,
                        limit=DEPTH,
                        batch_size=RERANKER_BATCH_SIZE,
                    )
                else:
                    active_retriever = fused

            else:
                raise ValueError(f"Unknown retriever: {retriever_name}")

        evaluation = evaluate_retrieval(
            questions,
            chunks,
            active_retriever,
        )
        if not evaluation.results:
            raise RuntimeError(
                "No question could be scored; is the knowledge base ingested?"
            )

        summary = evaluation.summary()
        report_path = write_report(
            reports_dir,
            run,
            evaluation,
            summary,
        )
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
    run = outcome.run
    evaluation = outcome.evaluation
    metrics = run.metrics
    uncommitted = (
        " (uncommitted changes)" if run.config.get("git_dirty") else ""
    )

    print(f"run '{run.name}' {run.status.value}  (id {run.id})")
    print(
        f"dataset {run.dataset_name} @ {run.dataset_version} | "
        f"git {str(run.git_commit)[:8]}{uncommitted}"
    )
    print(
        f"scored {metrics['questions_scored']} questions | "
        f"skipped {metrics['questions_skipped']} | "
        f"unreachable evidence {metrics['evidences_unreachable']}"
    )

    if metrics["evidences_unreachable"]:
        print(
            "WARNING: some gold evidence could not be matched to any chunk, "
            "so this run is not comparable to a run with none."
        )
        print("         Is every corpus file ingested?")
        for item in evaluation.unreachable[:5]:
            print(
                f"         {item['question']}: {item['file']} "
                f"{item['quote'][:50]!r}"
            )

    print("\noverall")
    for metric_name in METRIC_NAMES:
        print(f"  {metric_name:<12} {metrics['overall'][metric_name]:.3f}")

    print("\nby category")
    print(
        f"  {'category':<16}{'n':>3}  "
        f"{'hit@1':>6} {'hit@3':>6} "
        f"{'p@5':>6} {'p@10':>6} "
        f"{'rec@5':>6} {'rec@10':>7} "
        f"{'mrr@10':>7} {'ndcg@10':>8}"
    )
    for category, row in metrics["by_category"].items():
        print(
            f"  {category:<16}{row['n']:>3}  "
            f"{row['hit@1']:>6.2f} {row['hit@3']:>6.2f} "
            f"{row['precision@5']:>6.2f} "
            f"{row['precision@10']:>6.2f} "
            f"{row['recall@5']:>6.2f} "
            f"{row['recall@10']:>7.2f} "
            f"{row['mrr@10']:>7.2f} "
            f"{row['ndcg@10']:>8.2f}"
        )

    print("\ntop-1 retrieval score, median per expected behavior")
    for behavior, value in metrics["top1_score_median"].items():
        print(f"  {behavior:<9} {value if value is not None else '-'}")

    misses = evaluation.misses
    print(f"\nmisses (evidence not in the top 3): {len(misses)}")
    for result in misses:
        print(f"  {result.id} [{result.category}] {result.question}")
        for expected in result.expected:
            print(f"      expected: {expected}")
        for item in result.top[:3]:
            where = (
                f"page {item['page']}"
                if item["page"]
                else (item["heading"] or "-")
            )
            print(
                f"      got {item['score']:.3f} {item['file']} "
                f"[{where}] {item['preview']!r}"
            )

    print(f"\nreport: {outcome.report_path}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--name",
        required=True,
        help="a label for this run, e.g. baseline-vector",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Qdrant collection (default from settings)",
    )
    parser.add_argument(
        "--retriever",
        choices=(
            "vector",
            "postgres-keyword",
            "bm25",
            "hybrid-rrf",
            "hybrid-bm25-rrf",
            "hybrid-bm25-rrf-reranked",
        ),
        default="vector",
        help="retriever to evaluate",
    )
    args = parser.parse_args()

    with SyncSessionLocal() as session:
        qdrant = (
            get_client()
            if args.retriever
            in {
                "vector",
                "hybrid-rrf",
                "hybrid-bm25-rrf",
                "hybrid-bm25-rrf-reranked",
            }
            else None
        )

        outcome = run_retrieval_eval(
            session,
            qdrant,
            Path(args.dataset),
            args.name,
            collection=args.collection,
            retriever_name=args.retriever,
        )

    print_outcome(outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())