"""Compare two stored retrieval runs: which questions changed, and could it be noise?

Reads the per-question reports that run_retrieval writes to evaluation/reports/.
"""

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from app.core.config import ROOT_DIR
from app.evaluation.retrieval_eval import METRIC_NAMES

REPORTS_DIR = ROOT_DIR / "evaluation" / "reports"
MIN_ID_PREFIX = 6
MOVE_EPSILON = 1e-9
SIGNIFICANCE = 0.05


class ReportNotFound(Exception):
    pass


class AmbiguousReport(Exception):
    pass


@dataclass(frozen=True)
class QuestionDelta:
    id: str
    category: str
    question: str
    base_rank: int | None
    new_rank: int | None
    base_mrr: float
    new_mrr: float
    status: str  # fixed, broken, up, down or same


@dataclass(frozen=True)
class CategoryRow:
    n: int
    base_hit3: float
    new_hit3: float
    base_mrr: float
    new_mrr: float


@dataclass(frozen=True)
class Comparison:
    base_label: str
    new_label: str
    common: int
    only_base: int
    only_new: int
    warnings: list[str]
    config_changes: list[str]
    base_overall: dict[str, float]
    new_overall: dict[str, float]
    by_category: dict[str, CategoryRow]
    deltas: list[QuestionDelta]
    fixed: int
    broken: int
    sign_p: float


# ---------- finding reports ----------


def load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_all(reports_dir: Path) -> list[tuple[str, dict]]:
    """Every readable report in the folder, oldest first (file names start with a timestamp)."""
    if not reports_dir.is_dir():
        return []
    found = []
    for path in sorted(reports_dir.glob("*.json")):
        try:
            report = load_report(path)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(report, dict) and {"run_id", "name", "questions"} <= report.keys():
            found.append((path.name, report))
    return found


def find_report(ref: str, reports_dir: Path = REPORTS_DIR) -> dict:
    """A report by file path, by run name (the newest one), or by run id prefix."""
    direct = Path(ref)
    if direct.is_file():
        try:
            return load_report(direct)
        except (OSError, json.JSONDecodeError) as error:
            raise ReportNotFound(f"'{ref}' is not a readable report") from error

    reports = [report for _, report in _load_all(reports_dir)]
    named = [r for r in reports if r["name"] == ref]
    if named:
        return named[-1]

    wanted = ref.lower()
    by_id = (
        [r for r in reports if r["run_id"].lower().startswith(wanted)]
        if len(wanted) >= MIN_ID_PREFIX
        else []
    )
    if len(by_id) == 1:
        return by_id[0]
    if len(by_id) > 1:
        raise AmbiguousReport(f"'{ref}' matches {len(by_id)} runs; use more characters of the id")
    raise ReportNotFound(f"No report named '{ref}' or with that id in {reports_dir}")


def _mean(rows: list[dict], metric: str) -> float:
    return statistics.fmean(row["metrics"][metric] for row in rows)


def list_reports(reports_dir: Path = REPORTS_DIR) -> list[str]:
    lines = []
    for filename, r in _load_all(reports_dir):
        rows = r["questions"]
        dataset = r.get("dataset", {})
        hit3 = f"{_mean(rows, 'hit@3'):.3f}" if rows else "-"
        mrr = f"{_mean(rows, 'mrr@10'):.3f}" if rows else "-"
        lines.append(
            f"{filename:<48} {r['name']:<26} {r['run_id'][:8]}  "
            f"{dataset.get('name')}@{dataset.get('version')}  n={len(rows)}  "
            f"hit@3={hit3}  mrr@10={mrr}"
        )
    return lines


# ---------- comparing ----------


def sign_test_p(fixed: int, broken: int) -> float:
    """Two-sided exact sign test on the questions that changed: p-value under 'pure chance'."""
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _label(r: dict) -> str:
    dataset = r.get("dataset", {})
    sha = (r.get("git_commit") or "none")[:8]
    dirty = ", uncommitted changes" if r.get("config", {}).get("git_dirty") else ""
    return (
        f"{r['name']} ({r['run_id'][:8]}, {dataset.get('name')}@{dataset.get('version')}, "
        f"git {sha}{dirty})"
    )


def _show(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return text if len(text) <= 80 else text[:77] + "..."


def _config_changes(base: dict, new: dict) -> list[str]:
    a, b = base.get("config", {}), new.get("config", {})
    changes = []
    for key in sorted(set(a) | set(b)):
        if key == "git_dirty" or a.get(key) == b.get(key):
            continue
        before = _show(a[key]) if key in a else "(not set)"
        after = _show(b[key]) if key in b else "(not set)"
        changes.append(f"{key}: {before} -> {after}")
    return changes


def _best_rank(first_ranks: list[int | None]) -> int | None:
    found = [r for r in first_ranks if r is not None]
    return min(found) if found else None


def _status(base: dict, new: dict) -> str:
    b_hit, n_hit = base["metrics"]["hit@3"], new["metrics"]["hit@3"]
    b_mrr, n_mrr = base["metrics"]["mrr@10"], new["metrics"]["mrr@10"]
    if b_hit < 0.5 <= n_hit:
        return "fixed"
    if n_hit < 0.5 <= b_hit:
        return "broken"
    if n_mrr - b_mrr > MOVE_EPSILON:
        return "up"
    if b_mrr - n_mrr > MOVE_EPSILON:
        return "down"
    return "same"


def compare_reports(base: dict, new: dict) -> Comparison:
    base_q = {q["id"]: q for q in base["questions"]}
    new_q = {q["id"]: q for q in new["questions"]}
    common_ids = sorted(set(base_q) & set(new_q))
    if not common_ids:
        raise ValueError("The two runs have no scored question in common")

    base_rows = [base_q[i] for i in common_ids]
    new_rows = [new_q[i] for i in common_ids]

    by_category: dict[str, CategoryRow] = {}
    for category in sorted({q["category"] for q in base_rows}):
        ids = [i for i in common_ids if base_q[i]["category"] == category]
        b, n = [base_q[i] for i in ids], [new_q[i] for i in ids]
        by_category[category] = CategoryRow(
            n=len(ids),
            base_hit3=_mean(b, "hit@3"),
            new_hit3=_mean(n, "hit@3"),
            base_mrr=_mean(b, "mrr@10"),
            new_mrr=_mean(n, "mrr@10"),
        )

    deltas = [
        QuestionDelta(
            id=i,
            category=base_q[i]["category"],
            question=base_q[i]["question"],
            base_rank=_best_rank(base_q[i]["first_ranks"]),
            new_rank=_best_rank(new_q[i]["first_ranks"]),
            base_mrr=base_q[i]["metrics"]["mrr@10"],
            new_mrr=new_q[i]["metrics"]["mrr@10"],
            status=_status(base_q[i], new_q[i]),
        )
        for i in common_ids
    ]
    fixed = sum(d.status == "fixed" for d in deltas)
    broken = sum(d.status == "broken" for d in deltas)
    config_changes = _config_changes(base, new)

    warnings = []
    b_data, n_data = base.get("dataset", {}), new.get("dataset", {})
    if b_data.get("version") != n_data.get("version"):
        warnings.append(
            f"datasets differ ({b_data.get('name')}@{b_data.get('version')} vs "
            f"{n_data.get('name')}@{n_data.get('version')}); only questions scored in both runs are compared"
        )
    for r in (base, new):
        if r.get("config", {}).get("git_dirty"):
            warnings.append(f"'{r['name']}' ran with uncommitted code changes, so it cannot be reproduced exactly")
    if len(base.get("unreachable", [])) != len(new.get("unreachable", [])):
        warnings.append(
            f"the runs have different numbers of unreachable evidences "
            f"({len(base.get('unreachable', []))} vs {len(new.get('unreachable', []))})"
        )
    if (
        not config_changes
        and base.get("git_commit") is not None
        and base.get("git_commit") == new.get("git_commit")
        and b_data.get("version") == n_data.get("version")
    ):
        warnings.append("same commit, same settings and same dataset: any difference is noise")

    return Comparison(
        base_label=_label(base),
        new_label=_label(new),
        common=len(common_ids),
        only_base=len(set(base_q) - set(new_q)),
        only_new=len(set(new_q) - set(base_q)),
        warnings=warnings,
        config_changes=config_changes,
        base_overall={m: _mean(base_rows, m) for m in METRIC_NAMES},
        new_overall={m: _mean(new_rows, m) for m in METRIC_NAMES},
        by_category=by_category,
        deltas=deltas,
        fixed=fixed,
        broken=broken,
        sign_p=sign_test_p(fixed, broken),
    )


# ---------- printing ----------


def _rank(rank: int | None) -> str:
    return "miss" if rank is None else str(rank)


def _delta_line(d: QuestionDelta) -> str:
    return (
        f"  {d.id} [{d.category}] {d.question[:70]}  "
        f"({_rank(d.base_rank)} -> {_rank(d.new_rank)})"
    )


def _listing(title: str, items: list[QuestionDelta], show: int) -> list[str]:
    if not items:
        return []
    lines = [f"\n{title} ({len(items)})"]
    lines += [_delta_line(d) for d in items[:show]]
    if len(items) > show:
        lines.append(f"  ... and {len(items) - show} more")
    return lines


def format_comparison(c: Comparison, show: int = 8) -> str:
    lines = [
        f"base: {c.base_label}",
        f"new:  {c.new_label}",
        f"common questions: {c.common} (only in base: {c.only_base}, only in new: {c.only_new})",
    ]
    lines += [f"WARNING: {w}" for w in c.warnings]
    if c.config_changes:
        lines.append("config changes:")
        lines += [f"  {change}" for change in c.config_changes]

    lines.append("\noverall (mean over the common questions)")
    lines.append(f"  {'metric':<10} {'base':>7} {'new':>7} {'delta':>7}")
    for m in METRIC_NAMES:
        b, n = c.base_overall[m], c.new_overall[m]
        lines.append(f"  {m:<10} {b:>7.3f} {n:>7.3f} {n - b:>+7.3f}")

    lines.append("\nby category")
    for category, row in c.by_category.items():
        lines.append(
            f"  {category:<16}{row.n:>3}  hit@3 {row.base_hit3:.2f} -> {row.new_hit3:.2f}"
            f"   mrr@10 {row.base_mrr:.2f} -> {row.new_mrr:.2f}"
        )

    if c.fixed + c.broken == 0:
        lines.append(f"\nflips at hit@3: fixed {c.fixed}, broken {c.broken} (nothing changed at hit@3)")
    else:
        verdict = (
            "unlikely to be noise"
            if c.sign_p < SIGNIFICANCE
            else "not distinguishable from noise at this dataset size"
        )
        lines.append(
            f"\nflips at hit@3: fixed {c.fixed}, broken {c.broken} "
            f"(paired sign test p={c.sign_p:.3f}: {verdict})"
        )

    lines += _listing("fixed", [d for d in c.deltas if d.status == "fixed"], show)
    lines += _listing("broken", [d for d in c.deltas if d.status == "broken"], show)
    by_change = lambda d: -abs(d.new_mrr - d.base_mrr)  # noqa: E731
    lines += _listing("moved up", sorted((d for d in c.deltas if d.status == "up"), key=by_change), show)
    lines += _listing("moved down", sorted((d for d in c.deltas if d.status == "down"), key=by_change), show)
    return "\n".join(lines)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Compare two stored retrieval runs.")
    parser.add_argument("base", nargs="?", help="run name, id prefix or report path")
    parser.add_argument("new", nargs="?", help="run name, id prefix or report path")
    parser.add_argument("--reports-dir", default=str(REPORTS_DIR))
    parser.add_argument("--list", action="store_true", help="list the stored runs")
    parser.add_argument("--show", type=int, default=8, help="questions to list per group")
    args = parser.parse_args()
    reports_dir = Path(args.reports_dir)

    if args.list:
        lines = list_reports(reports_dir)
        print("\n".join(lines) if lines else "no reports found")
        return 0
    if not args.base or not args.new:
        parser.error("give a base run and a new run, or use --list")
    try:
        comparison = compare_reports(
            find_report(args.base, reports_dir), find_report(args.new, reports_dir)
        )
    except (ReportNotFound, AmbiguousReport, ValueError) as error:
        print(f"error: {error}")
        return 1
    print(format_comparison(comparison, args.show))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())