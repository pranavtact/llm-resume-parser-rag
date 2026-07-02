"""
Evaluation helper for semantic search assignment.

Computes retrieval and latency metrics from saved output files:
- outputs/job_match_results.json
- outputs/retrieval_metrics.json

Also supports custom expected-label mapping via JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple


DEFAULT_EXPECTED = {
    "jd_ml_engineer": ["Sarah Johnson", "John Doe"],
    "jd_data_scientist": ["Sarah Johnson"],
    "jd_backend_engineer": ["John Doe", "David Park"],
    "jd_devops_engineer": ["Michael Chen"],
    "jd_fullstack_engineer": ["Emily Rodriguez", "John Doe"],
}


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def _extract_names(result: Dict[str, Any], top_k: int) -> List[str]:
    matches = result.get("top_matches", [])
    return [m.get("candidate_name", "") for m in matches[:top_k] if m.get("candidate_name")]


def evaluate(
    job_results: Dict[str, Any],
    retrieval_metrics: Dict[str, Any],
    expected_by_jd: Dict[str, List[str]],
) -> Dict[str, Any]:
    per_jd: Dict[str, Any] = {}
    latency_values = [float(v.get("latency_ms", 0.0)) for v in retrieval_metrics.values() if isinstance(v, dict)]

    hit10_values: List[float] = []
    hit5_values: List[float] = []
    mrr_values: List[float] = []

    for jd_key, expected in expected_by_jd.items():
        result = job_results.get(jd_key, {})
        names_10 = _extract_names(result, top_k=10)
        names_5 = names_10[:5]

        hit10 = sum(1 for x in expected if x in names_10) / max(1, len(expected))
        hit5 = sum(1 for x in expected if x in names_5) / max(1, len(expected))

        reciprocal_ranks = []
        for expected_name in expected:
            if expected_name in names_10:
                reciprocal_ranks.append(1.0 / (names_10.index(expected_name) + 1))
            else:
                reciprocal_ranks.append(0.0)
        mrr = _safe_mean(reciprocal_ranks)

        latency_ms = float(retrieval_metrics.get(jd_key, {}).get("latency_ms", 0.0))

        per_jd[jd_key] = {
            "expected": expected,
            "top_10": names_10,
            "hit_at_5": round(hit5, 4),
            "hit_at_10": round(hit10, 4),
            "mrr_at_10": round(mrr, 4),
            "latency_ms": round(latency_ms, 2),
        }

        hit10_values.append(hit10)
        hit5_values.append(hit5)
        mrr_values.append(mrr)

    summary = {
        "queries": len(expected_by_jd),
        "hit_at_5_avg": round(_safe_mean(hit5_values), 4),
        "hit_at_10_avg": round(_safe_mean(hit10_values), 4),
        "mrr_at_10_avg": round(_safe_mean(mrr_values), 4),
        "latency_ms_mean": round(_safe_mean(latency_values), 2),
        "latency_ms_median": round(statistics.median(latency_values), 2) if latency_values else 0.0,
        "latency_ms_p95": round(_percentile(latency_values, 0.95), 2),
        "latency_ms_max": round(max(latency_values), 2) if latency_values else 0.0,
    }

    return {"summary": summary, "per_job_description": per_jd}


def _to_markdown(report: Dict[str, Any]) -> str:
    summary = report["summary"]
    rows = [
        "# Retrieval Evaluation Report",
        "",
        "## Summary",
        "",
        f"- Queries: {summary['queries']}",
        f"- Hit@5 (avg): {summary['hit_at_5_avg']}",
        f"- Hit@10 (avg): {summary['hit_at_10_avg']}",
        f"- MRR@10 (avg): {summary['mrr_at_10_avg']}",
        f"- Mean latency (ms): {summary['latency_ms_mean']}",
        f"- Median latency (ms): {summary['latency_ms_median']}",
        f"- P95 latency (ms): {summary['latency_ms_p95']}",
        f"- Max latency (ms): {summary['latency_ms_max']}",
        "",
        "## Per JD",
        "",
        "| JD | Hit@5 | Hit@10 | MRR@10 | Latency (ms) |",
        "|---|---:|---:|---:|---:|",
    ]

    for jd_key, info in report["per_job_description"].items():
        rows.append(
            f"| {jd_key} | {info['hit_at_5']} | {info['hit_at_10']} | {info['mrr_at_10']} | {info['latency_ms']} |"
        )

    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval accuracy and latency for semantic resume matching")
    parser.add_argument("--job-results", default="outputs/job_match_results.json", help="Path to job match results JSON")
    parser.add_argument("--retrieval-metrics", default="outputs/retrieval_metrics.json", help="Path to retrieval metrics JSON")
    parser.add_argument("--expected", default="", help="Optional path to expected mapping JSON")
    parser.add_argument("--out-json", default="outputs/evaluation_report.json", help="Output report JSON path")
    parser.add_argument("--out-md", default="outputs/evaluation_report.md", help="Output report markdown path")
    args = parser.parse_args()

    job_results = _load_json(Path(args.job_results))
    retrieval_metrics = _load_json(Path(args.retrieval_metrics))

    expected_by_jd = DEFAULT_EXPECTED
    if args.expected:
        expected_by_jd = _load_json(Path(args.expected))

    report = evaluate(job_results=job_results, retrieval_metrics=retrieval_metrics, expected_by_jd=expected_by_jd)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_to_markdown(report), encoding="utf-8")

    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
