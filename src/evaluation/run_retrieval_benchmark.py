"""Run Dense/BM25/RRF retrieval metrics for an English FTR-RAG benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.config import COLLECTION_NAME, EMBEDDING_MODEL, PROJECT_ROOT
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_store import count as dense_count


K_VALUES = (1, 3, 5, 10, 20)
LOG = logging.getLogger("retrieval_benchmark")


def _load_benchmark(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)
    if isinstance(data, dict):
        data = data.get("questions", data.get("data", []))
    if not isinstance(data, list):
        raise ValueError("Benchmark must be a JSON list or contain a questions/data list.")
    records = [row for row in data if isinstance(row, dict)]
    if not records:
        raise ValueError("Benchmark contains no question records.")
    for index, row in enumerate(records, start=1):
        if not row.get("id") or not str(row.get("question", "")).strip():
            raise ValueError(f"Benchmark row {index} needs id and question fields.")
    return records


def _reciprocal_metrics(
    ranked_ids: Sequence[str], gold_ids: Set[str], k_values: Iterable[int] = K_VALUES
) -> Dict[str, Any]:
    if not gold_ids:
        return {f"recall@{k}": None for k in k_values} | {
            f"ndcg@{k}": None for k in K_VALUES
        } | {"mrr@20": None, "first_relevant_rank": None, "gold_hits": 0}

    ranks = [rank for rank, chunk_id in enumerate(ranked_ids, start=1) if chunk_id in gold_ids]
    result: Dict[str, Any] = {
        "gold_hits": sum(rank <= 20 for rank in ranks),
        "gold_hits_in_returned_list": len(ranks),
        "first_relevant_rank": min(ranks) if ranks else None,
    }
    for k in k_values:
        hits = sum(rank <= k for rank in ranks)
        result[f"recall@{k}"] = hits / len(gold_ids)
    for k in K_VALUES:
        dcg = sum(1.0 / math.log2(rank + 1) for rank in ranks if rank <= k)
        ideal_count = min(len(gold_ids), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
        result[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    result["mrr@20"] = 1.0 / min(ranks) if ranks and min(ranks) <= 20 else 0.0
    return result


def _result_summary(item: Dict[str, Any], rank: int) -> Dict[str, Any]:
    metadata = item.get("metadata") or {}
    text = str(item.get("document") or "").strip()
    excerpt = " ".join(text.split())[:360]
    return {
        "rank": rank,
        "chunk_id": str(item.get("id", "")).strip(),
        "rrf_score": item.get("rrf_score"),
        "dense_rank": item.get("dense_rank"),
        "bm25_rank": item.get("bm25_rank"),
        "dense_distance": item.get("dense_score"),
        "bm25_score": item.get("bm25_score"),
        "chunk_role": item.get("chunk_role"),
        "doc_name": metadata.get("doc_name"),
        "section_path": metadata.get("section_path"),
        "page_number": metadata.get("page_number", metadata.get("page")),
        "excerpt": excerpt,
    }


def _simple_result_summary(items: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    results = []
    for rank, item in enumerate(items[:limit], start=1):
        metadata = item.get("metadata") or {}
        text = " ".join(str(item.get("document") or "").split())
        results.append({
            "rank": rank,
            "chunk_id": str(item.get("id", "")).strip(),
            "score": item.get("score"),
            "doc_name": metadata.get("doc_name"),
            "section_path": metadata.get("section_path"),
            "page_number": metadata.get("page_number", metadata.get("page")),
            "excerpt": text[:360],
        })
    return results


def _aggregate(rows: List[Dict[str, Any]], stage: str) -> Dict[str, Any]:
    eligible = [row for row in rows if row["relevance_available"]]
    gold_total = sum(len(row["gold_chunk_ids"]) for row in eligible)
    out: Dict[str, Any] = {
        "eligible_questions": len(eligible),
        "gold_associations": gold_total,
        "questions_hit_at_20": sum(bool(row[stage]["gold_hits"]) for row in eligible),
        "question_hit_rate_at_20": (
            sum(bool(row[stage]["gold_hits"]) for row in eligible) / len(eligible)
            if eligible else None
        ),
    }
    for k in K_VALUES:
        hit_total = sum(
            round(row[stage][f"recall@{k}"] * len(row["gold_chunk_ids"]))
            for row in eligible
        )
        out[f"micro_recall@{k}"] = hit_total / gold_total if gold_total else None
        out[f"macro_recall@{k}"] = (
            sum(row[stage][f"recall@{k}"] for row in eligible) / len(eligible)
            if eligible else None
        )
        out[f"mean_ndcg@{k}"] = (
            sum(row[stage][f"ndcg@{k}"] for row in eligible) / len(eligible)
            if eligible else None
        )
    out["mrr@20"] = (
        sum(row[stage]["mrr@20"] for row in eligible) / len(eligible)
        if eligible else None
    )
    out["no_gold_questions"] = len(rows) - len(eligible)
    return out


def _markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# {report['question_count']}-question Dense/BM25/RRF retrieval report",
        "",
        f"- Benchmark: `{report['benchmark']}`",
        f"- Chroma collection: `{report['collection']}` ({report['dense_index_count']:,} chunks)",
        f"- Embedding model: `{report['embedding_model']}`",
        f"- Query processing: English pass-through; no terminology expansion or generation",
        f"- Candidate configuration: dense {report['config']['dense_top_n']}, BM25 {report['config']['bm25_top_n']}, RRF top {report['config']['rrf_top_k']}",
        f"- Run time: {report['elapsed_seconds']:.1f} seconds",
        "",
        "## Aggregate metrics",
        "",
        "Recall and nDCG use binary relevance (`chunk_id` is in that question's gold IDs). Micro recall pools gold-ID associations; macro recall averages per-question recall. MRR is MRR@20. Questions without verified gold IDs are excluded from relevance denominators.",
        "",
        "| Stage | Eligible Qs | Gold IDs | R@1 | R@3 | R@5 | R@10 | R@20 | nDCG@10 | nDCG@20 | MRR@20 | Q hit@20 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stage in ("dense", "bm25", "rrf"):
        m = report["aggregate_metrics"][stage]
        lines.append(
            f"| {stage.upper()} | {m['eligible_questions']} | {m['gold_associations']} | "
            + " | ".join(f"{m[f'micro_recall@{k}']:.3f}" for k in (1, 3, 5, 10, 20))
            + f" | {m['mean_ndcg@10']:.3f} | {m['mean_ndcg@20']:.3f} | {m['mrr@20']:.3f} | {m['question_hit_rate_at_20']:.3f} |"
        )
    missed = report["rrf_top20_missed_question_ids"]
    lines.extend(["", "## Questions with verified gold IDs missing from RRF top 20", ""])
    lines.append(", ".join(f"`{qid}`" for qid in missed) if missed else "None.")
    lines.extend(["", "## Per-question outputs", ""])
    for row in report["per_question"]:
        qid = row["question_id"]
        lines.extend([
            f"### {qid}",
            "",
            row["question"].replace("\n", " "),
            "",
        ])
        if not row["relevance_available"]:
            lines.append(f"Gold relevance: unavailable ({row['gold_status']}; no verified gold IDs).")
        else:
            stage_metrics = {
                stage: row[f"{stage}_metrics"] for stage in ("dense", "bm25", "rrf")
            }
            hit_ranks = [str(item["rank"]) for item in row["rrf_top20"] if item["chunk_id"] in row["gold_chunk_ids"]]
            lines.append(f"Gold IDs: {len(row['gold_chunk_ids'])}; RRF hit ranks: {', '.join(hit_ranks) if hit_ranks else 'none'}.")
            lines.extend([
                "",
                "| Stage | R@1 | R@3 | R@5 | R@10 | R@20 | nDCG@10 | nDCG@20 | MRR@20 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for stage, metrics in stage_metrics.items():
                recall_values = " | ".join(f"{metrics[f'recall@{k}']:.3f}" for k in (1, 3, 5, 10, 20))
                lines.append(
                    f"| {stage.upper()} | {recall_values} | {metrics['ndcg@10']:.3f} | "
                    f"{metrics['ndcg@20']:.3f} | {metrics['mrr@20']:.3f} |"
                )
        lines.extend(["", "| RRF rank | Gold? | Chunk ID | Source | RRF | Dense/BM25 rank | Excerpt |", "|---:|:---:|---|---|---:|---:|---|"])
        for item in row["rrf_top20"]:
            gold = "yes" if item["chunk_id"] in row["gold_chunk_ids"] else ""
            source = str(item.get("doc_name") or "").replace("|", "\\|")
            excerpt = str(item.get("excerpt") or "").replace("|", "\\|")
            excerpt = excerpt[:180]
            channel_ranks = f"{item.get('dense_rank') or '-'} / {item.get('bm25_rank') or '-'}"
            lines.append(f"| {item['rank']} | {gold} | `{item['chunk_id']}` | {source} | {item.get('rrf_score', 0):.6f} | {channel_ranks} | {excerpt} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--out-dir", default="outputs/retrieval")
    parser.add_argument("--dense-top-n", type=int, default=40)
    parser.add_argument("--bm25-top-n", type=int, default=40)
    parser.add_argument("--rrf-top-k", type=int, default=20)
    args = parser.parse_args()

    benchmark_path = Path(args.benchmark)
    if not benchmark_path.is_absolute():
        benchmark_path = PROJECT_ROOT / benchmark_path
    benchmark_path = benchmark_path.resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    questions = _load_benchmark(benchmark_path)
    retriever = HybridRetriever(
        bm25_retriever=BM25Retriever(),
        dense_top_n=args.dense_top_n,
        bm25_top_n=args.bm25_top_n,
    )
    started = time.perf_counter()
    outputs: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    for index, question in enumerate(questions, start=1):
        qid = str(question["id"]).strip()
        query = str(question["question"]).strip()
        gold_ids = list(dict.fromkeys(str(x).strip() for x in question.get("gold_chunk_ids", []) if str(x).strip()))
        try:
            result = retriever.search(query, n_results=args.rrf_top_k)
        except Exception as exc:
            errors.append({"question_id": qid, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{index:03}/{len(questions)}] {qid} ERROR: {type(exc).__name__}: {exc}", flush=True)
            continue

        gold_set = set(gold_ids)
        dense = result["dense_results"]
        bm25 = result["bm25_results"]
        rrf = result["results"]
        dense_ids = [str(item.get("id", "")).strip() for item in dense]
        bm25_ids = [str(item.get("id", "")).strip() for item in bm25]
        rrf_ids = [str(item.get("id", "")).strip() for item in rrf]
        row = {
            "question_id": qid,
            "question": query,
            "gold_answer": question.get("gold_answer"),
            "gold_passage": question.get("gold_passage"),
            "gold_status": question.get("gold_chunk_match_status"),
            "gold_chunk_ids": gold_ids,
            "relevance_available": bool(gold_ids),
            "processed_query": result.get("processed_query"),
            "dense_metrics": _reciprocal_metrics(dense_ids, gold_set),
            "bm25_metrics": _reciprocal_metrics(bm25_ids, gold_set),
            "rrf_metrics": _reciprocal_metrics(rrf_ids, gold_set),
            "dense_top20": _simple_result_summary(dense, 20),
            "bm25_top20": _simple_result_summary(bm25, 20),
            "rrf_top20": [_result_summary(item, rank) for rank, item in enumerate(rrf, start=1)],
        }
        outputs.append(row)
        metrics = row["rrf_metrics"]
        if gold_ids:
            ranks = [str(item["rank"]) for item in row["rrf_top20"] if item["chunk_id"] in gold_set]
            score_text = f"R@1/3/5/10={metrics['recall@1']:.2f}/{metrics['recall@3']:.2f}/{metrics['recall@5']:.2f}/{metrics['recall@10']:.2f}; MRR20={metrics['mrr@20']:.2f}; gold ranks={','.join(ranks) or 'MISS'}"
        else:
            score_text = "no verified gold IDs; metrics N/A"
        print(f"[{index:03}/{len(questions)}] {qid} {score_text}", flush=True)

    elapsed = time.perf_counter() - started
    missed = [
        row["question_id"] for row in outputs
        if row["relevance_available"] and not row["rrf_metrics"]["gold_hits"]
    ]
    report = {
        "benchmark": str(benchmark_path.relative_to(PROJECT_ROOT)) if benchmark_path.is_relative_to(PROJECT_ROOT) else str(benchmark_path),
        "question_count": len(questions),
        "completed_count": len(outputs),
        "error_count": len(errors),
        "errors": errors,
        "collection": COLLECTION_NAME,
        "embedding_model": EMBEDDING_MODEL,
        "dense_index_count": dense_count(),
        "bm25_index_count": len(retriever.bm25.ids),
        "config": {
            "dense_top_n": args.dense_top_n,
            "bm25_top_n": args.bm25_top_n,
            "rrf_top_k": args.rrf_top_k,
            "rrf_k": retriever.rrf_k,
            "dense_weight": retriever.dense_weight,
            "bm25_weight": retriever.bm25_weight,
            "bm25_apply_reference_penalty": retriever.bm25_apply_reference_penalty,
            "rrf_quality_penalty": retriever.rrf_quality_penalty,
        },
        "generation_run": False,
        "elapsed_seconds": elapsed,
        "rrf_top20_missed_question_ids": missed,
        "aggregate_metrics": {
            "dense": _aggregate(outputs, "dense_metrics"),
            "bm25": _aggregate(outputs, "bm25_metrics"),
            "rrf": _aggregate(outputs, "rrf_metrics"),
        },
        "per_question": outputs,
    }
    json_path = out_dir / "retrieval_report.json"
    md_path = out_dir / "retrieval_report.md"
    csv_path = out_dir / "retrieval_per_question.csv"
    with json_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    md_path.write_text(_markdown(report), encoding="utf-8", newline="\n")
    columns = [
        "question_id", "question", "relevance_available", "gold_status",
        "gold_count", "gold_chunk_ids", "rrf_gold_ranks", "rrf_top20_hit",
        *[
            f"{stage}_{metric}"
            for stage in ("dense", "bm25", "rrf")
            for metric in (
                "recall@1", "recall@3", "recall@5", "recall@10", "recall@20",
                "ndcg@10", "ndcg@20", "mrr@20",
            )
        ],
        "rrf_top20_ids",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in outputs:
            rrf_metrics = row["rrf_metrics"]
            gold = set(row["gold_chunk_ids"])
            gold_ranks = [str(item["rank"]) for item in row["rrf_top20"] if item["chunk_id"] in gold]
            writer.writerow({
                "question_id": row["question_id"],
                "question": row["question"],
                "relevance_available": row["relevance_available"],
                "gold_status": row["gold_status"],
                "gold_count": len(gold),
                "gold_chunk_ids": "|".join(row["gold_chunk_ids"]),
                "rrf_gold_ranks": "|".join(gold_ranks),
                "rrf_top20_hit": bool(gold_ranks),
                **{
                    f"{stage}_{metric}": row[f"{stage}_metrics"][metric]
                    for stage in ("dense", "bm25", "rrf")
                    for metric in (
                        "recall@1", "recall@3", "recall@5", "recall@10", "recall@20",
                        "ndcg@10", "ndcg@20", "mrr@20",
                    )
                },
                "rrf_top20_ids": "|".join(item["chunk_id"] for item in row["rrf_top20"]),
            })
    print(f"Report JSON: {json_path}")
    print(f"Report Markdown: {md_path}")
    print(f"Per-question CSV: {csv_path}")
    print(f"RRF top-20 misses with gold: {len(missed)} / {sum(bool(r.get('gold_chunk_ids')) for r in questions)}")
    if errors:
        raise SystemExit(f"{len(errors)} question(s) failed; see report JSON.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
