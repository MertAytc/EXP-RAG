"""Prepare C1 multi-grade gold labels and run the first 100-question Recall@5."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CHUNKS = PROJECT_ROOT / "outputs" / "C1_chunking"
DEFAULT_WORKBOOK = PROJECT_ROOT / "FTR_RAG_200_Questions_MultiGold.xlsx"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "recall_C1_100"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "was", "were",
    "with", "should", "could", "would", "may", "can", "that", "this",
}

MANUAL_OVERRIDES: Dict[str, Dict[str, Any]] = {
    # C1 retained fragments of the NMES rationale, but the exact dosage values
    # are broken across OCR fragments. Keep these as Partial, not full-support.
    "FTR-020": {
        "strict_groups": [], "acceptable_chunk_ids": [],
        "partial_chunk_ids": ["d380f41bd47dc8333857da1b", "9ba8cfd4db005878daf17549"],
        "annotation_provenance": "manual_source_check_partial_dosage_fragments",
    },
    # The title fragment confirms the 2026 revision; the prior-2020 statement
    # from the cited passage is absent from the current C1 text.
    "FTR-036": {
        "strict_groups": [], "acceptable_chunk_ids": [],
        "partial_chunk_ids": ["ecfd2a6dde2413641b0b5229"],
        "annotation_provenance": "manual_source_check_prior_version_text_missing",
    },
    # This item requires identifying three distinct publications. One title / scope
    # chunk from each cited document forms the complete evidence group.
    "FTR-037": {
        "strict_groups": [[
            "af72829cf79b098d7333ac4f", "bddced8fc904ff9f6990c821",
            "418d4a66971a07e4c9a8ab95",
        ]],
        "acceptable_chunk_ids": [], "partial_chunk_ids": [],
        "annotation_provenance": "manual_source_check_three_distinct_guidelines",
    },
    # The 2026 CPG recommendations table containing the neutral-wrist night
    # orthosis statement was not emitted into C1 chunks.
    "FTR-057": {
        "strict_groups": [], "acceptable_chunk_ids": [], "partial_chunk_ids": [],
        "annotation_provenance": "gold_source_passage_missing_from_c1_chunks",
    },
    # Exact exercise-based prevention recommendation from the knee-injury CPG.
    "FTR-067": {
        "strict_groups": [["cab0e6ec685fae67a4aff0b5"]],
        "acceptable_chunk_ids": [],
        "partial_chunk_ids": ["dc85a08303f682e606ec5e99", "dec415603d4b1d295e449fd2"],
        "annotation_provenance": "manual_source_check_exact_recommendation",
    },
    # C1 contains background references to the tests, but not the CPG statement
    # recommending the Phalen, Tinel, and Durkan tests.
    "FTR-074": {
        "strict_groups": [], "acceptable_chunk_ids": [],
        "partial_chunk_ids": ["6f155341839d5bc2ac35ff3c"],
        "annotation_provenance": "gold_recommendation_missing_partial_test_mentions_only",
    },
    # C1 includes the pulmonary-hypertension question background but not its
    # recommendation-strength statement.
    "FTR-079": {
        "strict_groups": [], "acceptable_chunk_ids": [],
        "partial_chunk_ids": ["f293fdac5bc628c47d7a52b9"],
        "annotation_provenance": "gold_recommendation_missing_background_only",
    },
}


def _norm_tokens(value: Any) -> List[str]:
    text = str(value or "").lower().replace("–", "-").replace("—", "-")
    return [t for t in re.findall(r"[a-z0-9]+", text) if len(t) > 1 and t not in STOPWORDS]


def _json_cell(value: Any) -> Any:
    if not value:
        return []
    try:
        result = json.loads(value)
        return result if isinstance(result, (list, dict)) else []
    except (TypeError, json.JSONDecodeError):
        return []


def _load_chunks(chunks_dir: Path) -> Dict[str, Dict[str, Any]]:
    chunks: Dict[str, Dict[str, Any]] = {}
    for path in sorted(chunks_dir.glob("*.chunks.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data.get("chunks", []) if isinstance(data, dict) else data
        for chunk in records:
            if isinstance(chunk, dict) and chunk.get("chunk_id") and chunk.get("text"):
                chunks[str(chunk["chunk_id"])] = chunk
    if not chunks:
        raise FileNotFoundError(f"No chunks found in {chunks_dir}")
    return chunks


def _page_hint(value: Any) -> int | None:
    match = re.search(r"(?:PDF\s*(?:p\.?|s\.?))\s*(\d+)", str(value or ""), re.I)
    return int(match.group(1)) if match else None


def _map_passage(
    passage: str, page: int | None, source_document: str, question: str,
    chunks: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Map a cited source passage to C1 chunks by lexical coverage and page."""
    terms = set(_norm_tokens(passage))
    if len(terms) < 5:
        return {"strict": [], "acceptable": [], "partial_candidates": [], "status": "too_little_text"}

    by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    doc_terms: Dict[str, Set[str]] = {}
    for chunk in chunks.values():
        doc = str((chunk.get("metadata") or {}).get("doc_name") or "")
        if doc:
            by_doc[doc].append(chunk)
            doc_terms.setdefault(doc, set()).update(_norm_tokens(doc))
    # Use rare topic words from the workbook's source title to keep common
    # words in a quoted sentence from mapping it into an unrelated guideline.
    source_parts = [part.strip() for part in re.split(r"\s+\+\s+", source_document) if part.strip()]
    if not source_parts:
        source_parts = [source_document]
    generic = STOPWORDS | {
        "clinical", "practice", "guideline", "physical", "therapy", "management",
        "revision", "update", "people", "adults", "individuals", "version",
        "recommendation", "patients", "and", "for", "with", "the", "of",
    }
    doc_freq: Dict[str, int] = defaultdict(int)
    for vocab in doc_terms.values():
        for token in vocab:
            doc_freq[token] += 1
    doc_count = max(1, len(doc_terms))
    selected_docs: List[str] = []
    for part in source_parts:
        source_terms = set(_norm_tokens(part)) - generic
        if not source_terms:
            continue
        def title_score(doc: str) -> float:
            vocab = doc_terms[doc]
            weights = {t: 1.0 + (doc_count / (1 + doc_freq[t])) for t in source_terms}
            denom = sum(weights.values()) or 1.0
            return sum(w for t, w in weights.items() if t in vocab) / denom
        ordered = sorted(((title_score(doc), doc) for doc in by_doc), reverse=True)
        if ordered and ordered[0][0] >= 0.10:
            selected_docs.append(ordered[0][1])
    selected_docs = list(dict.fromkeys(selected_docs))
    if not selected_docs:
        return {"strict": [], "acceptable": [], "partial_candidates": [], "status": "source_document_unmatched"}

    strict: List[str] = []
    acceptable: List[str] = []
    partial: List[str] = []
    best_coverage = 0.0
    for doc in selected_docs:
        ranked: List[tuple[float, float, Dict[str, Any]]] = []
        for chunk in by_doc[doc]:
            text_terms = set(_norm_tokens(chunk.get("text", "")))
            coverage = len(terms & text_terms) / len(terms)
            meta = chunk.get("metadata") or {}
            start, end = meta.get("page_start"), meta.get("page_end")
            same_page = bool(page and start and int(start) <= page <= int(end or start))
            ranked.append((coverage + (0.12 if same_page else 0.0), coverage, chunk))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        doc_best = max((entry[1] for entry in ranked), default=0.0)
        best_coverage = max(best_coverage, doc_best)
        page_strict = []
        for _, coverage, chunk in ranked:
            meta = chunk.get("metadata") or {}
            start, end = meta.get("page_start"), meta.get("page_end")
            same_page = bool(page and start and int(start) <= page <= int(end or start))
            if coverage >= 0.70 and same_page:
                page_strict.append(str(chunk["chunk_id"]))
            elif coverage >= 0.82:
                acceptable.append(str(chunk["chunk_id"]))
            elif coverage >= 0.35:
                partial.append(str(chunk["chunk_id"]))
        if page_strict:
            strict.extend(page_strict)
        else:
            # Page references can use a document's printed page numbering.
            # When it does not match PDF page metadata, use the best quoted-text
            # match in the already matched source document.
            strict.extend(str(chunk["chunk_id"]) for _, coverage, chunk in ranked if coverage >= 0.70)

    status = "mapped_passage_page" if strict and page else "mapped_passage_text" if strict else "unresolved"
    return {
        "strict": list(dict.fromkeys(strict)),
        "acceptable": list(dict.fromkeys(acceptable)),
        "partial_candidates": list(dict.fromkeys(partial[:12])),
        "status": status,
        "best_passage_coverage": round(best_coverage, 4),
        "matched_doc_name": selected_docs,
    }


def _groups_from_cell(value: Any) -> List[List[str]]:
    parsed = _json_cell(value)
    groups: List[List[str]] = []
    if isinstance(parsed, list):
        for group in parsed:
            if isinstance(group, list):
                ids = [str(x) for x in group if x]
                if ids:
                    groups.append(ids)
            elif isinstance(group, str) and group:
                groups.append([group])
    return groups


def _question_rows(workbook_path: Path, count: int) -> List[Dict[str, Any]]:
    from openpyxl import load_workbook

    book = load_workbook(workbook_path, read_only=False, data_only=True)
    sheet = book["Question Bank"]
    headers = {str(sheet.cell(1, col).value): col for col in range(1, sheet.max_column + 1)}
    result = []
    for row in range(2, min(sheet.max_row, count + 1) + 1):
        value = lambda name: sheet.cell(row, headers[name]).value
        result.append({
            "id": str(value("FTR Code")),
            "question": str(value("Clinical Question (English)") or "").strip(),
            "reference_answer": str(value("Expert Reference Answer (English)") or "").strip(),
            "source_passage": str(value("Supporting Source Passage (English Gold)") or "").strip(),
            "source_location": str(value("Source PDF Page and Section") or "").strip(),
            "source_document": str(value("Guideline Name and Year/Version") or "").strip(),
            "answerability": str(value("Answerability Label") or "").strip(),
            "legacy_gold_ids": _json_cell(value("Gold Chunk IDs (13,895 Corpus, JSON)")),
            "strict_ids": _json_cell(value("Mapped Strict Canonical IDs (13,895 Corpus, JSON)")),
            "strict_groups": _groups_from_cell(value("Gold Evidence Groups (13,895 Corpus, JSON)")),
            "acceptable_ids": _json_cell(value("Accepted Full-Support Alternatives (13,895 Corpus, JSON)")),
            "partial_groups": _json_cell(value("Partial Relevance Groups (13,895 Corpus, JSON)")),
            "mapping_status": str(value("Gold Mapping Status") or "").strip(),
            "gold_review_note": str(value("Gold Review / Audit Note") or "").strip(),
        })
    book.close()
    return result


def prepare_annotations(
    questions: Sequence[Dict[str, Any]], chunks: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    known = set(chunks)
    annotations = []
    for q in questions:
        source_groups = q["strict_groups"] or [[str(x) for x in q["strict_ids"] if x]]
        if not any(source_groups):
            source_groups = [[str(x) for x in q["legacy_gold_ids"] if x]]
        strict_groups = [[chunk_id for chunk_id in group if chunk_id in known] for group in source_groups]
        strict_groups = [group for group in strict_groups if group]
        strict_ids = list(dict.fromkeys(chunk_id for group in strict_groups for chunk_id in group))
        acceptable_ids = [str(x) for x in q["acceptable_ids"] if str(x) in known]
        partial_ids = []
        for group in q["partial_groups"] if isinstance(q["partial_groups"], list) else []:
            if isinstance(group, dict):
                partial_ids.extend(str(x) for x in group.get("chunk_ids", []) if str(x) in known)
        partial_ids = list(dict.fromkeys(partial_ids))

        passage_map = {"status": "existing_ids", "strict": [], "acceptable": [], "partial_candidates": []}
        if not strict_ids and q["answerability"].lower() == "answerable":
            passage_map = _map_passage(q["source_passage"], _page_hint(q["source_location"]), q["source_document"], q["question"], chunks)
            strict_ids = passage_map["strict"]
            strict_groups = [strict_ids.copy()] if strict_ids else []
            acceptable_ids = list(dict.fromkeys(acceptable_ids + passage_map["acceptable"]))
            # Candidate partials stay explicit candidates until reviewed. They
            # are not silently counted as adjudicated Partial relevance.
        elif strict_groups and q["legacy_gold_ids"]:
            missing = [str(x) for x in q["legacy_gold_ids"] if str(x) not in known]
            if missing:
                passage_map = _map_passage(q["source_passage"], _page_hint(q["source_location"]), q["source_document"], q["question"], chunks)
                additions = [x for x in passage_map["strict"] if x not in strict_ids]
                if additions:
                    strict_groups.append(additions)
                    strict_ids.extend(additions)
                    acceptable_ids = list(dict.fromkeys(acceptable_ids + passage_map["acceptable"]))

        override = MANUAL_OVERRIDES.get(q["id"])
        if override:
            strict_groups = [
                [str(x) for x in group if str(x) in known]
                for group in override.get("strict_groups", [])
            ]
            strict_groups = [group for group in strict_groups if group]
            strict_ids = list(dict.fromkeys(x for group in strict_groups for x in group))
            acceptable_ids = [str(x) for x in override.get("acceptable_chunk_ids", []) if str(x) in known]
            partial_ids = list(dict.fromkeys(
                str(x) for x in override.get("partial_chunk_ids", []) if str(x) in known
            ))
            passage_map["status"] = override["annotation_provenance"]

        excluded = q["answerability"].lower() != "answerable"
        annotations.append({
            "id": q["id"],
            "question": q["question"],
            "reference_answer": q["reference_answer"],
            "source_document": q["source_document"],
            "source_location": q["source_location"],
            "source_passage": q["source_passage"],
            "answerability": q["answerability"],
            "excluded_from_classic_recall": excluded,
            "strict_groups": strict_groups,
            "strict_chunk_ids": list(dict.fromkeys(strict_ids)),
            "acceptable_chunk_ids": list(dict.fromkeys(acceptable_ids)),
            "partial_chunk_ids": partial_ids,
            "partial_candidates_for_review": passage_map.get("partial_candidates", []),
            "annotation_provenance": passage_map.get("status", "existing_ids"),
            "passage_match_coverage": passage_map.get("best_passage_coverage"),
            "matched_doc_name": passage_map.get("matched_doc_name"),
            "legacy_mapping_status": q["mapping_status"],
            "gold_review_note": q["gold_review_note"],
        })
    return annotations


def _recall(hits: Iterable[str], labels: Sequence[str]) -> float | None:
    unique = set(labels)
    return (len(set(hits) & unique) / len(unique)) if unique else None


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--question-count", type=int, default=100)
    parser.add_argument("--dense-top-n", type=int, default=40)
    parser.add_argument("--bm25-top-n", type=int, default=40)
    parser.add_argument("--rrf-top-k", type=int, default=20)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["FTR_CHUNKS_DIR"] = str(args.chunks_dir.resolve())
    os.environ.setdefault("FTR_VECTOR_DB_DIR", str((args.out_dir / "vector_db").resolve()))
    os.environ.setdefault("FTR_VECTOR_COLLECTION", "ftr_c1_recall100")

    chunks = _load_chunks(args.chunks_dir)
    questions = _question_rows(args.workbook, args.question_count)
    annotations = prepare_annotations(questions, chunks)
    _write_json(args.out_dir / "gold_annotations.json", annotations)
    benchmark = [
        {"id": row["id"], "question": row["question"], "gold_chunk_ids": row["strict_chunk_ids"]}
        for row in annotations if not row["excluded_from_classic_recall"] and row["strict_chunk_ids"]
    ]
    _write_json(args.out_dir / "benchmark.json", benchmark)

    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(
        bm25_retriever=BM25Retriever(chunks_dir=args.chunks_dir, metadata_mode="off"),
        dense_top_n=args.dense_top_n,
        bm25_top_n=args.bm25_top_n,
    )
    results = []
    errors = []
    started = time.perf_counter()
    for index, row in enumerate(annotations, start=1):
        if row["excluded_from_classic_recall"]:
            results.append({"id": row["id"], "status": "excluded_answerability", "retrieved": []})
            continue
        try:
            found = retriever.search(row["question"], n_results=args.rrf_top_k)
            ranked = found.get("results", [])
            top5 = ranked[:5]
            ids = [str(item.get("id", "")) for item in top5]
            groups = [set(group) for group in row["strict_groups"] if group]
            complete_group_hit = any(group.issubset(set(ids)) for group in groups)
            strict = _recall(ids, row["strict_chunk_ids"])
            acceptable = _recall(ids, row["acceptable_chunk_ids"])
            partial = _recall(ids, row["partial_chunk_ids"])
            combined_gold_ids = list(dict.fromkeys(
                row["strict_chunk_ids"] + row["acceptable_chunk_ids"] + row["partial_chunk_ids"]
            ))
            combined_recall = _recall(ids, combined_gold_ids)
            rel_total = 3 * len(set(row["strict_chunk_ids"])) + 2 * len(set(row["acceptable_chunk_ids"])) + len(set(row["partial_chunk_ids"]))
            graded_hits = (
                3 * len(set(ids) & set(row["strict_chunk_ids"]))
                + 2 * len(set(ids) & set(row["acceptable_chunk_ids"]))
                + len(set(ids) & set(row["partial_chunk_ids"]))
            )
            results.append({
                "id": row["id"], "status": "scored", "strict_recall@5": strict,
                "acceptable_recall@5": acceptable, "partial_recall@5": partial,
                "combined_relevance_recall@5": combined_recall,
                "combined_gold_chunk_count": len(set(combined_gold_ids)),
                "combined_gold_hits@5": len(set(ids) & set(combined_gold_ids)),
                "combined_any_hit@5": bool(set(ids) & set(combined_gold_ids)),
                "graded_recall@5": graded_hits / rel_total if rel_total else None,
                "strict_chunk_count": len(set(row["strict_chunk_ids"])),
                "acceptable_chunk_count": len(set(row["acceptable_chunk_ids"])),
                "partial_chunk_count": len(set(row["partial_chunk_ids"])),
                "any_strict_hit@5": bool(set(ids) & set(row["strict_chunk_ids"])),
                "strict_group_complete@5": complete_group_hit,
                "retrieved": [
                    {"rank": rank, "chunk_id": chunk_id,
                     "doc_name": (top5[rank - 1].get("metadata") or {}).get("doc_name"),
                     "page_start": (top5[rank - 1].get("metadata") or {}).get("page_start"),
                     "excerpt": " ".join(str(top5[rank - 1].get("document") or "").split())[:420]}
                    for rank, chunk_id in enumerate(ids, start=1)
                ],
                "rrf_top20": [
                    {"rank": rank, "chunk_id": str(item.get("id", "")),
                     "doc_name": (item.get("metadata") or {}).get("doc_name"),
                     "page_start": (item.get("metadata") or {}).get("page_start")}
                    for rank, item in enumerate(ranked[:args.rrf_top_k], start=1)
                ],
            })
        except Exception as exc:
            errors.append({"id": row["id"], "error": f"{type(exc).__name__}: {exc}"})
            results.append({"id": row["id"], "status": "error", "error": str(exc), "retrieved": []})
        if index % 10 == 0:
            print(f"processed {index}/{len(annotations)} questions", flush=True)

    elapsed = time.perf_counter() - started
    _write_json(args.out_dir / "results.json", results)
    _write_json(args.out_dir / "errors.json", errors)
    scored = [r for r in results if r.get("status") == "scored"]
    strict_scored = [r for r in scored if r.get("strict_chunk_count", 0) > 0]
    acceptable_scored = [r for r in scored if r.get("acceptable_chunk_count", 0) > 0]
    partial_scored = [r for r in scored if r.get("partial_chunk_count", 0) > 0]
    combined_scored = [r for r in scored if r.get("combined_gold_chunk_count", 0) > 0]
    answerable_count = sum(not row["excluded_from_classic_recall"] for row in annotations)
    strict_hits = sum(bool(r.get("any_strict_hit@5")) for r in scored)
    strict_group_hits = sum(bool(r.get("strict_group_complete@5")) for r in scored)
    summary = {
        "protocol": "Exploratory first-100 C1 retrieval, TÜBİTAK 1002-A V7 corpus",
        "condition": "C1 Structure-aware",
        "retrieval": "Dense Qwen3-Embedding 0.6B + BM25 text-only + RRF",
        "question_count": len(annotations),
        "scored_answerable_count": len(scored),
        "strict_gold_annotated_question_count": len(strict_scored),
        "excluded_answerability_count": sum(r["excluded_from_classic_recall"] for r in annotations),
        "unmapped_answerable_count": sum(
            r["answerability"].lower() == "answerable" and not r["strict_chunk_ids"] for r in annotations
        ),
        "strict_chunk_recall_at_5_macro": round(sum(r["strict_recall@5"] or 0 for r in strict_scored) / len(strict_scored), 6) if strict_scored else None,
        "strict_chunk_recall_at_5_micro": round(
            sum((r["strict_recall@5"] or 0) * r["strict_chunk_count"] for r in strict_scored)
            / max(1, sum(r["strict_chunk_count"] for r in strict_scored)), 6) if strict_scored else None,
        "acceptable_recall_at_5_macro": round(sum(r["acceptable_recall@5"] or 0 for r in acceptable_scored) / len(acceptable_scored), 6) if acceptable_scored else None,
        "acceptable_gold_annotated_question_count": len(acceptable_scored),
        "partial_recall_at_5_macro": round(sum(r["partial_recall@5"] or 0 for r in partial_scored) / len(partial_scored), 6) if partial_scored else None,
        "partial_gold_annotated_question_count": len(partial_scored),
        "combined_relevance_gold_question_count": len(combined_scored),
        "combined_relevance_gold_chunk_count": sum(r["combined_gold_chunk_count"] for r in combined_scored),
        "combined_relevance_hits_at_5": sum(r["combined_gold_hits@5"] for r in combined_scored),
        "combined_relevance_recall_at_5_macro": round(sum(r["combined_relevance_recall@5"] or 0 for r in combined_scored) / len(combined_scored), 6) if combined_scored else None,
        "combined_relevance_recall_at_5_micro": round(sum(r["combined_gold_hits@5"] for r in combined_scored) / max(1, sum(r["combined_gold_chunk_count"] for r in combined_scored)), 6) if combined_scored else None,
        "combined_relevance_question_hit_at_5": round(sum(bool(r.get("combined_any_hit@5")) for r in combined_scored) / len(combined_scored), 6) if combined_scored else None,
        "combined_relevance_question_hit_at_5_all_answerable": round(sum(bool(r.get("combined_any_hit@5")) for r in scored) / answerable_count, 6) if answerable_count else None,
        "graded_recall_at_5_macro": round(sum(r["graded_recall@5"] or 0 for r in scored) / len(scored), 6) if scored else None,
        "strict_question_hit_at_5_annotated": round(strict_hits / len(strict_scored), 6) if strict_scored else None,
        "strict_question_hit_at_5_all_answerable": round(strict_hits / answerable_count, 6) if answerable_count else None,
        "strict_group_complete_at_5_annotated": round(strict_group_hits / len(strict_scored), 6) if strict_scored else None,
        "strict_group_complete_at_5_all_answerable": round(strict_group_hits / answerable_count, 6) if answerable_count else None,
        "errors": len(errors),
        "elapsed_seconds": round(elapsed, 2),
        "embedding_model": os.getenv("FTR_EMBEDDING_MODEL", "qwen3-embedding:0.6b"),
        "dense_top_n": args.dense_top_n,
        "bm25_top_n": args.bm25_top_n,
        "rrf_top_k": args.rrf_top_k,
        "partial_label_note": "Partial IDs are inherited from existing workbook annotations; passage-matching candidates are separately retained for review.",
        "gold_mapping_note": "Existing IDs are reused only when present in this C1 corpus. Missing answerable mappings use cited source passage and page against C1 chunk text.",
    }
    _write_json(args.out_dir / "summary.json", summary)
    with (args.out_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as file:
        fields = ["id", "status", "strict_recall@5", "acceptable_recall@5", "partial_recall@5", "combined_relevance_recall@5", "combined_gold_chunk_count", "combined_gold_hits@5", "combined_any_hit@5", "graded_recall@5", "any_strict_hit@5", "strict_group_complete@5", "strict_chunk_count", "acceptable_chunk_count", "partial_chunk_count"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    _write_json(args.out_dir / "run_manifest.json", summary | {
        "workbook": str(args.workbook.resolve()),
        "chunks_dir": str(args.chunks_dir.resolve()),
        "chunk_count": len(chunks),
        "annotation_output": str((args.out_dir / "gold_annotations.json").resolve()),
        "benchmark_output": str((args.out_dir / "benchmark.json").resolve()),
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
