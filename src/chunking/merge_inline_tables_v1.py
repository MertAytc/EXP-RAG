from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.chunking.chunker_context_tables_v1 import (
    attach_guideline_metadata,
    load_guideline_metadata,
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return " ".join(value.split())


def parse_ids(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        pieces = value
    else:
        pieces = str(value or "").split(";")
    return list(dict.fromkeys(str(piece).strip() for piece in pieces if str(piece).strip()))


def map_neighbor_id(
    chunk_id: str,
    current_by_id: dict[str, dict[str, Any]],
    base_by_id: dict[str, dict[str, Any]],
    base_chunks: list[dict[str, Any]],
    table_page: int,
    table_section: str | None,
) -> str | None:
    current = current_by_id.get(chunk_id)
    if chunk_id in base_by_id:
        return chunk_id
    if current is None:
        return None
    current_meta = current.get("metadata") or {}
    legacy_id = current_meta.get("legacy_chunk_id")
    if legacy_id and str(legacy_id) in base_by_id:
        return str(legacy_id)
    source_text = normalize(current.get("text"))
    candidates = []
    for base in base_chunks:
        meta = base.get("metadata") or {}
        if meta.get("chunk_type") == "table":
            continue
        start = int(meta.get("page_start") or 0)
        end = int(meta.get("page_end") or start)
        if table_page and start and end and (end < table_page - 1 or start > table_page + 1):
            continue
        if table_section and meta.get("section_id") not in {None, "", table_section}:
            continue
        base_text = normalize(base.get("text"))
        if not source_text or not base_text:
            continue
        if source_text in base_text or base_text in source_text:
            page_distance = min(abs(table_page - start), abs(table_page - end)) if table_page and start else 99
            candidates.append((page_distance, abs(len(base_text) - len(source_text)), str(base["chunk_id"])))
    if candidates:
        return min(candidates)[2]
    return None


def nearest_base_neighbor(
    base_chunks: list[dict[str, Any]],
    table_page: int,
    table_section: str | None,
    side: str,
) -> str | None:
    candidates = reversed(base_chunks) if side == "before" else iter(base_chunks)
    for chunk in candidates:
        metadata = chunk.get("metadata") or {}
        if metadata.get("chunk_type") in {"table", "references"}:
            continue
        page_value = metadata.get("page_end" if side == "before" else "page_start")
        page = int(page_value or 0)
        if table_page and page and abs(table_page - page) > 1:
            if (side == "before" and page < table_page) or (side == "after" and page > table_page):
                break
            continue
        same_section = table_section and metadata.get("section_id") == table_section
        adjacent_page = page in ({table_page, table_page - 1} if side == "before"
                                 else {table_page, table_page + 1})
        if same_section or adjacent_page:
            return str(chunk.get("chunk_id"))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge inline table chunks into legacy prose chunks while preserving every base prose ID and text."
    )
    parser.add_argument("--inline-dir", default="data/processed/chunks_context_tables_v1")
    parser.add_argument("--legacy-dir", default="data/processed/chunks_source_corrected_20261028")
    parser.add_argument("--metadata", default="data/processed/guideline_metadata_v1/guideline_metadata.json")
    args = parser.parse_args()
    inline_dir, legacy_dir = Path(args.inline_dir), Path(args.legacy_dir)
    metadata_by_name = load_guideline_metadata(Path(args.metadata))
    inline_files = sorted(inline_dir.glob("*.chunks.json"))
    total_base = total_tables = total_final = 0
    missing_neighbor_links: list[dict[str, Any]] = []
    document_reports = []

    for inline_path in inline_files:
        inline_data = read_json(inline_path)
        document_name = str(inline_data.get("document") or inline_path.name.removesuffix(".chunks.json") + ".pdf")
        legacy_path = legacy_dir / inline_path.name
        if not legacy_path.exists():
            raise FileNotFoundError(f"No legacy prose chunks found for {document_name}: {legacy_path}")
        base_data = read_json(legacy_path)
        base_chunks = [dict(chunk) for chunk in base_data.get("chunks", [])]
        inline_chunks = inline_data.get("chunks", [])
        table_chunks = [dict(chunk) for chunk in inline_chunks
                        if (chunk.get("metadata") or {}).get("chunk_type") == "table"]
        current_by_id = {str(chunk.get("chunk_id")): chunk for chunk in inline_chunks if chunk.get("chunk_id")}
        base_by_id = {str(chunk.get("chunk_id")): chunk for chunk in base_chunks if chunk.get("chunk_id")}
        base_position = {chunk_id: index for index, chunk_id in enumerate(base_by_id)}

        buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for table_chunk in table_chunks:
            metadata = table_chunk.setdefault("metadata", {})
            page = int(metadata.get("page_start") or 0)
            before = [
                mapped for linked in parse_ids(metadata.get("context_before_chunk_ids"))
                if (mapped := map_neighbor_id(linked, current_by_id, base_by_id, base_chunks,
                                              page, metadata.get("section_id")))
            ]
            after = [
                mapped for linked in parse_ids(metadata.get("context_after_chunk_ids"))
                if (mapped := map_neighbor_id(linked, current_by_id, base_by_id, base_chunks,
                                              page, metadata.get("section_id")))
            ]
            before = list(dict.fromkeys(before))
            after = list(dict.fromkeys(after))
            if not before:
                fallback = nearest_base_neighbor(base_chunks, page, metadata.get("section_id"), "before")
                if fallback:
                    before = [fallback]
            if not after:
                fallback = nearest_base_neighbor(base_chunks, page, metadata.get("section_id"), "after")
                if fallback:
                    after = [fallback]
            metadata["context_before_chunk_ids"] = "; ".join(before)
            metadata["context_after_chunk_ids"] = "; ".join(after)
            metadata["related_text_chunk_ids"] = "; ".join(dict.fromkeys(before + after))

            before_positions = [base_position[value] for value in before if value in base_position]
            after_positions = [base_position[value] for value in after if value in base_position]
            if before_positions and after_positions:
                left, right = max(before_positions), min(after_positions)
                slot = right if left <= right else left + 1
            elif after_positions:
                slot = min(after_positions)
            elif before_positions:
                slot = max(before_positions) + 1
            else:
                slot = next((i for i, chunk in enumerate(base_chunks)
                             if int((chunk.get("metadata") or {}).get("page_start") or 0) >= page and page),
                            len(base_chunks))
            if not before:
                missing_neighbor_links.append({"document": document_name, "table_id": metadata.get("table_id"), "side": "before"})
            if not after:
                missing_neighbor_links.append({"document": document_name, "table_id": metadata.get("table_id"), "side": "after"})
            buckets[max(0, min(slot, len(base_chunks)))].append(table_chunk)

        # Preserve the original prose/list/recommendation chunks as-is, adding only
        # candidate document metadata plus a null commentary field.
        for chunk in base_chunks:
            chunk.setdefault("commented_text", None)
        merged = []
        for index in range(len(base_chunks) + 1):
            merged.extend(buckets.get(index, []))
            if index < len(base_chunks):
                merged.append(base_chunks[index])
        for index, chunk in enumerate(merged):
            chunk.setdefault("commented_text", None)
            chunk.setdefault("metadata", {})["prev_chunk_id"] = merged[index - 1]["chunk_id"] if index else None
            chunk["metadata"]["next_chunk_id"] = merged[index + 1]["chunk_id"] if index + 1 < len(merged) else None

        output = dict(base_data)
        output["schema_version"] = inline_data.get("schema_version", "2.4")
        output["chunker_version"] = "structure-aware-multifamily-2.16-inline-tables-context"
        output["document"] = document_name
        output["chunks"] = merged
        attach_guideline_metadata(output, metadata_by_name.get(document_name.strip().casefold()))
        statistics = dict(output.get("statistics") or {})
        statistics["chunk_count"] = len(merged)
        statistics["table_chunk_count"] = len(table_chunks)
        output["statistics"] = statistics
        inline_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

        total_base += len(base_chunks)
        total_tables += len(table_chunks)
        total_final += len(merged)
        document_reports.append({"document": document_name, "base_prose_chunks": len(base_chunks),
                                 "inline_table_chunks": len(table_chunks), "final_chunks": len(merged),
                                 "guideline_metadata_attached": bool(metadata_by_name.get(document_name.strip().casefold()))})

    # Refresh the corpus-level report's core counts; retain other extraction diagnostics.
    report_path = inline_dir / "_quality_report.json"
    report = read_json(report_path)
    report["chunker_version"] = "structure-aware-multifamily-2.16-inline-tables-context"
    report["total_chunks"] = total_final
    report["total_table_records"] = len({
        (chunk.get("metadata") or {}).get("table_id")
        for path in inline_files for chunk in read_json(path).get("chunks", [])
        if (chunk.get("metadata") or {}).get("chunk_type") == "table"
    })
    report["total_inline_table_chunks"] = total_tables
    report["prose_base_chunks_preserved"] = total_base
    report["tables_written_as_sidecars"] = False
    missing_neighbor_links = list({
        (row["document"], row["table_id"], row["side"]): row
        for row in missing_neighbor_links
    }.values())
    final_chunks = [
        chunk for path in inline_files for chunk in read_json(path).get("chunks", [])
    ]
    quality = dict(report.get("corpus_quality_totals") or {})
    type_counts = Counter((chunk.get("metadata") or {}).get("chunk_type", "paragraph") for chunk in final_chunks)
    token_counts = [int((chunk.get("metadata") or {}).get("token_count") or 0) for chunk in final_chunks]
    non_atomic = [chunk for chunk in final_chunks
                  if (chunk.get("metadata") or {}).get("chunk_type") not in {"recommendation", "table", "references"}]
    recommendation_chunks = [chunk for chunk in final_chunks
                             if (chunk.get("metadata") or {}).get("chunk_type") == "recommendation"]
    orphan_count = sum(not (chunk.get("metadata") or {}).get("section_path") for chunk in final_chunks)
    no_span_count = sum(not (chunk.get("metadata") or {}).get("source_spans") for chunk in final_chunks)
    no_page_count = sum((chunk.get("metadata") or {}).get("page_start") is None for chunk in final_chunks)
    duplicate_counts = Counter(normalize(chunk.get("text")) for chunk in final_chunks if chunk.get("text"))
    quality.update({
        "chunk_count": len(final_chunks),
        "table_chunk_count": type_counts.get("table", 0),
        "recommendation_chunk_count": type_counts.get("recommendation", 0),
        "short_under_30_count": sum(count < 30 for count in token_counts),
        "short_under_30_excluding_atomic_count": sum(
            int((chunk.get("metadata") or {}).get("token_count") or 0) < 30 for chunk in non_atomic
        ),
        "chunks_over_char_target": sum(len(chunk.get("text", "")) > 3000 for chunk in final_chunks),
        "chunks_missing_section_id": sum(not (chunk.get("metadata") or {}).get("section_id") for chunk in final_chunks),
        "orphan_chunk_count": orphan_count,
        "orphan_chunk_ratio": round(orphan_count / len(final_chunks), 4) if final_chunks else 0,
        "chunks_without_source_spans_count": no_span_count,
        "chunks_without_page_metadata_count": no_page_count,
        "recommendation_chunks_without_recommendation_id_count": sum(
            not (chunk.get("metadata") or {}).get("recommendation_id") for chunk in recommendation_chunks
        ),
        "duplicate_normalized_text_extra_chunks_count": sum(count - 1 for count in duplicate_counts.values() if count > 1),
        "legacy_chunk_id_matched_count": total_base,
        "legacy_chunk_id_unmatched_count": total_tables,
    })
    report["corpus_quality_totals"] = quality
    report["total_orphan_chunks"] = orphan_count
    report["orphan_chunk_ratio"] = quality["orphan_chunk_ratio"]
    report["inline_merge"] = {"documents": document_reports, "unlinked_table_sides": missing_neighbor_links}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    merge_report = {
        "documents": len(document_reports), "base_prose_chunks_preserved": total_base,
        "inline_table_chunks": total_tables, "final_chunks": total_final,
        "tables_without_before_or_after_link": len(missing_neighbor_links),
        "unlinked_table_sides": missing_neighbor_links,
        "output_dir": str(inline_dir),
    }
    (inline_dir / "inline_merge_report.json").write_text(
        json.dumps(merge_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(merge_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
