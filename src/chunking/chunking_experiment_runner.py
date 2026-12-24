"""Run one TÜBİTAK V7 chunking condition into its own output directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from src.chunking import chunker_context_tables_v1 as chunker


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "input"
METADATA_WORKBOOK = ROOT / "guideline_metadata_workbook_.xlsx"
OUTPUT_ROOT = ROOT / "outputs"
MAX_CHARS = 3000
OVERLAP_CHARS = 300


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add_parent_records(output_dir: Path) -> int:
    """Create section parents and attach stable parent IDs to child chunks."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    files = sorted(output_dir.glob("*.chunks.json"))
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        doc_name = str(payload.get("document") or path.name.removesuffix(".chunks.json"))
        for chunk in payload.get("chunks", []):
            metadata = chunk.setdefault("metadata", {})
            section_id = str(metadata.get("section_id") or "root")
            key = (doc_name, section_id)
            parent = groups.setdefault(key, {
                "doc_name": doc_name,
                "section_id": section_id,
                "section_path": metadata.get("section_path") or [],
                "children": [],
            })
            parent["children"].append(chunk)

    parents = []
    ids_by_key = {}
    for (doc_name, section_id), group in groups.items():
        parent_id = "par_" + hashlib.sha256(f"{doc_name}|{section_id}".encode("utf-8")).hexdigest()[:20]
        ids_by_key[(doc_name, section_id)] = parent_id
        parent_text = "\n\n".join(
            str(child.get("text") or "").strip()
            for child in group["children"]
            if str(child.get("text") or "").strip()
        )
        parents.append({
            "parent_id": parent_id,
            "doc_name": doc_name,
            "section_id": section_id,
            "section_path": group["section_path"],
            "child_chunk_ids": [str(child.get("chunk_id") or "") for child in group["children"]],
            "text": parent_text,
        })

    count = 0
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        doc_name = str(payload.get("document") or path.name.removesuffix(".chunks.json"))
        for chunk in payload.get("chunks", []):
            metadata = chunk.setdefault("metadata", {})
            section_id = str(metadata.get("section_id") or "root")
            metadata["parent_id"] = ids_by_key[(doc_name, section_id)]
            metadata["parent_section_id"] = section_id
            count += 1
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with (output_dir / "parents.jsonl").open("w", encoding="utf-8") as file:
        for parent in parents:
            file.write(json.dumps(parent, ensure_ascii=False) + "\n")
    return len(parents)


def run(condition: str) -> Path:
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"PDF input directory not found: {INPUT_DIR}")
    if not METADATA_WORKBOOK.is_file():
        raise FileNotFoundError(f"Guideline metadata workbook not found: {METADATA_WORKBOOK}")
    pdfs = sorted(INPUT_DIR.glob("*.pdf"))
    if len(pdfs) != 52:
        raise ValueError(f"Expected the verified 52-source corpus, found {len(pdfs)} PDFs.")

    output_dir = OUTPUT_ROOT / f"{condition}_chunking"
    output_dir.mkdir(parents=True, exist_ok=False)
    merge_prose = condition != "C2"
    chunker.run(
        INPUT_DIR,
        output_dir,
        MAX_CHARS,
        OVERLAP_CHARS if merge_prose else 0,
        None,
        True,
        extract_tables=True,
        guideline_metadata_path=METADATA_WORKBOOK,
        merge_prose=merge_prose,
    )

    parent_count = add_parent_records(output_dir) if condition in {"C2", "C3"} else 0
    quality_path = output_dir / "_quality_report.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
    manifest = {
        "protocol": "TÜBİTAK 1002-A V7 chunking comparison",
        "condition": condition,
        "corpus_pdf_count": len(pdfs),
        "source_sha256": {path.name: sha256(path) for path in pdfs},
        "metadata_workbook": METADATA_WORKBOOK.name,
        "metadata_workbook_sha256": sha256(METADATA_WORKBOOK),
        "max_chars": MAX_CHARS,
        "overlap_chars": OVERLAP_CHARS if merge_prose else 0,
        "merge_adjacent_prose": merge_prose,
        "parent_representation": "section-level parent records in parents.jsonl" if parent_count else None,
        "parent_count": parent_count,
        "total_chunks": quality.get("total_chunks"),
        "chunker_version": quality.get("chunker_version"),
        "quality_report": "_quality_report.json",
    }
    (output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("C1", "C2", "C3"))
    args = parser.parse_args()
    print(run(args.condition))


if __name__ == "__main__":
    main()
