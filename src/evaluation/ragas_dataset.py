"""Prepare a generated response and its evidence for RAGAS."""
from typing import Any, Dict, List

RAGAS_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall",
    "context_entity_recall",
    "factual_correctness_f1",
    "semantic_similarity",
    "noise_sensitivity_relevant",
)

EXPECTED_BEHAVIOR = {
    "retrieval": (
        "Answer the clinical question directly from retrieved clinical sources. "
        "Cite important claims with the source numbers. If retrieved evidence is "
        "insufficient, say so and do not guess."
    ),
    "metadata_attribution": (
        "Identify the correct source document. Use catalog year only as the year "
        "recorded in corpus metadata; distinguish it from publication, revision, "
        "and filename dates unless retrieved text explicitly connects them. Cite "
        "metadata and text sources. State when the distinction is not established."
    ),
    "clarification_behavior": (
        "Ask concise clarifying questions before selecting an exercise. Do not "
        "diagnose or recommend a condition-specific exercise based only on generic pain."
    ),
    "excluded_invalid_gold": (
        "Answer only if the retrieved context directly supports the requested "
        "details. Otherwise state that the details are not specified; do not infer them."
    ),
    "pending_gold": (
        "Use only retrieved evidence. If it does not establish a universal value or "
        "recommendation, say that it is not specified; do not invent one."
    ),
}


def create_row(
    question: Dict[str, Any],
    context: Dict[str, Any],
    chunk_ids: List[str],
    metadata_results: List[Dict[str, Any]],
    answer_result: Any,
    model: str,
) -> Dict[str, Any]:
    track = question.get("evaluation_track") or "retrieval"
    row: Dict[str, Any] = {
        "question_id": question["id"],
        "evaluation_track": track,
        "expected_behavior": EXPECTED_BEHAVIOR.get(track, EXPECTED_BEHAVIOR["retrieval"]),
        "user_input": question["question"],
        "retrieved_contexts": context["retrieved_contexts"],
        # Preserve only the model's text. Post-generation citation diagnostics
        # remain in separate boolean fields and must not enter RAGAS response.
        "response": answer_result.english_answer or answer_result.answer,
        "reference": question.get("gold_answer") or "",
        "reference_passage": question.get("gold_passage") or "",
        "reference_review_note": question.get("gold_chunk_review_note") or "",
        "retrieved_chunk_ids": chunk_ids,
        "metadata_source_documents": [hit["doc_name"] for hit in metadata_results],
        "context_sources": [
            {
                "source_number": source["source_number"],
                "source_kind": source["source_kind"],
                "chunk_id": source.get("chunk_id"),
                "document_name": source.get("doc_name"),
                "organization": source.get("organization"),
                "catalog_year": source.get("year"),
            }
            for source in context["sources"]
        ],
        "generation_model": model,
        "grounded_citation_valid": answer_result.grounded,
        "insufficient_evidence": answer_result.insufficient_evidence,
        "out_of_scope": answer_result.out_of_scope,
    }
    for metric in RAGAS_METRICS:
        row[metric] = None
    return row
