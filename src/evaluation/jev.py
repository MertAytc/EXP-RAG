"""JEV scoring and evidence group recall from run_1002a_jev_pilot.py."""
import json
import math
import urllib.error
import urllib.request

from src.retrieval.retrieval_utils import normalize_chunk_id

ENDPOINT = "https://api.typesafe.ai/v1/systemone"
RUBRICS = {
    "relevance": (0.25, "How directly does the passage address the clinical question?"),
    "support": (0.40, "How strongly does the passage itself support a substantive answer?"),
    "specificity": (0.20, "How specifically does the passage match the population, intervention or issue asked about?"),
    "sufficiency": (0.15, "How usable is this passage as evidence for the answer, either independently or alongside complementary evidence? Judge only the contribution shown by this passage."),
}
LEVELS = ["Absent", "Weak", "Partial", "Strong", "Complete"]


def evaluate(key, model, question, passage):
    payload = {
        "model": model,
        "state": {"question": question, "passage": passage},
        "questions": {
            name: {"type": "score", "instructions": instruction, "criteria": LEVELS}
            for name, (_, instruction) in RUBRICS.items()
        },
    }
    request = urllib.request.Request(
        ENDPOINT, data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for _ in range(2):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in {401, 403, 404, 422, 429}:
                raise SystemExit(f"TypeSafe API returned HTTP {error.code}") from None
            continue
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict) or raw.get("model") != model:
            raise SystemExit("TypeSafe returned an unexpected model identifier.")
        try:
            scores = {
                name: float(raw["answers"][name]["score"]) / (len(LEVELS) - 1)
                for name in RUBRICS
            }
        except (KeyError, TypeError, ValueError):
            continue
        if all(math.isfinite(value) and 0 <= value <= 1 for value in scores.values()):
            return {"scores": scores, "raw": raw}
    return None


def recall_at_five(ranking, groups):
    hits = {normalize_chunk_id(cid) for cid in ranking[:5]}
    return sum(bool(hits & group) for group in groups) / len(groups)


def rerank(original, results):
    """Keep the fusion order if any candidate lacks a JEV result."""
    if not all(results.get(cid) for cid in original):
        return original
    return sorted(
        original,
        key=lambda cid: -sum(
            results[cid]["scores"][name] * weight
            for name, (weight, _) in RUBRICS.items()
        ),
    )
