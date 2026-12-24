# EXP-RAG

Reproducible research code for chunking and retrieval experiments on English physiotherapy guideline questions.

## Repository contents

This repository contains source code, experiment definitions and reproducibility instructions. It excludes original source guideline PDFs, input benchmark and metadata spreadsheets, local model weights, API credentials, vector databases, generated embeddings, cached model scores and result workbooks. See `.gitignore`.

Inputs must be obtained through authorized local sources. Place guideline PDFs under `data/input/`. The experiment setup also expects the 200-question expert benchmark and a 20-column metadata workbook. Paths are configured in `src/audit.py`. These files are not included.

## Environment

Python 3.11 or 3.12 is recommended. Use CUDA-enabled PyTorch for practical local BGE/Jina reranking. Ollama must be installed for `qwen3-embedding:0.6b`.

```sh
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
```

Download reranker weights through an authorized network connection and record exact model revisions in a local run manifest. Store API credentials in environment variables. Never commit credentials.

## Experiment outline

1. Generate C1, C2 and C3 chunks with scripts in `src/chunking/`.
2. Attach per-guideline metadata using the local workbook. The schema includes 14 clinical fields and six administrative or provenance fields.
3. Index extracted chunk text for dense retrieval. Enable searchable semantic metadata in BM25 for M1 and M3.
4. Prepend the 14 clinical guideline fields to BGE/Jina passage input for M2 and M3. Reranker input is truncated at its configured token limit.
5. Retrieve 40 dense and 40 BM25 candidates. Combine with weighted RRF using dense weight 1.0, BM25 weight 0.85 and k=60.
6. Rerank the first 20 RRF candidates with BGE and Jina, then fuse their rankings with equal-weight RRF.
7. Reuse JEV evaluations keyed by exact question and passage text. Do not submit cached pairs again. New TypeSafe requests require `TYPESAFE_API_KEY`.
8. Score Strict, Acceptable and Partial evidence with grouped multi-chunk logic. IDs in an `all_of` alternative are jointly required. Alternatives within a unit are interchangeable.
9. Expand selected answer context through parent links. The evaluated capped mode uses a 12,000-character context budget.

The run-specific scripts and results discussed in the experiment report remain local artifacts. They include reviewed benchmark labels, guideline passages and score caches, and are not included in this repository.

## Evaluation

Hit@K indicates whether at least one evidence unit is covered. Recall@K is the fraction of required units covered, macro-averaged over eligible questions. Full Hit@K requires every unit. Strict uses canonical evidence. Acceptable includes Strict and approved equivalent evidence. Partial evidence is reported separately.

The first 100 questions are development data. Measurements are exploratory and have not received independent clinical expert approval. C1 and C3 share identical child text in the current local run. Parent expansion affects answer context while retrieval ranks remain shared.

## Source and redistribution

Guideline PDFs and expert benchmark files are intentionally excluded. Confirm redistribution rights for inputs before use. No open-source license is declared. Add one after the repository owners select it.

See [CHUNKING_DECISIONS.md](CHUNKING_DECISIONS.md) for chunking and metadata design.
