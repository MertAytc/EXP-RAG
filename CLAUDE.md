# Repository guidance

- Keep source guideline PDFs, benchmark workbooks, credentials, local model files, caches and generated outputs out of Git.
- Preserve grouped gold semantics. IDs in an `all_of` alternative are jointly required. Alternatives within one evidence unit are interchangeable.
- Dense retrieval receives extracted chunk text only. BM25 metadata and the fourteen-field reranker prefix are separate experiment factors.
- Reuse existing JEV scores by exact question and passage text. Do not submit a cached pair to the external API again.
- Record model revisions, run configuration, input hashes and metric eligibility with experiment results.
- Keep clinical expert approval distinct from automated text and source-consistency checks.
