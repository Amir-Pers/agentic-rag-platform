# Phase 12 — Hybrid Retrieval & Reranking Architecture

## 1. Overview

Phase 12 focuses on improving the retrieval layer of the RAG system.

The system previously relied primarily on semantic retrieval using vector embeddings. In this phase, the retrieval architecture was extended to support **hybrid retrieval**, combining:

- Semantic retrieval
- Keyword retrieval
  - BM25
  - PostgreSQL FTS
- Score normalization
- Weighted score fusion
- A unified hybrid retrieval interface
- A reranking stage on top of the hybrid candidate pool

The goal is to make retrieval more robust for both:

- Semantic/conceptual queries
- Exact keyword/entity queries

This phase also establishes an architecture that can later support multiple organizations, departments, knowledge bases, and specialized RAG pipelines.

---

# 2. Existing RAG Architecture

The current retrieval flow is conceptually:

```text
User Query
    │
    ▼
Query Embedding
    │
    ▼
Semantic Retrieval
    │
    ▼
Relevant Chunks
    │
    ▼
Context Construction
    │
    ▼
LLM
    │
    ▼
Structured RAG Response
````

Semantic retrieval uses PostgreSQL + pgvector.

The query is converted into an embedding and compared against stored chunk embeddings using cosine distance.

---

# 3. Problem With Semantic-Only Retrieval

Semantic search is strong at understanding meaning, but it can be weaker for queries where exact terms are important.

Examples:

```text
لغو رزرو هتل عباسی
```

```text
صبحانه هتل
```

```text
هتل عباسی
```

For these queries, exact lexical matches such as:

* hotel names
* section names
* specific terms
* names of organizations
* product/service names
* dates
* codes
* identifiers

can be highly valuable.

Therefore, semantic retrieval alone is not sufficient for the final retrieval architecture.

---

# 4. Hybrid Retrieval Decision

The retrieval architecture was changed to:

```text
                         User Query
                             │
              ┌──────────────┴──────────────┐
              │                             │
              ▼                             ▼
       Semantic Search                Keyword Search
         pgvector                    BM25 / FTS
              │                             │
              ▼                             ▼
       Semantic Results              Keyword Results
              │                             │
              └──────────────┬──────────────┘
                             ▼
                       Score Fusion
                             │
                             ▼
                     Hybrid Ranked Results
```

The important architectural decision is that semantic and keyword retrieval remain **independent components**.

They are not tightly coupled to each other.

---

# 5. Retrieval Components

The retrieval layer is divided into separate responsibilities.

## 5.1 Semantic Retrieval

File:

```text
rag/retrieval.py
```

Main function:

```python
retrieve(
    query: str,
    top_k: int = 5,
)
```

Responsibilities:

1. Validate the query.
2. Generate the query embedding.
3. Execute semantic search.
4. Return the most semantically similar chunks.

Semantic retrieval uses cosine distance.

In pgvector:

```sql
rc.embedding <=> %s
```

Lower distance means higher similarity.

The returned result contains:

```python
{
    "id": ...,
    "document_id": ...,
    "chunk_index": ...,
    "content": ...,
    "source": ...,
    "page": ...,
    "section": ...,
    "distance": ...
}
```

---

# 6. Keyword Retrieval

Keyword retrieval is abstracted behind a unified interface.

File:

```text
rag/keyword_search.py
```

Main function:

```python
retrieve_keyword(
    query: str,
    top_k: int = 5,
    engine: str = "bm25",
)
```

The caller does not need to know the internal implementation of the selected keyword engine.

The engine can be changed through:

```python
engine="bm25"
```

or:

```python
engine="fts"
```

This provides a clean abstraction for future keyword retrieval implementations.

---

# 7. BM25

BM25 is currently supported as one of the keyword retrieval engines.

BM25 is useful when exact or lexical relevance matters.

Typical examples:

```text
لغو رزرو هتل عباسی
```

where terms such as:

```text
لغو
رزرو
عباسی
```

provide strong lexical signals.

BM25 scores are higher for more relevant documents.

Therefore:

```text
Higher BM25 score = better
```

---

# 8. PostgreSQL FTS

PostgreSQL Full-Text Search is also supported.

The FTS implementation provides an alternative keyword retrieval engine without changing the public retrieval API.

This allows the system to compare:

```text
BM25
```

against:

```text
PostgreSQL FTS
```

and select the better implementation based on future evaluation.

The architecture intentionally avoids making the rest of the RAG system dependent on a specific keyword search engine.

---

# 9. Hybrid Search

File:

```text
rag/hybrid_search.py
```

Main function:

```python
retrieve_hybrid(
    query: str,
    semantic_top_k: int = 10,
    keyword_top_k: int = 10,
    keyword_engine: str = "bm25",
)
```

The function retrieves candidates from both systems.

Conceptually:

```python
semantic_results = retrieve(
    query=query,
    top_k=semantic_top_k,
)

keyword_results = retrieve_keyword(
    query=query,
    top_k=keyword_top_k,
    engine=keyword_engine,
)
```

The two result sets are then combined.

---

# 10. Candidate Pool

The first version of hybrid retrieval builds a candidate pool from:

```text
Semantic Results
+
Keyword Results
```

Duplicate chunks are removed using the stable database chunk ID:

```python
result["id"]
```

This is important because the same chunk can be returned by both retrieval systems.

Example:

```text
Semantic:
    chunk 5
    chunk 10
    chunk 20

Keyword:
    chunk 5
    chunk 30
    chunk 40
```

Candidate pool:

```text
chunk 5
chunk 10
chunk 20
chunk 30
chunk 40
```

Chunk `5` appears only once.

---

# 11. Score Normalization

Semantic and keyword retrieval produce different score types.

Semantic retrieval currently returns:

```text
cosine distance
```

where:

```text
lower = better
```

Keyword retrieval returns a relevance score where:

```text
higher = better
```

These scores cannot be directly added.

For example:

```text
semantic distance = 0.42
BM25 score = 6.63
```

These values are not directly comparable.

Therefore, Phase 12 introduced score normalization.

---

# 12. Semantic Relevance Conversion

Semantic cosine distance is converted into a relevance score:

```python
semantic_score = 1.0 - distance
```

Therefore:

```text
lower distance
        ↓
higher semantic score
```

Example:

```text
distance = 0.20
semantic score = 0.80
```

and:

```text
distance = 0.50
semantic score = 0.50
```

---

# 13. Min-Max Normalization

File:

```text
rag/score_fusion.py
```

Main function:

```python
normalize_scores(
    scores: list[float],
)
```

Scores are normalized into:

```text
[0, 1]
```

using Min-Max normalization:

```text
normalized =
    (score - minimum)
    /
    (maximum - minimum)
```

This allows scores from different retrieval systems to participate in weighted fusion.

If all scores are identical, the implementation returns:

```text
1.0
```

for every score.

This avoids division by zero.

---

# 14. Score Fusion

Main function:

```python
fuse_retrieval_results(
    semantic_results,
    keyword_results,
    semantic_weight=0.6,
    keyword_weight=0.4,
)
```

The current fusion formula is:

```text
hybrid_score =
    semantic_weight × semantic_score
    +
    keyword_weight × keyword_score
```

Default weights:

```text
semantic_weight = 0.6
keyword_weight  = 0.4
```

The final results are sorted by:

```text
hybrid_score DESC
```

with chunk ID used as a deterministic secondary ordering key.

---

# 15. Missing Retrieval Signals

A chunk may be returned by only one retrieval system.

For example:

```text
Semantic:
    chunk A

Keyword:
    chunk B
```

For chunk A:

```text
semantic_score = actual score
keyword_score = 0
```

For chunk B:

```text
semantic_score = 0
keyword_score = actual score
```

This allows the hybrid system to preserve candidates found by either retrieval mechanism.

---

# 16. Important Design Decision: Weighting

During real-corpus testing, keyword retrieval sometimes produced strong exact matches, but it could also introduce chunks that were lexically related without being semantically useful.

Example:

```text
Query:
لغو رزرو هتل عباسی
```

A keyword engine can strongly match:

```text
عباسی
```

even if the chunk is a general hotel description rather than the cancellation-policy section.

Semantic retrieval is generally better at understanding that:

```text
لغو رزرو
```

is asking for the cancellation-policy section.

Therefore, the current architecture intentionally gives semantic retrieval a higher default weight:

```text
Semantic = 0.6
Keyword  = 0.4
```

The weights are configuration parameters and are not hard-coded architectural assumptions.

Future evaluation may change these values.

---

# 17. BM25 vs FTS Decision

Both BM25 and FTS were tested against the real hotel corpus.

Current observation:

```text
BM25 performed slightly better than FTS
```

Therefore the current default is:

```python
keyword_engine="bm25"
```

However, FTS remains supported because:

1. It provides an alternative retrieval strategy.
2. It allows future benchmarking.
3. The architecture is not coupled to BM25.
4. A future keyword engine can be added without modifying the hybrid pipeline.

---

# 18. Real Corpus Testing

The retrieval system was tested against the actual hotel knowledge base.

Current corpus:

```text
hotels/
├── abbasi.pdf
├── burj_al_arab.pdf
├── chamran.pdf
├── dariush.pdf
├── darvishi.pdf
├── espinas_palace.pdf
├── four_seasons_baku.pdf
├── ghasre_talaee.pdf
├── hilton_istanbul.pdf
└── parsian_azadi.pdf
```

Each hotel document contains the following major sections:

```text
معرفی و امکانات هتل
لغو رزرو
قوانین
ورود‌خروج
صبحانه
```

Testing uses real user-like questions rather than synthetic retrieval-only queries.

Examples include:

```text
لغو رزرو هتل عباسی
```

and:

```text
صبحانه هتل
```

The tests compare:

* Semantic retrieval
* BM25 retrieval
* FTS retrieval
* Hybrid retrieval

---

# 19. Retrieval Result Metadata

Hybrid results expose the individual retrieval signals for debugging and evaluation.

Each result can contain:

```text
Hybrid Score
Semantic Score
Keyword Score
Distance
Original Keyword Score
```

as well as the normal chunk metadata:

```text
Chunk ID
Document ID
Chunk Index
Source
Page
Section
Content
```

This is intentional.

The system should not hide retrieval signals during development because they are required for:

* debugging
* evaluation
* weight tuning
* ranking analysis
* regression testing

---

# 20. Separation of Responsibilities

The current architecture follows this separation:

```text
retrieval.py
    ↓
Semantic retrieval only

keyword_search.py
    ↓
Keyword retrieval abstraction

hybrid_search.py
    ↓
Candidate retrieval + combination

score_fusion.py
    ↓
Score normalization + weighted fusion

reranker/service.py
    ↓
Optional reranking of the hybrid candidate pool

rag_pipeline.py
    ↓
Application-level RAG orchestration
```

Each module has one primary responsibility.

---

# 21. Why Score Fusion Is Separate From Hybrid Search

`hybrid_search.py` should not contain the mathematical implementation of score fusion.

Instead:

```text
hybrid_search
        │
        ├── semantic retrieval
        │
        ├── keyword retrieval
        │
        └── score fusion
                │
                ▼
        score_fusion.py
```

This separation allows the fusion algorithm to evolve independently.

Future fusion strategies could include:

```text
Weighted Sum
RRF
Rank-based fusion
Learned fusion
```

without redesigning the retrieval interfaces.

---

# 21.1 Reranking Stage

Hybrid retrieval alone is a first-pass ranking based on embeddings and lexical scores. An optional reranking stage sits after it, re-scoring the candidate pool with a cross-encoder that looks directly at each `(query, chunk)` pair rather than at precomputed vectors:

```text
Hybrid Candidate Pool
        │
        ▼
    Reranker
        │
        ▼
  Reranked Top-K
```

This lets the pipeline correct cases where hybrid search over-ranks a chunk that is lexically or semantically close to the query but not actually the most relevant one — for example, a general hotel-description chunk outranking the specific cancellation-policy chunk.

Reranking is optional and off by default; hybrid retrieval already produces a usable ranking on its own.

---

# 21.2 Reranker Abstraction

File:

```text
rag/reranker/service.py
```

Main function:

```python
get_reranker(
    engine: str = "none",
) -> BaseReranker
```

Supported engines:

```text
bge
jina
none
```

Like keyword retrieval, the reranker sits behind a single interface — `BaseReranker.rerank(query, candidates, top_k)` — so the RAG pipeline is not coupled to a specific reranking model. `"none"` returns a no-op reranker that passes the hybrid ranking through unchanged, which is what keeps reranking optional rather than mandatory.

BGE and Jina each run as a separate model server (via `llama.cpp`), reached through a shared `LlamaCppClient`.

`rerank()` returns the same chunk dicts produced by hybrid search, with one field added:

```text
reranker_score
```

**Important:** `reranker_score` is only meaningful for ordering candidates *within the same query and the same engine*. BGE and Jina do not share a score scale — BGE's scores are unbounded and typically positive, while Jina's can be negative. The two must never be compared to each other directly, and no fixed threshold should be applied across engines.

---

# 22. Current RAG Pipeline

The existing RAG pipeline is responsible for:

```text
Question
   │
   ▼
Retrieval
   │
   ▼
Reranking (optional)
   │
   ▼
Context Construction
   │
   ▼
Prompt Construction
   │
   ▼
Structured LLM
   │
   ▼
Source Mapping
   │
   ▼
RAGResponse
```

The retrieval implementation can evolve independently from the answer-generation layer.

This separation is important for future RAG types.

---

# 23. Future Multi-RAG Architecture

The final platform is expected to support:

```text
Organization
    │
    ├── Department A
    │      ├── RAG A1
    │      └── RAG A2
    │
    ├── Department B
    │      ├── RAG B1
    │      └── RAG B2
    │
    └── Department C
           └── RAG C1
```

Therefore, retrieval components should remain configurable.

Important configurable components include:

```text
Embedding Model
Vector Store
Keyword Engine
Semantic Top-K
Keyword Top-K
Semantic Weight
Keyword Weight
Reranker Engine
```

The system should avoid assumptions such as:

```text
"the platform always uses BM25"
```

or:

```text
"the platform always uses one embedding model"
```

---

# 24. Configuration Over Hard-Coding

Retrieval behavior should be controlled through configuration.

For example:

```python
retrieve_hybrid(
    query=query,
    semantic_top_k=10,
    keyword_top_k=10,
    keyword_engine="bm25",
)
```

Future configuration may look conceptually like:

```python
RetrievalConfig(
    semantic_top_k=10,
    keyword_top_k=10,
    keyword_engine="bm25",
    semantic_weight=0.6,
    keyword_weight=0.4,
    reranker="bge",
)
```

The exact configuration mechanism can be introduced later.

The architectural principle is:

> Retrieval strategies and their parameters must be replaceable without rewriting the RAG pipeline.

---

# 25. Testing Strategy

Every retrieval component should have unit tests.

Required areas include:

## Semantic Retrieval

* Empty query
* Invalid `top_k`
* Invalid embedding dimension
* Successful retrieval

## Keyword Retrieval

* Empty query
* Invalid `top_k`
* BM25
* FTS
* Invalid engine

## Hybrid Retrieval

* Empty query
* Invalid semantic `top_k`
* Invalid keyword `top_k`
* Duplicate chunk removal
* Semantic-only candidates
* Keyword-only candidates
* Mixed candidates

## Score Fusion

* Empty scores
* Identical scores
* Min-Max normalization
* Semantic distance conversion
* Keyword normalization
* Weighted fusion
* Missing signals
* Invalid weights
* Deterministic ordering

## Reranking

* Invalid/unsupported engine
* `"none"` passes hybrid order through unchanged
* Reranked order can differ from hybrid order
* `top_k` is respected

---

# 26. Real-Corpus Evaluation

Unit tests are not sufficient for retrieval quality.

The project therefore uses a separate real-corpus evaluation suite.

The evaluation should record:

```text
Query
Configuration
Result Count
Rank
Hybrid Score
Semantic Score
Keyword Score
Reranker Score
Distance
Original Keyword Score
Chunk ID
Document ID
Source
Page
Section
Content
```

This makes it possible to compare retrieval behavior between versions.

---

# 27. Output Logging

Retrieval evaluation output should be stored in the project's output directory.

Example:

```text
output/
└── hybrid_search/
    └── ...
```

The exact filename can include:

* engine
* test name
* timestamp

The purpose is to preserve experimental results and make retrieval changes reproducible.

---

# 28. Current Architecture

The current retrieval architecture can be summarized as:

```text
                         ┌──────────────────────┐
                         │      User Query      │
                         └──────────┬───────────┘
                                    │
                  ┌─────────────────┴─────────────────┐
                  │                                   │
                  ▼                                   ▼
        ┌───────────────────┐              ┌───────────────────┐
        │ Semantic Retrieval│              │ Keyword Retrieval │
        │     pgvector      │              │   BM25 / FTS      │
        └─────────┬─────────┘              └─────────┬─────────┘
                  │                                   │
                  │ distance                          │ score
                  ▼                                   ▼
        ┌───────────────────┐              ┌───────────────────┐
        │ Score Conversion   │              │ Score Normalization│
        │ 1 - distance       │              │     Min-Max       │
        └─────────┬─────────┘              └─────────┬─────────┘
                  │                                   │
                  └─────────────────┬─────────────────┘
                                    ▼
                         ┌──────────────────────┐
                         │     Score Fusion     │
                         │  Semantic / Keyword  │
                         │       Weights        │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Hybrid Ranked Chunks │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │      Reranking        │
                         │  bge / jina / none    │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   RAG Context        │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │        LLM           │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │    RAGResponse       │
                         └──────────────────────┘
```

---

# 29. Architectural Principles Established in Phase 12

The following principles were established:

### 1. Retrieval is modular

Semantic and keyword retrieval are independent components.

### 2. Keyword search is pluggable

BM25 and FTS are exposed through the same retrieval interface.

### 3. Retrieval scores must be normalized

Different retrieval systems produce incompatible score ranges and directions.

### 4. Fusion is independent

Score fusion is implemented separately from retrieval.

### 5. Hybrid retrieval is configurable

Top-K values, keyword engine, and fusion weights should not be architectural constants.

### 6. Real-corpus evaluation is required

Retrieval quality cannot be determined solely through unit tests.

### 7. Retrieval metadata should remain observable

Scores and ranking signals must be available during development and evaluation.

### 8. The RAG pipeline should not depend on a specific retrieval implementation

The application layer should consume a retrieval interface rather than depend directly on BM25, FTS, pgvector, or a specific reranking model.

### 9. The architecture must support future RAG instances

The system is expected to eventually serve multiple organizations, departments, and knowledge bases.

### 10. Reranking is optional, not mandatory

The pipeline must behave correctly with `reranker="none"`, so reranking is an enhancement layered on top of hybrid retrieval rather than a hard dependency.

### 11. Reranker scores are not cross-comparable

Different reranking models produce scores on different, sometimes overlapping-but-not-equivalent scales. Score comparisons and thresholds are only valid within a single engine.


---

# 30. Reranking Stage — Completed

The reranking stage described in earlier drafts of this document as the next architectural step has been implemented and evaluated against the real corpus (see Section 21.1 / 21.2).

The remaining open items are the ones already listed as unchecked in Section 30:

```text
Final production tuning
Retrieval evaluation metrics
Automated benchmark dataset
Production configuration layer
```

These will be addressed in later phases.

---

# 31. Summary

Phase 12 changes the retrieval architecture from a semantic-only design into a modular hybrid retrieval system with an optional reranking stage on top.

The resulting architecture combines:

```text
Semantic Search
+
Keyword Search
+
Score Normalization
+
Weighted Fusion
+
Reranking (BGE / Jina / none)
```

while keeping each component independently replaceable.

The main architectural objective is not merely improving a single search query.

The objective is establishing a retrieval foundation that can later scale to:

```text
Multiple Organizations
        ↓
Multiple Departments
        ↓
Multiple Knowledge Bases
        ↓
Multiple RAG Pipelines
        ↓
Configurable Retrieval Strategies
```

without requiring fundamental changes to the core RAG architecture.