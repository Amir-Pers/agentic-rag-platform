# RAG Architecture

## 1. Overview

The RAG system is designed as an independent core service that can be accessed by Django through an API or application interface.

Django is responsible for the real-time chat layer, while the RAG and Agentic components remain independent from Django. Document ingestion is a separate, offline CLI process and does not go through Django or any admin UI.

### High-Level Architecture

````text
                    ┌────────────────────┐
                    │  Offline CLI Tools  │
                    │ (ingest_documents)  │
                    └──────────┬──────────┘
                               │ PDF
                               ▼
                    ┌────────────────────┐
                    │ Document Pipeline  │
                    └──────────┬──────────┘
                               │
                     Processing / Chunking
                               │
                            BGE-M3
                               │
                               ▼
                        ┌──────────────┐
                        │   pgvector   │
                        └──────┬───────┘
                               ▲
                               │
User ──→ Django ──→ Agent / RAG
                       │
                       ▼
                   Retrieval
                       │
              ┌────────┴────────┐
              ▼                 ▼
        Semantic Search        BM25
              │                 │
              └────────┬────────┘
                       ▼
                 Hybrid Search
                       │
                       ▼
                  Candidate Pool
                       │
                       ▼
                    Reranker
                    (Optional)
                       │
                       ▼
                  Final Top-K
                       │
                       ▼
                 Relevant Context
                       │
                       ▼
                   Qwen3-8B
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
          Answer              Sources

````

The query path is:

````text
User
  ↓
Django
  ↓
Agent / RAG
  ↓
Retrieval
  ↓
Relevant Context
  ↓
Qwen3-8B
  ↓
Answer + Sources
````

---

## 2. Responsibilities

### Django

Django is responsible for:

* Real-time chat interface (Channels / WebSocket)
* API endpoints
* User interaction
* Passing user requests to the RAG/Agent system
* Returning results to the user

Django is not responsible for the internal RAG logic, and it is not the entry point for document ingestion — ingestion runs as a standalone CLI process, independent of the running web app.

### RAG Core

The RAG core is responsible for:

* Document processing
* Text extraction
* Chunking
* Embedding generation
* Vector storage
* Retrieval
* Context construction
* Answer generation
* Source information

### Agent

The Agent will later be responsible for selecting and combining different tools such as:

* RAG Tool
* SQL Tool
* Weather Tool

The RAG pipeline should therefore remain usable independently as a Tool.

---

# 3. Document Ingestion Pipeline

For the initial MVP, the system accepts PDF documents only. Ingestion is performed offline via CLI scripts against a local documents folder — there is no admin-panel upload flow.

````text
Documents Folder (local PDFs)
  ↓
CLI Ingestion Script
  ↓
PDF Loader
  ↓
Text Extraction
  ↓
Text Cleaning
  ↓
Metadata
  ↓
Chunking
  ↓
BGE-M3
  ↓
PostgreSQL + pgvector
````

## 3.1 PDF Processing

The ingestion pipeline must:

1. Load the PDF.
2. Extract its text.
3. Clean the extracted text.
4. Preserve relevant document metadata.
5. Split the document into chunks.
6. Generate embeddings for each chunk using BGE-M3.
7. Store chunks, embeddings, and metadata in PostgreSQL/pgvector.

## 3.2 Chunk Metadata

Each chunk should preserve enough metadata to identify its original source.

Initial metadata:

````json
{
  "document_id": 123,
  "document_name": "cancellation_policy.pdf",
  "page": 4,
  "section": "Cancellation Policy",
  "chunk_id": 456
}
````

The metadata structure may be extended later when dynamic and multi-tenant RAG is implemented.

Future metadata may include:

````text
organization_id
department_id
rag_id
document_id
page
section
chunk_id
````

These fields are intentionally outside the scope of the initial MVP architecture.

---

# 4. Retrieval Pipeline

The retrieval system must be configurable so that different retrieval strategies can be evaluated later.

## 4.1 Retrieval Architecture

````text
                         User Query
                             │
                             ▼
                       ┌───────────┐
                       │ Retrieval │
                       └─────┬─────┘
                             │
              ┌──────────────┴──────────────┐
              │                             │
              ▼                             ▼
      Semantic Search                    BM25
          BGE-M3                          │
              │                           │
              └─────────────┬─────────────┘
                            ▼
                    Hybrid Search
                            │
                            ▼
                    Candidate Pool
                            │
                            ▼
                       Reranker
                       (Optional)
                            │
                            ▼
                      Final Top-K
                            │
                            ▼
                    Relevant Context
````

## 4.2 Semantic Search

The semantic retrieval path uses BGE-M3.

````text
User Query
    ↓
BGE-M3
    ↓
Query Embedding
    ↓
pgvector
    ↓
Semantic Candidates
````

## 4.3 BM25

BM25 is supported as a lexical retrieval strategy.

It may be used independently or together with semantic search.

## 4.4 Hybrid Search

Hybrid search combines:

* Semantic Search
* BM25

The initial architecture supports both retrieval methods even though the MVP baseline may start with semantic search only.

## 4.5 Candidate Pool

Semantic and BM25 retrieval may each return a configurable number of candidates.

Example:

````text
Semantic Candidate K = 20
BM25 Candidate K     = 20

             ↓

        Candidate Pool
````

## 4.6 Reranking

A reranker is an optional stage after candidate generation.

````text
Semantic / BM25
       ↓
Candidate Pool
       ↓
Reranker
       ↓
Final Top-K
````

The reranker is responsible for selecting the most relevant chunks from the candidate pool.

The initial MVP does not require the reranker to be enabled.

## 4.7 Configurable Retrieval Parameters

The retrieval system should support configuration for:

````text
retrieval_strategy
semantic_candidate_k
bm25_candidate_k
final_top_k
reranker
````

Initial conceptual configuration:

````text
retrieval_strategy = semantic
semantic_candidate_k = 20
bm25_candidate_k = 20
final_top_k = 5
reranker = disabled
````

These values are initial configuration choices and are not final optimized values.

Final values will be determined through evaluation.

---

# 5. Answer Generation Pipeline

The answer generation stage uses Qwen3-8B.

````text
User Query
     │
     ▼
Retriever
     │
     ▼
Relevant Chunks
     │
     ▼
Context Builder
     │
     ▼
Prompt
     │
     ├── System Instructions
     ├── User Question
     └── Retrieved Context
     │
     ▼
Qwen3-8B
     │
     ▼
Answer
````

## 5.1 Grounded Generation

Qwen3-8B must generate answers based on the retrieved context.

The model must not use its internal knowledge to fill missing information from the knowledge base.

If the retrieved context does not contain sufficient information to answer the question, the system must not generate a speculative answer.

---

# 6. Source and Citation Format

Sources are part of the RAG result and must be returned separately from the generated answer.

The LLM is not responsible for generating document names, page numbers, or other source metadata.

Source information comes from the metadata stored with retrieved chunks.

## 6.1 Result Format

Conceptually, a RAG response has the following structure:

````json
{
  "answer": "The cancellation is free up to 48 hours before check-in.",
  "sources": [
    {
      "document_id": 123,
      "document_name": "cancellation_policy.pdf",
      "page": 4,
      "chunk_id": 456
    }
  ]
}
````

## 6.2 Source Responsibility

````text
Retriever
    ↓
Relevant Chunks
    ↓
Chunk Metadata
    ↓
Sources
````

The answer and its sources are therefore produced from separate responsibilities:

* LLM → Answer
* Retriever → Relevant Chunks
* Chunk Metadata → Source Information

This prevents the LLM from inventing document names or page numbers.

---

# 7. Unanswerable Questions

The system must explicitly handle questions that cannot be answered from the available documents.

## 7.1 No Relevant Context

If retrieval does not produce sufficiently relevant context:

````text
User Query
    ↓
Retrieval
    ↓
No Sufficiently Relevant Context
    ↓
Information Not Found
````

The system should return a response equivalent to:

````json
{
  "answer": "I could not find this information in the available documents.",
  "sources": []
}
````

## 7.2 Insufficiently Relevant Context

A relevance threshold may later be used to determine whether retrieved context is sufficiently relevant.

Conceptually:

````text
retrieval_score >= threshold
        ↓
   Use Context

retrieval_score < threshold
        ↓
   Information Not Found
````

The threshold is intentionally not fixed at this stage.

It will be determined through evaluation using the project's evaluation dataset.

## 7.3 No Hallucination

The RAG system must not use the LLM's general knowledge to answer questions when the required information is unavailable in the knowledge base.

The expected behavior is:

````text
No reliable context
        ↓
No generated factual answer
        ↓
Information Not Found
````

---

# 8. RAG Data Flow

## 8.1 Indexing Flow

````text
PDF (local documents folder)
 ↓
CLI Ingestion Script
 ↓
Text Extraction
 ↓
Cleaning
 ↓
Metadata
 ↓
Chunking
 ↓
BGE-M3
 ↓
PostgreSQL + pgvector
````

## 8.2 Query Flow

````text
User Question
 ↓
BGE-M3
 ↓
Retrieval
 ↓
Candidate Pool
 ↓
Optional Reranker
 ↓
Final Top-K
 ↓
Context Builder
 ↓
Qwen3-8B
 ↓
Answer + Sources
````

---

# 9. Architectural Principles

The following principles define the initial RAG architecture:

1. Django is the real-time application/API layer.
2. The RAG core remains independent from Django.
3. PDF is the only supported document format in the initial MVP.
4. Document ingestion is a standalone, offline CLI process, independent of Django.
5. BGE-M3 is the selected embedding model.
6. PostgreSQL + pgvector is used for vector storage and semantic retrieval.
7. Retrieval is configurable.
8. Semantic Search is the initial retrieval baseline.
9. BM25 and Hybrid Search are supported architectural options.
10. Reranking is optional.
11. Final Top-K is configurable.
12. Qwen3-8B generates answers from retrieved context.
13. The LLM must not invent missing information.
14. Sources are returned as structured metadata.
15. Source metadata is derived from retrieved chunks, not generated by the LLM.
16. Unanswerable questions must result in an explicit "information not found" response.
17. Retrieval thresholds and optimization parameters will be determined through evaluation rather than arbitrary fixed values.