# agentic-rag-platform

The project starts with a Hotel use case to implement and validate the core RAG and Agentic AI architecture. After validating the basic system, it will be extended to support dynamic Organizations, Departments, and independent RAGs.

---

### Technology Stack

- Backend: Django
- AI Framework: LangChain
- LLM: Qwen3-8B
- LLM Runtime (Development): Ollama
- Embedding Model: BGE-M3
- Embedding Runtime (Development): Ollama
- Reranking Model: bge-reranker-v2-m3-Q4_K_M, jina-reranker-v2-base-multilingual-Q4_K_M, None
- Reranking Runtime (Development): llama.cpp
- Database: PostgreSQL
- Vector Database: PostgreSQL + pgvector
- External API: Open-Meteo
- Agent LLM: z-ai/glm-5.3-flash
- Frontend: Django Channels, Websocket

---

# 🗺️ Roadmap

> **Roadmap principle:** Build and validate the system incrementally.  
> Each phase should be implemented, tested, committed, and then marked as completed.
>
> **Embedding decision:** BGE-M3 is the selected embedding model, so the roadmap does **not**
> include a separate embedding-model selection/comparison phase.

---

## Phase 0 — Project Setup & Architecture

- [x] Define project scope and requirements
- [x] Design initial system architecture
- [x] Create GitHub repository
- [x] Configure `.gitignore`
- [x] Create initial project structure
- [x] Setup Django
- [x] Setup PostgreSQL
- [x] Setup pgvector
- [x] Configure environment variables
- [x] Create `.env.example`

---

## Phase 1 — RAG Architecture Definition

Define the interfaces and responsibilities of the core RAG pipeline before implementation.

- [x] Define the RAG architecture
- [x] Define the document ingestion pipeline
- [x] Define the retrieval pipeline
- [x] Define the answer generation pipeline
- [x] Define source/citation format
- [x] Define behavior for unanswerable questions

### Target Pipeline

```text
Documents
    ↓
Document Processing
    ↓
Chunking
    ↓
BGE-M3 Embeddings
    ↓
PostgreSQL + pgvector
    ↓
Retrieval
    ↓
Context
    ↓
Qwen3-8B
    ↓
Answer + Sources
```

---

## Phase 2 — Hotel Business Database

Create the structured data that will later be accessed through the SQL Tool.

### Django App

- [x] Create Django app for Hotel domain

### Models

- [x] Create Hotel model
- [x] Create Room model
- [x] Create Customer model
- [x] Create Booking model
- [x] Define model relationships
- [x] Create migrations
- [x] Add realistic sample data

### Database Operations

- [x] Search hotels
- [x] Search rooms
- [x] Check room availability
- [x] Search customer bookings
- [x] Search booking information
- [x] Test database queries

---

## Phase 3 — Hotel Knowledge Base

Create a small, realistic document collection for the Hotel RAG.

- [x] Add cancellation policy
- [x] Add hotel rules
- [x] Add check-in policy
- [x] Add breakfast policy
- [x] Add FAQ
- [x] Organize documents
- [x] Define document metadata

Example:

```text
documents/
├── cancellation_policy.pdf
├── hotel_rules.pdf
├── checkin_policy.pdf
├── breakfast_policy.pdf
└── faq.pdf
```

---

## Phase 4 — Document Processing

Implement the ingestion pipeline.

```text
PDF
 ↓
PyPDFLoader
 ↓
Text Extraction
 ↓
Text Cleaning
 ↓
Standard Metadata
 ↓
LangChain Document
```

- [x] Implement PDF loading
- [x] Extract text
- [x] Clean extracted text
- [x] Preserve document name
- [x] Preserve page number
- [x] Preserve section information when available
- [x] Create standardized document/chunk objects
- [x] Test document processing

### Minimum Metadata

```json
{
  "document": "cancellation_policy.pdf",
  "page": 4,
  "section": "Cancellation Policy"
}
```

---

## Phase 5 — Chunking

Implement a practical chunking strategy and validate it against the Hotel documents.

- [x] Implement initial chunking strategy
- [x] Test chunk size
- [x] Test chunk overlap
- [x] Evaluate paragraph/section boundaries on current Hotel documents
- [x] Inspect generated chunks manually
- [x] Select and document the initial strategy

Initial strategy:
- RecursiveCharacterTextSplitter
- chunk_size = 1000 characters
- chunk_overlap = 200 characters
- Preserve existing document metadata
- No advanced semantic/section-aware chunking for the initial baseline

> Do not perform a large optimization study yet. The goal is to obtain a reliable baseline for the first working RAG.

---

## Phase 6 — BGE-M3 Embeddings & pgvector

Build the embedding and vector-storage pipeline using **BGE-M3**.

```text
Chunked Document
      ↓
Embedding Service
      ↓
Ollama
      ↓
BGE-M3
      ↓
1024-dimensional Vector
      ↓
Vector Storage
      ↓
PostgreSQL + pgvector
```

- [x] Configure BGE-M3
- [x] Select and configure Ollama as the embedding runtime
- [x] Implement embedding service
- [x] Generate document embeddings
- [x] Validate embedding dimension (1024)
- [x] Test embedding generation
- [x] Configure PostgreSQL connection for the RAG layer
- [x] Configure pgvector
- [x] Define rag_chunks storage schema
- [x] Store document chunks
- [x] Store embeddings in pgvector
- [x] Store required metadata
- [x] Retrieve stored chunks and embeddings
- [x] Delete test records safely
- [x] Test vector storage
- [x] Test complete pipeline with a real Hotel document


---

## Phase 7 — Semantic Retrieval

Implement retrieval independently from the LLM.

```text
User Question
      ↓
Query Embedding
      ↓
BGE-M3
      ↓
pgvector Similarity Search
      ↓
Top-K Results
      ↓
Retrieved Context
```

- [x] Implement pgvector similarity search
- [x] Design the retrieval API and result structure
- [x] Implement query embedding 
- [x] Implement Top-K retrieval and result metadata
- [x] Test semantic retrieval with real Hotel documents
- [x] Analyze retrieval quality 
- [x] Decide whether a pgvector index is needed


```text
Current decision:
No pgvector index for the current baseline corpus.
Re-evaluate indexing when corpus size and retrieval latency
justify it.
```

---

## Phase 8 — LLM Setup

Configure the answer-generation model.

### LLM

- Model: **Qwen3-8B**
- Development runtime: **Ollama**

- [x] Download and run Qwen3-8B
- [x] Test basic generation
- [x] Connect Qwen3-8B to LangChain
- [x] Verify real Qwen3-8B generation through LangChain
- [x] Define the initial RAG prompt
- [x] Test prompt + response
- [x] Document the configuration

---

## Phase 9 — Basic RAG

Connect retrieval to Qwen3-8B.

```text
User Question
      ↓
BGE-M3 Query Embedding
      ↓
Vector Search
      ↓
Top-K Relevant Chunks
      ↓
RAG Prompt + Context
      ↓
Qwen3-8B
      ↓
Answer
```

- [x] Build RAG pipeline orchestration
- [x] Convert retrieved chunks into RAG context
- [x] Pass context and question to the RAG prompt
- [x] Generate grounded answers with Qwen3-8B
- [x] Build document ingestion orchestration
- [x] Reuse existing PDF loading, normalization, chunking, embedding, and storage components
- [x] Prepare real hotel document dataset for RAG
- [x] Ingest real hotel documents into the vector database
- [x] Test end-to-end RAG with real hotel documents
- [x] Test factual questions
- [x] Test numerical questions
- [x] Test date-related questions
- [x] Test multi-piece questions
- [x] Test ambiguous questions

---

## Phase 10 — Source-Aware RAG & Unanswerable Questions

Make RAG answers traceable, source-aware, and resistant to unsupported answers.

### Source Tracking

- [x] Return chunk ID from retrieval
- [x] Return source document
- [x] Return page number
- [x] Return section metadata
- [x] Preserve relevant chunk content

### Structured RAG Response

- [x] Introduce a structured RAG result
- [x] Separate answer from source information
- [x] Return source metadata with the answer
- [x] Keep source mapping outside the LLM where possible
- [x] Define and document the final RAG response schema

### Citation / Source Attribution

- [x] Give retrieved chunks explicit IDs in the RAG context
- [x] Allow the model to return `used_chunk_ids`
- [x] Validate returned chunk IDs
- [x] Ensure cited chunks were actually retrieved
- [x] Map cited chunk IDs to source metadata
- [x] Verify basic citation correctness

### Unanswerable Questions

- [x] Test answerable questions
- [x] Test questions that do not exist in the documents
- [x] Test unrelated questions
- [x] Test ambiguous questions
- [x] Test partially answerable questions
- [x] Implement "information not found" behavior
- [x] Verify that unsupported answers are not invented

### Testing

- [x] Test structured RAG response
- [x] Test source metadata propagation
- [x] Test citation validation
- [x] Test answerable questions
- [x] Test unanswerable questions
- [x] Test unrelated questions
- [x] Test ambiguous questions
- [x] Test partially answerable questions
- [x] Run an end-to-end source-aware RAG test

---

## Phase 11 — Document Structure & Metadata

Improve document metadata and preserve document structure throughout the RAG pipeline.

### Section Extraction

- [x] Investigate how sections/headings appear in the current PDFs
- [x] Define the section metadata format
- [x] Extract section/title information from documents
- [x] Propagate section metadata through chunking
- [x] Store section metadata in PostgreSQL
- [x] Preserve section metadata during retrieval
- [x] Verify section metadata in the final RAG response

### Metadata Quality

- [x] Define the canonical metadata currently required by the pipeline
- [x] Ensure source metadata is consistently populated
- [x] Ensure page metadata is consistently populated
- [x] Handle documents without identifiable sections
- [x] Preserve `section=None` when no reliable section can be identified
- [x] Verify metadata consistency across the ingestion pipeline

### Testing

- [x] Test section extraction
- [x] Test metadata propagation
- [x] Test documents without sections
- [x] Test retrieval with complete metadata
- [x] Run an end-to-end metadata integrity test

### Architecture

```text
PDF
 │
 ▼
load_pdf()
 │
 │ normalization
 ▼
page Documents
 │
 ▼
extract_sections()
 │
 ▼
section Documents
 │
 ▼
split_documents()
 │
 ▼
chunks + metadata
 │
 ▼
embedding
 │
 ▼
PostgreSQL / pgvector
```

---

## Phase 12 — Document Identity & Retrieval Architecture

Introduce stable document/chunk identity and implement the final retrieval architecture for the MVP.

### Document & Chunk Identity

* [x] Implement stable `document_id` and `chunk_index` throughout the ingestion pipeline
* [x] Define and enforce the relationship between documents, chunks, and database IDs
* [x] Preserve document/chunk identity and ordering through storage and retrieval
* [x] Test document identity, chunk ordering, and metadata integrity
* [x] Make PDF ingestion idempotent and prevent duplicate chunks

### Retrieval

* [x] Implement BM25 keyword search alongside the existing semantic search
* [x] Test BM25 keyword retrieval
* [x] Implement PostgreSQL Full-Text Search (FTS)
* [x] Implement hybrid search and candidate-pool generation
* [x] Add an optional reranking stage and produce the final Top-K
* [x] Preserve complete chunk metadata throughout the retrieval pipeline
* [x] Test semantic, FTS, hybrid, and reranked retrieval
* [x]  Decouple reranker selection from the retrieval architecture and support disabling reranking

### Final Retrieval Architecture

```text
User Query
    │
    ├───────────────┐
    ▼               ▼
Semantic Search    BM25 / FTS
    │               │
    └───────┬───────┘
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
      Context Building
            │
            ▼
           LLM
            │
            ▼
      Source Mapping
            │
            ▼
       RAGResponse
```

### Reranker Architecture
```text
                    get_reranker()
                          │
            ┌─────────────┼─────────────┐
            ▼             ▼             ▼
         NoOp           BGE           Jina
       Reranker       Reranker       Reranker
                         │             │
                         └──────┬──────┘
                                ▼
                         Llama.cpp Client
```


**Phase 12 outcome:** stable document/chunk identity + complete retrieval stack.

---

# Phase 13 — RAG Evaluation & MVP Validation

Evaluate the complete RAG pipeline and select the final MVP configuration.

### Evaluation Dataset

* [x] Create a representative evaluation dataset of 30–50 questions covering factual, numerical, multi-piece, section-specific, similar-wording, and unanswerable questions

### Chunking

* [x] Implement token-based chunking using the BGE-M3 tokenizer
* [x] Evaluate chunk size and overlap and finalize the MVP configuration at 320 tokens / 64 tokens overlap

### Evaluation

* [x] Manually validate answer accuracy, citation accuracy, and hallucination behavior
* [x] Measure end-to-end response latency

### Optimization

* [x] Tune Top-K, hybrid search, and reranking parameters where necessary
* [x] Select and document the final MVP retrieval configuration

### Codebase & Architecture Refactoring

* [x] Standardize and modularize directory structure (`core/`, `storage/`, `retrieval/`, `generation/`, `reranker/`)
* [x] Enforce consistent module naming conventions (e.g., `semantic_search.py`) and absolute import paths
* [x] Implement base interfaces and factory pattern for rerankers (`BaseReranker`, `service.py`)

### Manual RAG Validation

* [x] Add a single-question RAG evaluation script for inspecting retrieved chunks, scores, reranker results, generated answer, and sources

### Final Validation

* [x] Run end-to-end MVP tests from retrieval through Qwen3-8B answer and sources

### Final MVP Configuration

```text
Chunk Size: 320 tokens
Chunk Overlap: 64 tokens

Candidate Top-K: 10
Semantic Top-K: 10
Keyword Top-K: 10

Final Top-K: 5

Semantic Weight: 0.8
Keyword Weight: 0.2
Keyword Engine: BM25

Reranker: BGE
LLM: Qwen3-8B
```

---

# Phase 14 — Model Provider Abstraction & API Integration

Refactor the model layer to support both Ollama and API-based providers while keeping the core RAG pipeline provider-independent.

## Architecture & Abstraction

* [x] Define provider-independent interfaces for Embedding and LLM
* [x] Define provider-independent interfaces for Reranker and Grounding
* [x] Implement service/factory layers for provider selection
* [x] Separate provider implementations from the core RAG pipeline

## Embedding

* [x] Move the existing BGE-M3/Ollama embedding implementation behind the new abstraction
* [x] Implement API-based embedding support
* [x] Add environment-based embedding provider and model configuration
* [x] Verify document and query embeddings use the same configured model

## LLM

* [x] Move the existing Qwen3-8B/Ollama implementation behind the new abstraction
* [x] Implement API-based LLM support
* [x] Preserve structured output with `RAGLLMResponse`
* [x] Add environment-based LLM provider and model configuration

## Reranker

* [x] Define provider-independent reranker interface
* [x] Move existing BGE/Jina llama.cpp rerankers behind the abstraction
* [x] Preserve NoOp reranker support
* [x] Implement OpenAI-compatible API reranker support
* [x] Add environment-based reranker provider and model configuration
* [x] Preserve relevance scoring for the relevance gate
* [x] Verify API reranker integration with the existing RAG pipeline
* [x] Preserve backward compatibility for existing BGE/Jina/NoOp reranker configurations

## Grounding

* [x] Define provider-independent grounding interface
* [x] Move existing LLM-based grounding behind the abstraction
* [x] Implement OpenAI-compatible API grounding support
* [x] Add environment-based grounding provider and model configuration
* [x] Preserve structured output with `RAGGroundingResult`
* [x] Verify API grounding integration with the existing RAG pipeline
* [x] Preserve grounding behavior when enabled/disabled

## Configuration & Security

* [x] Centralize model/provider configuration
* [x] Add provider/model configuration for Reranker and Grounding
* [x] Manage API credentials through environment variables
* [x] Ensure secrets are excluded from version control

## Pipeline Integration

* [x] Remove direct Ollama dependencies from the RAG pipeline
* [x] Integrate provider-independent Reranker selection
* [x] Integrate provider-independent Grounding selection
* [x] Preserve the Layer-1 reranker relevance gate
* [x] Preserve the Layer-2 grounding validation
* [x] Verify provider switching requires configuration changes only
* [x] Verify existing evaluation scripts continue to work without modification

## Validation

* [x] Test Ollama Embedding + Ollama LLM
* [x] Test API Embedding
* [x] Test API LLM
* [x] Test local BGE/Jina Reranker
* [x] Test API Reranker
* [x] Test Ollama Grounding
* [x] Test API Grounding
* [x] Run end-to-end RAG validation after refactoring
* [x] Validate relevance gate with reranker providers
* [x] Validate grounding rejection of unsupported answers

## Phase 14 Definition of Done

The RAG pipeline is provider-independent and supports configurable Ollama and API-based providers for:

* Embedding
* LLM
* Reranker
* Grounding

The architecture separates provider implementations from the core RAG pipeline and allows providers to be switched through configuration without modifying the pipeline itself.

Final architecture:

```text
                         ┌───────────────────────┐
                         │     RAG Pipeline      │
                         └───────────┬───────────┘
                                     │
              ┌──────────────────────┼──────────────────────┐
              │                      │                      │
      ┌───────▼────────┐    ┌────────▼───────┐    ┌───────▼────────┐
      │   Embedding    │    │   Reranker     │    │      LLM       │
      │  Abstraction   │    │  Abstraction   │    │  Abstraction   │
      └───────┬────────┘    └────────┬───────┘    └────────┬───────┘
              │                      │                      │
        ┌─────┴─────┐          ┌─────┼─────┐          ┌─────┴─────┐
        │           │          │     │     │          │           │
      Ollama       API        BGE   Jina   API      Ollama       API
        │           │          │     │     │          │           │
      BGE-M3     API Model   GGUF  GGUF  API       Qwen3-8B    API Model


                         ┌───────────────────────┐
                         │      Grounding        │
                         │     Abstraction       │
                         └───────────┬───────────┘
                                     │
                              ┌──────┴──────┐
                              │             │
                            Ollama         API
                              │             │
                         LLM-based       API Model
                         Validator       Validator
```

Security and reliability layers remain provider-independent:

```text
User Query
    │
    ▼
Hybrid Retrieval
    │
    ▼
Reranker
    │
    ▼
Layer 1 — Relevance Gate
    │
    ▼
LLM Generation
    │
    ▼
Layer 2 — Grounding Validation
    │
    ▼
Final RAG Response
```

## Provider switching should require configuration changes only, without modifying the core RAG pipeline.


---

## Phase 15 — SQL Tool

Expose the structured Hotel database as a controlled LangChain Tool.

```text
Agent
  ↓
SQL Tool
  ↓
PostgreSQL
```

- [x] implement database connection
- [x] Validate database access
- [x] Create SQL Tool
- [x] Connect Tool to PostgreSQL
- [x] Implement Hotel queries
- [x] Implement Room queries
- [x] Implement Booking queries
- [x] Implement Customer queries
- [x] Test Tool independently
- [x] Handle invalid queries safely
- [x] Restrict allowed database operations
- [x] Add query/result limits where appropriate

---

## Phase 16 — RAG Tool

Expose the validated RAG pipeline as a LangChain Tool.

```text
Agent
  ↓
RAG Tool
  ↓
Retriever
  ↓
pgvector
  ↓
Hotel Documents
```

- [x] Create RAG Tool
- [x] Connect Tool to the validated Retriever
- [x] Return relevant context
- [x] Return source information
- [x] Handle unavailable information
- [x] Test Tool independently

Example:

```text
search_hotel_knowledge(question)
```

---

## Phase 17 — Weather Tool

Add real-time external information.

```text
Agent
  ↓
Weather Tool
  ↓
Open-Meteo API
```

- [x] Implement Weather Tool
- [x] Get current weather
- [x] Get weather forecast
- [x] Support different locations
- [x] Handle API errors
- [x] Test Tool independently

---

## Phase 18 — LangChain Agent

Combine the validated Tools.

```text
                         User
                           ↓
                    LangChain Agent
                           │
                          LLM
                           │
        ┌──────────────────┼──────────────────┬──────────────────┐
        ↓                  ↓                  ↓                  ↓
    SQL Tool            RAG Tool         Weather Tool        Date Tool
        ↓                  ↓                  ↓                  ↓
   PostgreSQL           pgvector          Open-Meteo      Date Conversion
```

- [x] Create LangChain Agent
- [x] Register SQL Tool
- [x] Register RAG Tool
- [x] Register Weather Tool
- [x] Define clear Tool descriptions
- [x] Test Tool selection
- [x] Test Agent responses
- [x] Test Tool errors
- [x] Test Agent fallback behavior

---

## Phase 19 — Multi-Tool Agent

Validate questions requiring one or multiple Tools.
- [x] Implement SQL Error Handeling
- [x] Implement Weather Error Handeling
- [x] Test SQL-only questions
- [x] Test RAG-only questions
- [x] Test Weather-only questions
- [x] Test SQL + RAG
- [x] Test SQL + Weather
- [x] Test RAG + Weather
- [x] Test SQL + RAG + Weather
- [x] Analyze Tool selection

Example:

```text
I have a booking from August 20 to August 23.
What will the weather be like and what is
the cancellation policy?
```

---

## Phase 20 — Django Application & Web Interface Integration

Integrate the validated Agentic RAG system into Django and provide a simple web interface for interacting with the hotel agent.

### Django & Backend

* [x] Configure Django ASGI application
* [x] Integrate Django Channels
* [x] Configure WebSocket routing
* [x] Create hotel chat consumer
* [x] Connect Django to the LangChain Agent
* [x] Stream Agent events through WebSocket
* [x] Handle basic errors
* [x] Configure static files
* [x] Verify WebSocket connection
* [x] Test Agent communication

### Web Interface

* [x] Create chat page
* [x] Add question input and send button
* [x] Display Agent responses
* [x] Display connection status
* [x] Add Markdown rendering
* [x] Add DOMPurify sanitization
* [x] Connect frontend to WebSocket
* [x] Test complete chat flow

---

## Phase 21 — Dynamic Organization & Department

Extend the validated Hotel MVP to support independent RAGs.

```text
Organization
      ↓
Department
      ↓
RAG
      ↓
Documents
      ↓
Chunks + BGE-M3 Embeddings
      ↓
pgvector
```

### Organization

- [ ] Create Organization model
- [ ] Create Organization management/API
- [ ] Connect users to Organizations

### Department

- [ ] Create Department model
- [ ] Connect Department to Organization
- [ ] Create Department management/API

### Dynamic RAG

- [ ] Create RAG configuration model
- [ ] Connect RAG to Department
- [ ] Upload documents to a specific RAG
- [ ] Process documents dynamically
- [ ] Generate BGE-M3 embeddings dynamically
- [ ] Store RAG metadata

---

## Phase 22 — Multi-Tenant RAG Isolation & Permissions

Ensure every Organization/Department/RAG can access only its own knowledge.

### Vector Metadata

```json
{
  "organization_id": 1,
  "department_id": 3,
  "rag_id": 5,
  "document_id": 17
}
```

- [ ] Add `organization_id` metadata
- [ ] Add `department_id` metadata
- [ ] Add `rag_id` metadata
- [ ] Implement metadata filtering
- [ ] Restrict retrieval by Organization
- [ ] Restrict retrieval by Department
- [ ] Restrict retrieval by RAG
- [ ] Test cross-organization access
- [ ] Test cross-department access
- [ ] Test permission boundaries

### Security Rule

Organization and Department context must come from authenticated application state, not from the LLM.

```text
Authenticated User
       ↓
Organization
       ↓
Department
       ↓
Runtime Context
       ↓
LangChain Agent
       ↓
Filtered Retriever
```

---

## Phase 23 — Dynamic Tools & External Integrations

Make Tool availability configurable per Organization/Department.

- [ ] Define Tool configuration model
- [ ] Define external integration model
- [ ] Support Organization-specific integrations
- [ ] Support dynamic Tool configuration
- [ ] Determine available Tools from application configuration
- [ ] Test Tool availability per Organization
- [ ] Test Tool availability per Department

Example:

```text
Organization A
├── SQL Tool
├── Hotel RAG Tool
└── Weather Tool

Organization B
├── SQL Tool
└── Finance RAG Tool
```

---

## Phase 24 — End-to-End Testing

Run the complete system after all major components are integrated.

- [ ] Test document upload
- [ ] Test document processing
- [ ] Test BGE-M3 indexing
- [ ] Test semantic retrieval
- [ ] Test RAG
- [ ] Test source citations
- [ ] Test unanswerable questions
- [ ] Test SQL Tool
- [ ] Test Weather Tool
- [ ] Test Agent
- [ ] Test multi-tool questions
- [ ] Test Organization isolation
- [ ] Test Department isolation
- [ ] Test permissions
- [ ] Test API errors
- [ ] Test basic performance

---

## Phase 25 — Final Documentation

- [ ] Final architecture diagram
- [ ] Database ERD
- [ ] RAG pipeline diagram
- [ ] Agent / Tool architecture
- [ ] API documentation
- [ ] Setup instructions
- [ ] Environment configuration
- [ ] Chunking strategy and results
- [ ] Retrieval configuration and results
- [ ] Evaluation results
- [ ] Important technical decisions
- [ ] Known limitations

---

## Phase 26 — Final Demonstration

### Basic RAG

- [ ] Upload Hotel documents
- [ ] Process and index documents
- [ ] Ask a question
- [ ] Retrieve relevant information
- [ ] Generate an answer
- [ ] Display source document and page
- [ ] Demonstrate an unanswerable question

### Agent

- [ ] Ask a SQL question
- [ ] Ask a RAG question
- [ ] Ask a Weather question
- [ ] Ask a multi-tool question
- [ ] Show which Tool the Agent selected

### Dynamic RAG

- [ ] Create an Organization
- [ ] Create Departments
- [ ] Create independent RAGs
- [ ] Upload Department-specific documents
- [ ] Ask questions inside each RAG
- [ ] Demonstrate data isolation
- [ ] Demonstrate multiple Organizations

---

# 🎯 Final Architecture

## Stage 1 — Basic RAG

```text
Documents
    ↓
Document Processor
    ↓
Text Chunks
    ↓
BGE-M3
    ↓
pgvector
    ↑
User Question
    ↓
BGE-M3
    ↓
Similarity Search
    ↓
Relevant Chunks
    ↓
Prompt + Context
    ↓
Qwen3-8B
    ↓
Answer + Sources
```

## Stage 2 — Agentic RAG

```text
                         User
                           ↓
                         Django
                           ↓
                    LangChain Agent
                           │
                          LLM
                           │
              ┌────────────┼────────────┐
              ↓            ↓            ↓
          SQL Tool      RAG Tool   Weather Tool
              ↓            ↓            ↓
         PostgreSQL     pgvector    Open-Meteo
```

## Stage 3 — Dynamic Multi-Tenant RAG

```text
                         User
                           ↓
                         Django
                           ↓
                     Authentication
                           ↓
                 Organization / Department
                           ↓
                    Runtime Context
                           ↓
                    LangChain Agent
                           │
              ┌────────────┼────────────┐
              ↓            ↓            ↓
          SQL Tool      RAG Tool   External Tools
              ↓            ↓            ↓
        PostgreSQL      pgvector       APIs
                           │
                    Metadata Filtering
                           │
                 ┌─────────┴─────────┐
                 ↓                   ↓
            Organization        Department
                 ↓                   ↓
                    Independent RAGs
```

---

# 🚀 Final Goal

Build an Agentic RAG platform that can:

- [ ] Understand the user's question
- [ ] Select the appropriate Tool
- [ ] Retrieve information from structured data
- [ ] Retrieve information from private documents
- [ ] Access external real-time information when required
- [ ] Combine information from multiple sources
- [ ] Provide answers with supporting sources
- [ ] Avoid hallucinating unavailable information
- [ ] Support multiple Organizations
- [ ] Support multiple Departments per Organization
- [ ] Dynamically create independent RAGs
- [ ] Keep Organization and Department data isolated
- [ ] Dynamically manage Tools and integrations
