# Agentic RAG Platform

> A production-oriented Agentic RAG platform for the hotel domain.
> The system combines a LangChain-based Agent, a hybrid retrieval pipeline, structured SQL tools, and external APIs to deliver grounded answers with source citations.

---

## Overview

The Agentic RAG Hotel Platform uses a LangChain-based Agent to understand user requests, select the appropriate tools, retrieve grounded information, and generate the final answer.

The main flow is:

```text
User
  ↓
Django Backend (Channels / WebSocket)
  ↓
LangChain Agent
  ↓
┌──────────────┬──────────────┬──────────────┬──────────────┐
│ SQL Tools    │ RAG Tools    │ Weather Tool │ Date Tool    │
└──────────────┴──────────────┴──────────────┴──────────────┘
  ↓
Agent
  ↓
Final Answer
```

Django is responsible for the real-time chat layer (Channels + WebSocket), while the RAG and Agentic components remain independent from Django. Document ingestion (PDF → chunks → embeddings) is a separate, offline CLI process — it does not go through Django or any admin UI.

---

## Screenshots

### Main Interface

![Main Interface](images/Main.png)

### Agent Tool Calls

The following screenshot demonstrates the Agent selecting and calling the appropriate tools during question processing.

![Question and Tool Calls](images/Question_Tools_Calls.png)

### Final Answer

The final grounded answer returned by the system is shown below.

![Final Answer](images/Answer.png)

---

## Architecture

### High-Level RAG Architecture

```text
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
User ──→ Django (Channels/WS) ──→ Agent / RAG
                               │
                               ▼
                           Retrieval
                               │
                    ┌──────────┴──────────┐
                    ▼                     ▼
              Semantic Search           BM25
                    │                     │
                    └──────────┬──────────┘
                               ▼
                         Hybrid Search
                               │
                               ▼
                        Candidate Pool
                               │
                               ▼
                            Reranker
                               │
                               ▼
                          Final Top-K
                               │
                               ▼
                       Relevant Context
                               │
                               ▼
                       Qwen3-8B (RAG LLM)
                               │
                               ▼
                        Grounded Result
                               │
                       ┌───────┴───────┐
                       ▼               ▼
                     Answer         Sources
```

### RAG Pipeline

```text
PDF
 │
 ▼
load_pdf()
 │
 │ normalize_text()
 ▼
Page Documents
 │
 ▼
extract_sections()
 │
 ▼
Section Documents
 │
 ▼
split_documents()
 │
 ▼
Chunks
 │
 ▼
embed_text()
 │
 ▼
PostgreSQL / pgvector
 │
 ▼
retrieve()
 │
 ▼
RAG Context
 │
 ▼
LLM
 │
 ▼
RAGResponse.sources
```

### Hybrid Retrieval & Reranking

```text
User Query
    │
    ├── Semantic Retrieval (pgvector / BGE-M3)
    │
    └── Keyword Retrieval (BM25 / PostgreSQL FTS)
            │
            ▼
      Score Normalization
            │
            ▼
      Weighted Score Fusion
            │
            ▼
      Hybrid Candidate Pool
            │
            ▼
      Reranker (BGE / Jina / none / API)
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

---

## Tech Stack

| Layer                           | Technology                                                                 |
| ------------------------------- | -------------------------------------------------------------------------- |
| Backend                         | Django                                                                     |
| Real-Time Layer                 | Django Channels, WebSocket (Daphne ASGI server)                           |
| AI Framework                    | LangChain                                                                  |
| LLM                             | Qwen3-8B                                                                   |
| LLM Runtime (Development)       | Ollama                                                                     |
| Embedding Model                 | BGE-M3                                                                     |
| Embedding Runtime (Development) | Ollama                                                                     |
| Reranking Models                | bge-reranker-v2-m3-Q4_K_M, jina-reranker-v2-base-multilingual-Q4_K_M, None |
| Reranking Runtime (Development) | llama.cpp                                                                  |
| Database                        | PostgreSQL                                                                 |
| Vector Database                 | PostgreSQL + pgvector                                                      |
| External API                    | Open-Meteo                                                                 |
| Agent LLM                       | z-ai/glm-5.3-flash                                                         |
| Frontend                        | Static HTML/CSS/JS chat UI, connected via WebSocket                       |

---

## Project Structure

```text
agentic-rag-platform/
│
├── backend/
│   ├── manage.py
│   │
│   ├── config/
│   │   ├── settings.py
│   │   ├── asgi.py
│   │   ├── urls.py
│   │   └── wsgi.py
│   │
│   └── hotel/
│       ├── consumers.py           # Agent-facing WebSocket consumer
│       ├── routing.py             # WebSocket URL routing
│       ├── models.py
│       ├── admin.py
│       ├── views.py
│       │
│       ├── services/
│       │   └── hotel_queries.py
│       │
│       ├── management/
│       │   └── commands/
│       │       └── seed_data.py
│       │
│       └── migrations/
│
├── agent/
│   ├── agent.py
│   ├── config.py
│   ├── prompts.py
│   │
│   ├── tools/
│   │   ├── sql_tools.py
│   │   ├── rag_tools.py
│   │   ├── weather_tools.py
│   │   └── date_tools.py
│   │
│   └── tests/
│
├── tools/
│   ├── sql_tool.py
│   ├── rag_tool.py
│   ├── weather_tool.py
│   ├── date_tool.py
│   ├── validation.py
│   ├── schemas.py
│   │
│   ├── formatters/
│   │   ├── sql.py
│   │   ├── weather.py
│   │   └── dates.py
│   │
│   └── weather/
│
├── rag/
│   ├── core/
│   ├── retrieval/
│   ├── reranker/
│   ├── generation/
│   └── storage/
│
├── images/
│   ├── Main.png
│   ├── Question_Tools_Calls.png
│   └── Answer.png
│
└── docs/
    └── agent-and-tools.md
```

---

## Features

* **Document Ingestion (offline CLI):** PDF loading, text normalization, section extraction, token-based chunking — run via `scripts/ingest_documents`, independent of the running web app.
* **Embeddings:** BGE-M3 with 1024-dimensional vectors.
* **Vector Storage:** PostgreSQL + pgvector.
* **Hybrid Retrieval:** Semantic search + BM25 / PostgreSQL FTS.
* **Score Fusion:** Min-Max normalization and weighted fusion.
* **Reranking:** Optional BGE, Jina, no-op, or OpenAI-compatible API reranker.
* **Provider Abstraction:** Ollama and API-based providers for Embedding, LLM, Reranker, and Grounding.
* **Structured RAG Response:** Answer + sources with chunk IDs, document name, page, section, and content.
* **Citation Validation:** The LLM can only cite retrieved chunks.
* **Unanswerable Questions:** Explicit "information not found" behavior.
* **Agent Tools:** SQL, RAG, Weather, Date.
* **Multi-Tool Agent:** Supports SQL + RAG + Weather + Date combinations.
* **Real-Time Chat UI:** Django Channels/WebSocket backend with a static HTML/CSS/JS frontend, live tool-call visibility, and streamed Markdown-rendered answers.
* **Evaluation:** Manual E2E evaluation, latency benchmark, token benchmark, retrieval tuning.

---

## Agent & Tools

### SQL Tools

File: `agent/tools/sql_tools.py`

Exposes predefined hotel and booking operations:

* `search_hotels`
* `search_rooms`
* `check_room_availability`
* `get_customer_bookings`
* `get_booking`

The Agent does **not** generate arbitrary SQL. Operations are validated through Pydantic before reaching PostgreSQL.

### RAG Tools

File: `agent/tools/rag_tools.py`

Exposes the validated RAG pipeline as a tool for document-based questions:

* Hotel policies
* Facilities
* Rules
* Descriptions
* Unstructured knowledge

### Weather Tool

File: `agent/tools/weather_tools.py`

Provides current weather and forecast information through Open-Meteo.

### Date Tool

File: `agent/tools/date_tools.py`

Converts Jalali/Persian dates to Gregorian dates using `jdatetime`.

The Agent must **not** manually convert Jalali dates. It should call the Date Tool first and use the returned Gregorian date.

---

## RAG Response Schema

The RAG pipeline returns a structured response:

```json
{
  "answer": "ساعت ورود استاندارد هتل از ساعت ۱۴:۰۰ میباشد.",
  "sources": [
    {
      "chunk_id": 20,
      "source": "checkin_policy.pdf",
      "page": 2,
      "section": null,
      "content": "شرایط ورود و پذیرش ..."
    }
  ]
}
```

The LLM returns only:

```json
{
  "answer": "...",
  "used_chunk_ids": [20, 17]
}
```

The application maps `used_chunk_ids` back to retrieved chunks. The LLM cannot invent source documents, page numbers, or chunk content.

---

## Default Configuration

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

## Evaluation Summary

* **Answer accuracy:** ~85–90% of questions are answered correctly and grounded in the retrieved chunks.
* **Reranker choice:** `bge` produced the best retrieval quality and lowest token usage.
* **Latency:** Reranker choice had no meaningful effect. Average response time is ~28.1–28.5s, dominated by LLM generation.
* **Token usage:** `bge` averaged 3700.6 total tokens per question vs. 3801.8 for `none` and 3869.4 for `jina`.

### Known Limitations

* **Reproducible failure:** Booking.com rating confusion — the model conflates hotel star rating with a third-party website rating.
* **Non-deterministic failure:** Cross-hotel attribute mixing when two hotels have structurally similar section headers.
* **Local model limitation:** Several failures appear to be generation-time limitations of Qwen3-8B rather than retrieval or pipeline bugs.
* **Encoding artifact:** Intermittent Persian/English character mixing in generated text.

---

## Configuration

Provider selection is controlled through environment variables.

Example:

```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:8b
RERANKER_PROVIDER=llama_cpp
RERANKER_MODEL=bge-reranker-v2-m3-Q4_K_M.gguf
```

Sensitive values such as API keys must never be committed to Git.

---

## Getting Started

> Exact commands may vary depending on your environment. Refer to the project documentation for detailed setup.

### 1. Clone and install

```bash
git clone <repository-url>

cd agentic-rag-platform

python -m venv .venv

source .venv/bin/activate
# .venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env

# Edit .env with your database and provider settings
```

### 3. Start required services

```bash
# PostgreSQL + pgvector must be running

# Ollama models
ollama pull qwen3:8b
ollama pull bge-m3

# Optional reranker models via llama.cpp
# Download the GGUF reranker models and start the server
```

### 4. Run Django

```bash
python backend/manage.py migrate
python backend/manage.py seed_data --clear
```

### 5. Ingest documents (offline, CLI only)

Document ingestion is a standalone CLI process — there is no admin-panel upload flow. Run it directly against the `documents/` folder:

```bash
python -m scripts.create_rag_schema
python -m scripts.ingest_documents documents/hotels
python -m scripts.export_chunks
```

### 6. Open the chat interface

Make sure the reranker is running, then start the ASGI server from the `backend/` folder:

```bash
cd ./backend

python manage.py collectstatic

python -m daphne config.asgi:application
```

Open the served chat page and start asking questions. The frontend connects to `ws://<host>/ws/chat/` and renders tool calls and the streamed answer live.

---

## Documentation Index

| File                                 | Description                                                         |
| ------------------------------------ | ------------------------------------------------------------------- |
| `rag-architecture.md`                | RAG architecture, ingestion, retrieval, generation, and principles. |
| `hybrid-retrieval-and-reranking.md`  | Hybrid retrieval, score fusion, and reranking architecture.         |
| `agent-and-tools.md`                 | Agent architecture, tool wrappers, SQL/RAG/Weather/Date tools.      |
| `rag_response_schema.md`             | Structured RAG response and source mapping contract.                |
| `document-structure-and-metadata.md` | Section extraction and metadata propagation.                        |
| `llm-configuration.md`               | LLM setup with Qwen3-8B and Ollama.                                 |
| `evaluation_report.md`               | Evaluation results and recommendations.                             |

---

## License

License information is not specified in the current project documentation. Add a `LICENSE` file before public distribution.