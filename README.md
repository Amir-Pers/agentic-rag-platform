````markdown
# agentic-rag-platform

The project starts with a Hotel use case to implement and validate the core RAG and Agentic AI architecture. After validating the basic system, it will be extended to support dynamic Organizations, Departments, and independent RAGs.

---

# 🗺️ Roadmap

## Phase 0 — Project Setup & Architecture

- [x] Define project scope and requirements
- [ ] Design initial system architecture
- [x] Create GitHub repository
- [x] Configure .gitignore
- [x] Create initial project structure
- [x] Setup Django
- [x] Setup PostgreSQL
- [x] Setup pgvector
- [x] Configure environment variables
- [x] Create `.env.example`
- [ ] Create initial database schema
- [ ] Update project documentation

### Technology Stack

- Backend: Django
- AI Framework: LangChain
- LLM: Qwen3-8B
- LLM Runtime (Development): Ollama
- Database: PostgreSQL
- Vector Store: PostgreSQL + pgvector
- External API: Open-Meteo
- Frontend: Simple Django UI

---

# Phase 1 — RAG Fundamentals

- [ ] Define the RAG architecture
- [ ] Define the document ingestion pipeline
- [ ] Define the retrieval pipeline
- [ ] Define the answer generation pipeline
- [ ] Define how sources will be returned
- [ ] Define how unanswerable questions will be handled

### Basic RAG Pipeline

```text
Documents
    ↓
Text Extraction
    ↓
Chunking
    ↓
Embeddings
    ↓
PostgreSQL + pgvector
    ↓
Retrieval
    ↓
Context
    ↓
LLM
    ↓
Answer + Sources
````

---

# Phase 2 — Hotel Business Database

Create the structured Hotel business data.

### Database Entities

* [ ] Create Hotel model
* [ ] Create Room model
* [ ] Create Customer model
* [ ] Create Booking model
* [ ] Define relationships between models
* [ ] Create database migrations
* [ ] Add sample Hotel data
* [ ] Add sample Room data
* [ ] Add sample Customer data
* [ ] Add sample Booking data

### Required Operations

* [ ] Search hotels
* [ ] Search rooms
* [ ] Check room availability
* [ ] Search customer bookings
* [ ] Search booking information
* [ ] Test database queries

---

# Phase 3 — Hotel Documents

Create the knowledge base for the Hotel RAG.

### Documents

* [ ] Add cancellation policy
* [ ] Add hotel rules
* [ ] Add check-in policy
* [ ] Add breakfast policy
* [ ] Add FAQ
* [ ] Organize documents
* [ ] Define document metadata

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

# Phase 4 — Document Processing

Implement the document ingestion pipeline.

```text
PDF
 ↓
Document Loader
 ↓
Text Extraction
 ↓
Text Cleaning
 ↓
Metadata
 ↓
Chunking
```

* [ ] Implement PDF loading
* [ ] Extract text from documents
* [ ] Clean extracted text
* [ ] Preserve document metadata
* [ ] Preserve page numbers
* [ ] Preserve document names
* [ ] Preserve section information
* [ ] Create standardized document objects
* [ ] Test document processing

### Example Metadata

```json
{
    "document": "cancellation_policy.pdf",
    "page": 4,
    "section": "Cancellation Policy"
}
```

---

# Phase 5 — Document Chunking

Implement and evaluate document chunking.

* [ ] Implement text chunking
* [ ] Test different chunk sizes
* [ ] Test different chunk overlaps
* [ ] Test paragraph-based chunking
* [ ] Test section-based chunking
* [ ] Compare retrieval quality
* [ ] Select the initial chunking strategy

### Goal

Find a chunking strategy that provides good retrieval quality while keeping enough context for the LLM.

---

# Phase 6 — Embeddings & pgvector

Build the vector storage pipeline.

```text
Document Chunk
      ↓
Embedding Model
      ↓
Embedding Vector
      ↓
PostgreSQL + pgvector
```

* [ ] Select embedding model
* [ ] Generate embeddings
* [ ] Configure pgvector
* [ ] Store document chunks
* [ ] Store embeddings
* [ ] Store metadata
* [ ] Create vector indexes if required
* [ ] Test vector storage
* [ ] Test vector similarity search

---

# Phase 7 — Semantic Search

Implement semantic search before connecting it to the LLM.

```text
User Question
      ↓
Question Embedding
      ↓
Vector Search
      ↓
Top-K Relevant Chunks
```

* [ ] Implement similarity search
* [ ] Implement Top-K retrieval
* [ ] Return document name
* [ ] Return page number
* [ ] Return similarity information
* [ ] Display retrieved chunks
* [ ] Test semantic search
* [ ] Analyze incorrect retrievals

---

# Phase 9 — LLM Setup & Integration

Set up the LLM that will be used for answer generation and the Agent.

### Initial LLM Configuration

- Model: Qwen3-8B
- Development Runtime: Ollama

The LLM and runtime should remain separate in the architecture so the runtime can be changed later if required.

```text
LangChain
    ↓
LLM Interface
    ↓
Ollama
    ↓
Qwen3-8B
```

* [ ] Define LLM requirements
* [ ] Install local LLM runtime
* [ ] Download and run Qwen3-8B
* [ ] Test basic generation
* [ ] Connect LLM to LangChain
* [ ] Test prompt + response
* [ ] Measure basic LLM response latency
* [ ] Document the LLM configuration

---

# Phase 9 — Basic RAG

Connect retrieval to the LLM.

```text
User Question
      ↓
Question Embedding
      ↓
Vector Search
      ↓
Relevant Chunks
      ↓
Prompt + Context
      ↓
LLM
      ↓
Answer
```

* [ ] Implement Retriever
* [ ] Create RAG prompt
* [ ] Pass retrieved context to LLM
* [ ] Generate answer
* [ ] Test factual questions
* [ ] Test multi-step questions
* [ ] Test numerical questions
* [ ] Test date-related questions
* [ ] Test ambiguous questions

---

# Phase 10 — Source Citations

Make the RAG system provide evidence for its answers.

* [ ] Return source document
* [ ] Return page number
* [ ] Return relevant chunk
* [ ] Display sources with the answer
* [ ] Verify citation correctness

### Example

```text
Answer:
The cancellation policy allows free cancellation up to 48 hours
before check-in.

Source:
cancellation_policy.pdf — Page 4
```

---

# Phase 11 — Unanswerable Questions

The system must avoid hallucinating information that does not exist in the knowledge base.

* [ ] Test questions that exist in documents
* [ ] Test questions that do not exist
* [ ] Test unrelated questions
* [ ] Test ambiguous questions
* [ ] Implement "information not found" behavior
* [ ] Verify hallucination prevention

### Example

```text
User:
What is the population of Tehran?

System:
I could not find this information in the available
Hotel documents.
```

---

# Phase 12 — Retrieval Improvement

Improve the quality of the RAG retrieval pipeline.

* [ ] Test different Top-K values
* [ ] Compare chunk sizes
* [ ] Compare chunk overlaps
* [ ] Compare embedding configurations
* [ ] Test keyword search
* [ ] Test vector search
* [ ] Test hybrid search if needed
* [ ] Test reranking if needed
* [ ] Select the best retrieval configuration

---

# Phase 13 — RAG Evaluation

Create an evaluation dataset and measure the system.

### Evaluation Dataset

* [ ] Create 30–50 questions
* [ ] Create factual questions
* [ ] Create multi-step questions
* [ ] Create numerical questions
* [ ] Create date-related questions
* [ ] Create similar-wording questions
* [ ] Create unanswerable questions
* [ ] Define expected answers
* [ ] Define expected sources

### Evaluation Metrics

* [ ] Retrieval accuracy

* [ ] Answer accuracy

* [ ] Citation accuracy

* [ ] Hallucination rate

* [ ] Response time

* [ ] Token usage

* [ ] API cost

* [ ] Compare different configurations

* [ ] Identify the best configuration

* [ ] Document evaluation results

---

# Phase 14 — SQL Tool

Convert PostgreSQL operations into a LangChain Tool.

```text
Agent
  ↓
SQL Tool
  ↓
PostgreSQL
```

* [ ] Create SQL Tool
* [ ] Connect Tool to PostgreSQL
* [ ] Implement Hotel queries
* [ ] Implement Room queries
* [ ] Implement Booking queries
* [ ] Implement Customer queries
* [ ] Test Tool independently
* [ ] Handle invalid queries safely
* [ ] Restrict Agent database operations to allowed queries
* [ ] Add query timeout / result limits where appropriate
* [ ] Validate database access

### Example Questions

```text
Which rooms are available?

What is my booking date?

How many rooms does Hotel X have?
```

---

# Phase 15 — RAG Tool

Convert the RAG pipeline into a LangChain Tool.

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

* [ ] Create RAG Tool
* [ ] Connect Tool to Retriever
* [ ] Return relevant context
* [ ] Return source information
* [ ] Handle unavailable information
* [ ] Test Tool independently

### Example

```text
search_hotel_knowledge(question)
```

---

# Phase 16 — Weather Tool

Add real-time external information.

```text
Agent
  ↓
Weather Tool
  ↓
Open-Meteo API
```

* [ ] Implement Weather Tool
* [ ] Get current weather
* [ ] Get weather forecast
* [ ] Support different locations
* [ ] Handle API errors
* [ ] Test Tool independently

### Example

```text
What will the weather be like in Tehran
during my trip?
```

---

# Phase 17 — LangChain Agent

Combine the Tools into an Agent.

```text
                    User
                      ↓
              LangChain Agent
                      │
          ┌───────────┼───────────┐
          ↓           ↓           ↓
      SQL Tool      RAG Tool   Weather Tool
          ↓           ↓           ↓
     PostgreSQL    pgvector    Open-Meteo
```

* [ ] Create LangChain Agent
* [ ] Register SQL Tool
* [ ] Register RAG Tool
* [ ] Register Weather Tool
* [ ] Define Tool descriptions
* [ ] Test Tool selection
* [ ] Test Agent responses
* [ ] Test Tool errors
* [ ] Test Agent fallback behavior

---

# Phase 18 — Multi-Tool Agent

Test questions that require multiple Tools.

### Example

```text
I have a booking from August 20 to August 23.
What will the weather be like and what is the
cancellation policy?
```

Expected flow:

```text
User
 ↓
Agent
 ├── SQL Tool
 │     ↓
 │   Booking Information
 │
 ├── Weather Tool
 │     ↓
 │   Weather Forecast
 │
 └── RAG Tool
       ↓
     Cancellation Policy
 ↓
Final Answer + Sources
```

* [ ] Test SQL-only questions
* [ ] Test RAG-only questions
* [ ] Test Weather-only questions
* [ ] Test SQL + RAG
* [ ] Test SQL + Weather
* [ ] Test RAG + Weather
* [ ] Test SQL + RAG + Weather
* [ ] Analyze Agent Tool selection
* [ ] Analyze final answer quality

---

# Phase 19 — Django Integration

Django is responsible for the application layer and communication with users.

```text
User
 ↓
Django
 ↓
LangChain Agent
 ↓
Tools
```

### Django Responsibilities

* [ ] User authentication
* [ ] User management
* [ ] API endpoints
* [ ] Chat endpoint
* [ ] Document upload endpoint
* [ ] Chat sessions
* [ ] Error handling
* [ ] Connect Django to LangChain Agent

### Example API

```text
POST /api/chat/
POST /api/documents/upload/
```

---

# Phase 20 — Simple Web Interface

Create a simple interface for demonstrating the system.

* [ ] Create chat page
* [ ] Add question input
* [ ] Display Agent answer
* [ ] Display sources
* [ ] Add document upload
* [ ] Display basic chat history
* [ ] Test complete user flow

The frontend should remain simple.

The main focus of the project is the AI and Agentic RAG system.

---

# Phase 21 — Dynamic Organization & Department

Extend the Hotel MVP to support the final project requirement.

```text
Organization
      ↓
Department
      ↓
RAG
      ↓
Documents
      ↓
Chunks + Embeddings
      ↓
pgvector
```

### Organization

* [ ] Create Organization model
* [ ] Create Organization API
* [ ] Create Organization management
* [ ] Connect users to organizations

### Department

* [ ] Create Department model
* [ ] Connect Department to Organization
* [ ] Create Department API
* [ ] Allow organizations to create departments

### Dynamic RAG

* [ ] Create RAG configuration model
* [ ] Connect RAG to Department
* [ ] Upload documents to a specific RAG
* [ ] Process documents dynamically
* [ ] Generate embeddings dynamically
* [ ] Store RAG metadata

---

# Phase 22 — Multi-Tenant RAG Isolation

Ensure that each Organization and Department only accesses its own knowledge.

### Metadata

Each vector should contain information such as:

```json
{
    "organization_id": 1,
    "department_id": 3,
    "rag_id": 5,
    "document_id": 17
}
```

* [ ] Add `organization_id` metadata
* [ ] Add `department_id` metadata
* [ ] Add `rag_id` metadata
* [ ] Implement metadata filtering
* [ ] Restrict retrieval by Organization
* [ ] Restrict retrieval by Department
* [ ] Restrict retrieval by RAG
* [ ] Test cross-organization access
* [ ] Test cross-department access
* [ ] Test permission boundaries

### Important Security Rule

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

# Phase 23 — Dynamic Tools & External Integrations

Make Tool availability and external integrations configurable.

* [ ] Define Tool configuration model
* [ ] Define external integration model
* [ ] Support Organization-specific integrations
* [ ] Support dynamic Tool configuration
* [ ] Dynamically determine available Tools
* [ ] Test Tool availability per Organization
* [ ] Test Tool availability per Department

### Example

```text
Organization A
├── SQL Tool
├── Hotel RAG Tool
└── Weather Tool

Organization B
├── SQL Tool
└── Finance RAG Tool
```

The infrastructure can remain shared while configuration,
permissions, data and RAG knowledge are isolated.

---

# Phase 24 — Final Testing

* [ ] Test document upload
* [ ] Test document processing
* [ ] Test indexing
* [ ] Test semantic search
* [ ] Test RAG
* [ ] Test SQL Tool
* [ ] Test Weather Tool
* [ ] Test Agent
* [ ] Test multi-tool questions
* [ ] Test source citations
* [ ] Test unanswerable questions
* [ ] Test Organization isolation
* [ ] Test Department isolation
* [ ] Test permissions
* [ ] Test API errors
* [ ] Test performance

---

# Phase 25 — Final Documentation

* [ ] Final architecture diagram
* [ ] Database ERD
* [ ] RAG pipeline diagram
* [ ] Agent / Tool architecture
* [ ] API documentation
* [ ] Setup instructions
* [ ] Environment configuration
* [ ] Chunking results
* [ ] Retrieval results
* [ ] Evaluation results
* [ ] Technical decisions
* [ ] Known limitations

---

# Phase 26 — Final Demonstration

### Basic RAG

* [ ] Upload Hotel documents
* [ ] Process and index documents
* [ ] Ask a question
* [ ] Retrieve relevant information
* [ ] Generate an answer
* [ ] Display source document and page

### Agent

* [ ] Ask a SQL question
* [ ] Ask a RAG question
* [ ] Ask a Weather question
* [ ] Ask a multi-tool question
* [ ] Show which Tool the Agent selected

### Dynamic RAG

* [ ] Create an Organization
* [ ] Create Departments
* [ ] Create independent RAGs
* [ ] Upload Department-specific documents
* [ ] Ask questions inside each RAG
* [ ] Demonstrate data isolation
* [ ] Demonstrate multiple Organizations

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
Embeddings
    ↓
pgvector
    ↑
User Question
    ↓
Similarity Search
    ↓
Relevant Chunks
    ↓
Prompt + Context
    ↓
LLM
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
             ┌─────────────┼─────────────┐
             ↓             ↓             ↓
         SQL Tool       RAG Tool    Weather Tool
             ↓             ↓             ↓
       PostgreSQL      pgvector    Open-Meteo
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
             ┌─────────────┼─────────────┐
             ↓             ↓             ↓
         SQL Tool       RAG Tool    External Tools
             ↓             ↓             ↓
       PostgreSQL      pgvector       APIs
                           │
                  Metadata Filtering
                           │
                  ┌────────┴────────┐
                  ↓                 ↓
             Organization       Department
                  ↓                 ↓
                    Independent RAGs
```

---

# 🚀 Final Goal

Build an Agentic RAG platform that can:

* [ ] Understand the user's question
* [ ] Select the appropriate Tool
* [ ] Retrieve information from structured data
* [ ] Retrieve information from private documents
* [ ] Access external real-time information when required
* [ ] Combine information from multiple sources
* [ ] Provide answers with supporting sources
* [ ] Avoid hallucinating unavailable information
* [ ] Support multiple Organizations
* [ ] Support multiple Departments per Organization
* [ ] Dynamically create independent RAGs
* [ ] Keep Organization and Department data isolated
* [ ] Dynamically manage Tools and integrations

```
