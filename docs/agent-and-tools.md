# Agent & Tools Architecture

## Overview

The Agentic RAG Hotel Platform uses a LangChain-based agent to understand user requests,
select the appropriate tools, retrieve grounded information, and generate the final answer.

The main flow is:

User
  ↓
Django Backend
  ↓
LangChain Agent
  ↓
┌──────────────┬──────────────┬──────────────┬──────────────┐
│ SQL Tools    │ RAG Tools    │ Weather Tool │ Date Tool    │
└──────────────┴──────────────┴──────────────┴──────────────┘
  ↓
Grounded Result
  ↓
Agent
  ↓
Final Answer


## Project Structure

```text
agentic-rag-platform/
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
└── docs/
    └── agent-and-tools.md
````

# Agent

The Agent is responsible for understanding the user's request and deciding which
tool or tools should be called.

The Agent does not directly access the database, vector store, weather API, or
date conversion logic. Instead, it interacts with controlled tools.

Main responsibilities:

* Understand the user's intent.
* Select the appropriate tool.
* Extract tool arguments from the user's request.
* Convert Jalali dates when required by a tool.
* Execute multiple tools when necessary.
* Use retrieved information to generate the final answer.
* Avoid answering unsupported questions.
* Keep answers grounded in tool and RAG results.

## Agent Components

### `agent/agent.py`

Main Agent definition and execution logic.

This module creates the LangChain Agent and registers the available tools.

Conceptually:

```text
User Query
    ↓
Agent
    ↓
Tool Selection
    ↓
Tool Execution
    ↓
Tool Result
    ↓
Agent
    ↓
Final Response
```

### `agent/config.py`

Contains Agent-related configuration.

Examples include:

* LLM provider
* LLM model
* Agent settings
* Runtime configuration

### `agent/prompts.py`

Contains the Agent system prompt.

The system prompt defines:

* Tool selection rules
* Out-of-scope behavior
* Grounding requirements
* Date conversion rules
* Response language and style
* Error handling
* Restrictions on unsupported claims

# Agent Tools

Agent tools are thin LangChain wrappers around the core application tools.

They provide a controlled interface between the Agent and the application's
business logic.

## Tool Architecture

```text
                    Agent
                      │
          ┌───────────┼───────────┐
          │           │           │
          ▼           ▼           ▼
       SQL Tools   RAG Tools   Weather Tools
          │           │           │
          │           │           │
          ▼           ▼           ▼
      SQL Core     RAG Core    Weather Core
          │           │           │
          ▼           ▼           ▼
      PostgreSQL   Vector DB    Weather API


                    Agent
                      │
                      ▼
                  Date Tool
                      │
                      ▼
                Python/jdatetime
```

# SQL Tools

## File

```text
agent/tools/sql_tools.py
```

SQL tools expose hotel and booking operations to the Agent.

The Agent does not generate arbitrary SQL queries.

Instead, SQL operations are predefined and validated.

Available operations include:

* `search_hotels`
* `search_rooms`
* `check_room_availability`
* `get_customer_bookings`
* `get_booking`

## Core SQL Logic

```text
agent/tools/sql_tools.py
          ↓
tools/sql_tool.py
          ↓
tools/validation.py
          ↓
database/
          ↓
PostgreSQL
```

### `search_hotels`

Search hotels using filters such as:

* Hotel name
* City
* Star rating

### `search_rooms`

Search available room information using filters such as:

* Hotel
* City
* Minimum capacity
* Maximum price

### `check_room_availability`

Checks whether rooms are available for a specific date range.

The input dates must be Gregorian dates before reaching the database layer.

### `get_customer_bookings`

Retrieves bookings associated with a customer.

### `get_booking`

Retrieves a booking using its booking ID.

# RAG Tools

## File

```text
agent/tools/rag_tools.py
```

RAG tools allow the Agent to search the hotel knowledge base.

They are used for questions that require information from hotel documents,
policies, facilities, rules, descriptions, and other unstructured data.

## RAG Flow

```text
Agent
  ↓
RAG Tool
  ↓
RAG Pipeline
  ↓
Hybrid Retrieval
  ├── Semantic Search
  └── Keyword Search
  ↓
Reranker
  ↓
Relevant Documents
  ↓
Grounded Generation
  ↓
Answer
```

## Retrieval

The RAG system combines semantic and keyword retrieval.

Conceptually:

```text
Hybrid Score =
    Semantic Score × Semantic Weight
    +
    Keyword Score × Keyword Weight
```

The retrieved candidates are then passed to the reranker.

## Reranker

The reranker improves the ordering of retrieved documents based on their
relevance to the user's query.

The current architecture supports multiple reranker providers:

```text
rag/reranker/
├── base.py
├── bge.py
├── jina.py
├── llama_cpp.py
├── openai_compatible.py
├── none.py
└── service.py
```

The provider can be selected through configuration.

For API-based reranking, an OpenAI-compatible client is used.

# Weather Tool

## File

```text
agent/tools/weather_tools.py
```

The Weather Tool provides weather information for supported locations.

The Agent should use this tool when the user asks for current or forecast
weather information.

Conceptually:

```text
Agent
  ↓
Weather Tool
  ↓
Weather Service
  ↓
Weather API
  ↓
Formatted Weather Result
  ↓
Agent
```

## Weather Components

```text
tools/weather_tool.py
tools/weather/
```

The weather implementation is separated from the Agent so that the Agent
only interacts with a simple tool interface.

# Date Tool

## File

```text
agent/tools/date_tools.py
```

The Date Tool converts Jalali/Persian calendar dates to Gregorian dates.

This is important because database operations use Gregorian dates.

## Date Flow

```text
User
  ↓
"1405/06/20"
  ↓
Date Tool
  ↓
"2026-09-11"
  ↓
SQL / Availability Tool
```

## Core Implementation

```text
agent/tools/date_tools.py
        ↓
tools/date_tool.py
        ↓
jdatetime
        ↓
Gregorian ISO Date
```

The Agent must not manually convert Jalali dates.

When a tool requires a Gregorian date, the Agent should call the Date Tool first
and use the exact Gregorian date returned by the tool.

# Validation

## File

```text
tools/validation.py
```

Validation is handled outside the Agent.

Pydantic models validate tool inputs before they reach the database or other
core services.

Examples include:

* Required fields
* String length limits
* Positive numeric values
* Price validation
* City normalization
* Date range validation
* Booking ID validation

## Example

```text
Agent
  ↓
Tool
  ↓
Pydantic Validation
  ↓
Core Logic
  ↓
Database / API
```

# Formatters

## Directory

```text
tools/formatters/
├── sql.py
├── weather.py
└── dates.py
```

Formatters are responsible for presentation and should not contain core
business logic.

Examples:

* Formatting SQL results
* Formatting weather results
* Formatting dates for the user

## Date Formatting

Date conversion and date presentation are separate concerns.

```text
Date Tool
    ↓
Business/Tool Input
    ↓
Gregorian Date


Date Formatter
    ↓
Final User Presentation
    ↓
Jalali Date (when required)
```

# Separation of Responsibilities

The project follows a layered architecture.

```text
┌─────────────────────────────────────┐
│              Agent                  │
│  Intent + Tool Selection + Answer  │
└──────────────────┬──────────────────┘
                   │
                   ▼
┌─────────────────────────────────────┐
│          Agent Tool Wrappers        │
│       agent/tools/*.py              │
└──────────────────┬──────────────────┘
                   │
                   ▼
┌─────────────────────────────────────┐
│          Core Application Tools     │
│          tools/*.py                 │
└──────────────┬───────────┬──────────┘
               │           │
               ▼           ▼
          PostgreSQL       APIs
               │
               ▼
        RAG / Weather / SQL
```

## Design Principles

### 1. Agent should not contain business logic

The Agent decides what to do.

Core tools decide how to do it.

### 2. No arbitrary SQL generation

Database access is performed through predefined and validated operations.

### 3. Validation happens before execution

Tool arguments are validated before reaching external systems or the database.

### 4. Date conversion is deterministic

Date conversion uses the local Date Tool rather than relying on LLM reasoning.

### 5. RAG answers must be grounded

The RAG pipeline should only use retrieved and validated information when
answering document-based questions.

### 6. Providers are replaceable

External providers are isolated behind provider interfaces.

For example:

```text
LLM
├── Ollama
└── OpenAI-Compatible API

Reranker
├── BGE
├── Jina
├── API
└── None
```

This allows providers and models to be changed through configuration without
changing the Agent's core logic.

# Configuration

Provider selection is controlled through environment variables.

Example:

```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:8b

RERANKER_PROVIDER=llama_cpp
RERANKER_MODEL=bge-reranker-v2-m3-Q4_K_M.gguf
```

Sensitive values such as API keys must never be committed to Git.

# Summary

The Agentic RAG architecture separates reasoning, tools, business logic,
retrieval, validation, and external providers.

The main principle is:

```text
Agent decides WHAT to do.
Tools define HOW the operation is exposed.
Core services define HOW it is implemented.
Providers define WHERE the operation is executed.
```

This separation makes the system easier to test, maintain, and migrate between
local and API-based models.
