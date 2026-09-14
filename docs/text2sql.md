# Text2SQL Subsystem

## Overview

The `text2sql` subsystem converts natural-language questions into safe PostgreSQL `SELECT` queries and executes them against the hotel database.

The subsystem is designed to be independent from the main LangChain Agent and can use a dedicated LLM configured through environment variables.

The current LLM provider is **OpenRouter**.

The main responsibilities are:

1. Read the database schema.
2. Generate SQL from a natural-language question.
3. Validate the generated SQL.
4. Execute the validated query.
5. Repair the query once if PostgreSQL returns an execution error.
6. Return the database result to the caller.

The subsystem does **not** generate the final natural-language response for the user. The main Agent is responsible for interpreting the result and generating the final response.

---

## Architecture

```text
User Question
      |
      v
+----------------------+
|      Text2SQL        |
|      Pipeline        |
+----------+-----------+
           |
           v
+----------------------+
|       schema.py      |
|  Database Introspect |
+----------+-----------+
           |
           v
+----------------------+
|     generator.py     |
|      OpenRouter      |
+----------+-----------+
           |
           v
+----------------------+
|    validator.py      |
|   SQL Safety Check   |
+----------+-----------+
           |
           v
+----------------------+
|      PostgreSQL      |
+----------+-----------+
           |
       Success?
        /     \
      Yes      No
       |        |
       |        v
       |   +----------------+
       |   |   repair_sql   |
       |   |    OpenRouter  |
       |   +-------+--------+
       |           |
       |           v
       |      validator.py
       |           |
       |           v
       |       PostgreSQL
       |
       v
    Result
```

---

# Directory Structure

```text
text2sql/
├── __init__.py
├── config.py
├── schema.py
├── generator.py
├── validator.py
└── pipeline.py
```

The Text2SQL subsystem is also exposed to the rest of the application through:

```text
tools/
└── text2sql_tool.py

agent/
└── tools/
    └── text2sql_tools.py
```

---

# File Responsibilities

## `config.py`

Responsible for loading Text2SQL-specific configuration from `.env`.

The Text2SQL LLM configuration is intentionally separated from the main Agent LLM configuration.

Example:

```env
TEXT2SQL_LLM_PROVIDER=openrouter
TEXT2SQL_LLM_MODEL=z-ai/glm-5.3-flash
TEXT2SQL_LLM_API_BASE_URL=https://openrouter.ai/api/v1
TEXT2SQL_LLM_API_KEY=YOUR_OPENROUTER_API_KEY

TEXT2SQL_MAX_QUERY_LENGTH=4000
TEXT2SQL_MAX_JOINS=5
TEXT2SQL_MAX_REPAIR_ATTEMPTS=1
```

### Configuration Parameters

| Variable                       | Description                       |
| ------------------------------ | --------------------------------- |
| `TEXT2SQL_LLM_PROVIDER`        | LLM provider                      |
| `TEXT2SQL_LLM_MODEL`           | OpenRouter model ID               |
| `TEXT2SQL_LLM_API_BASE_URL`    | OpenRouter API endpoint           |
| `TEXT2SQL_LLM_API_KEY`         | OpenRouter API key                |
| `TEXT2SQL_MAX_QUERY_LENGTH`    | Maximum SQL query length          |
| `TEXT2SQL_MAX_JOINS`           | Maximum number of JOIN operations |
| `TEXT2SQL_MAX_REPAIR_ATTEMPTS` | Maximum SQL repair attempts       |

---

# `schema.py`

Responsible for reading the database schema required by the Text2SQL model.

It uses the existing database connection layer:

```python
from database.connection import get_connection
```

It does **not** create a separate PostgreSQL connection.

Only the following tables are currently exposed to Text2SQL:

```text
hotel_hotel
hotel_room
hotel_customer
hotel_booking
```

The schema includes:

* table names
* column names
* PostgreSQL data types
* foreign-key relationships

Example schema:

```text
TABLE hotel_hotel
  - id: bigint
  - name: character varying
  - city: character varying
  - star_rating: integer
  - phone: character varying
  - email: character varying

TABLE hotel_room
  - id: bigint
  - room_number: character varying
  - capacity: smallint
  - price_per_night: numeric
  - hotel_id: bigint

TABLE hotel_customer
  - id: bigint
  - first_name: character varying
  - last_name: character varying

TABLE hotel_booking
  - id: bigint
  - booking_date: date
  - check_in: date
  - check_out: date
  - customer_id: bigint
  - room_id: bigint

RELATIONSHIPS
  - hotel_booking.customer_id -> hotel_customer.id
  - hotel_booking.room_id -> hotel_room.id
  - hotel_room.hotel_id -> hotel_hotel.id
```

The schema is provided to the LLM as context before SQL generation.

---

# `generator.py`

Responsible for communication with the Text2SQL LLM.

The current implementation uses:

```python
from langchain_openai import ChatOpenAI
```

with OpenRouter's OpenAI-compatible API.

Architecture:

```text
generator.py
      |
      v
ChatOpenAI
      |
      v
OpenRouter
      |
      v
Selected Text2SQL Model
```

The model receives:

* the database schema
* the user's natural-language question

and must return:

```text
ONE PostgreSQL SELECT query
```

without:

* Markdown
* explanations
* multiple statements
* data modification commands

---

## Generate

The initial SQL query is generated using:

```python
generate_sql(
    question=question,
    schema=schema,
)
```

Example:

```text
User:
هتل‌های ۵ ستاره تهران را نشان بده
```

Possible generated SQL:

```sql
SELECT
    name,
    city,
    star_rating,
    phone,
    email
FROM hotel_hotel
WHERE city = 'تهران'
  AND star_rating = 5
```

---

## Repair

SQL generation and SQL repair are intentionally separated.

Repair is handled by:

```python
repair_sql(
    question=question,
    schema=schema,
    previous_sql=sql,
    error=error,
)
```

The repair model receives:

* original question
* database schema
* previous SQL
* PostgreSQL error

and generates a corrected `SELECT` query.

---

# `validator.py`

Responsible for validating SQL before it reaches PostgreSQL.

The LLM is not trusted to always follow the prompt, therefore generated SQL must pass a validation layer.

## Validation Rules

The validator currently checks:

### 1. Empty query

Empty SQL is rejected.

### 2. Maximum query length

Queries longer than:

```env
TEXT2SQL_MAX_QUERY_LENGTH
```

are rejected.

### 3. SELECT-only

The query must start with:

```sql
SELECT
```

### 4. Dangerous keywords

The following operations are blocked:

```text
INSERT
UPDATE
DELETE
DROP
ALTER
TRUNCATE
CREATE
GRANT
REVOKE
COMMENT
VACUUM
ANALYZE
CALL
DO
MERGE
COPY
SET
```

### 5. Multiple statements

Queries containing multiple SQL statements are rejected.

For example:

```sql
SELECT name FROM hotel_hotel;
DROP TABLE hotel_hotel
```

is rejected.

### 6. JOIN limit

The number of JOIN operations is limited by:

```env
TEXT2SQL_MAX_JOINS
```

---

# `pipeline.py`

`pipeline.py` is the main orchestration layer of the Text2SQL subsystem.

Its public entry point is:

```python
run_text2sql(question)
```

The pipeline performs the following operations:

```text
Question
   |
   v
get_database_schema()
   |
   v
generate_sql()
   |
   v
validate_sql()
   |
   v
execute_query()
   |
   +---- Success ----> Format Result
   |
   +---- Error
           |
           v
       repair_sql()
           |
           v
       validate_sql()
           |
           v
       execute_query()
```

The number of repair attempts is controlled by:

```env
TEXT2SQL_MAX_REPAIR_ATTEMPTS=1
```

The default architecture allows only one repair attempt to prevent infinite loops.

---

# Database Integration

Text2SQL does not create its own database connection.

It reuses the existing database package:

```text
database/
├── connection.py
└── executor.py
```

The execution flow is:

```text
Text2SQL
    |
    v
database.executor.execute_query()
    |
    v
database.connection.get_connection()
    |
    v
PostgreSQL
```

This keeps database connection management centralized.

---

# Result Handling

The Text2SQL subsystem returns raw database results in a compact text format.

Example database result:

```text
1 | هتل اسپیناس پالاس | تهران | 5 | +98-21-91000000 | info@espinaspalace.com
2 | هتل پارسیان آزادی | تهران | 5 | +98-21-44550000 | reservation@azadihotel.com
```

The Text2SQL subsystem does not convert this into a natural-language answer.

Instead:

```text
Database Result
      |
      v
Main Agent
      |
      v
Natural Language Answer
```

This separation allows the main Agent to decide how the result should be presented to the user.

---

# LangChain Integration

The Text2SQL subsystem is exposed through a normal Python wrapper before being converted into a LangChain tool.

Architecture:

```text
text2sql.pipeline
       |
       v
tools/text2sql_tool.py
       |
       v
agent/tools/text2sql_tools.py
       |
       v
LangChain Agent
```

---

## `tools/text2sql_tool.py`

This layer provides a normal Python function:

```python
query_hotel_database(question)
```

Its responsibility is only to call:

```python
run_text2sql(question)
```

This keeps the core Text2SQL implementation independent from LangChain.

---

## `agent/tools/text2sql_tools.py`

This layer exposes the functionality as a LangChain tool:

```python
@tool
def query_database_tool(question: str) -> str:
    ...
```

The Agent sees:

```text
query_database_tool
```

and can invoke it when SQL-based analysis is required.

---

# Tool Selection Policy

The Text2SQL tool should not replace existing dedicated hotel tools.

The main Agent should prefer dedicated tools whenever they can directly answer the question.

Examples:

### Simple hotel search

```text
هتل‌های تهران را پیدا کن
```

Prefer:

```text
search_hotels
```

instead of:

```text
query_database_tool
```

### Room availability

```text
آیا اتاقی برای این هتل موجود است؟
```

Prefer:

```text
check_room_availability
```

### Customer bookings

```text
رزروهای مشتری را نشان بده
```

Prefer:

```text
get_customer_bookings
```

### Analytical question

```text
میانگین قیمت اتاق‌های هر هتل چقدر است؟
```

Use:

```text
query_database_tool
```

### Aggregation

```text
تعداد رزروهای هر مشتری را نشان بده
```

Use:

```text
query_database_tool
```

### Multi-table analysis

```text
کدام هتل بیشترین تعداد رزرو را دارد؟
```

Use:

```text
query_database_tool
```

---

# Security Model

Text2SQL follows a defense-in-depth approach.

The security flow is:

```text
LLM-generated SQL
       |
       v
SQL Validator
       |
       v
Allowed SQL
       |
       v
Database Executor
       |
       v
PostgreSQL
```

The LLM prompt alone is not considered a security boundary.

The validator provides an additional protection layer.

---

# Recommended Database Security

For production deployments, Text2SQL should ideally use a PostgreSQL role with read-only permissions.

The database role should have permission to perform:

```sql
SELECT
```

on the required hotel tables.

It should not have permissions for:

```text
INSERT
UPDATE
DELETE
DROP
ALTER
TRUNCATE
CREATE
GRANT
REVOKE
```

This creates a second layer of protection in case the application-level validation is bypassed.

---

## Generator Test

```powershell
python test_text2sql_generator.py
```

Verifies:

* OpenRouter connection
* model configuration
* schema-aware SQL generation

---

## Validator Test

```powershell
python test_text2sql_validator.py
```

Verifies:

* valid SELECT queries
* JOIN queries
* DELETE rejection
* UPDATE rejection
* DROP rejection
* multiple statement rejection

---

## Pipeline Test

```powershell
python test_text2sql_pipeline.py
```

Verifies the complete flow:

```text
Question
→ Schema
→ OpenRouter
→ SQL
→ Validation
→ PostgreSQL
→ Result
```

---

# Current Status

The following components are implemented and tested:

* [x] Text2SQL package
* [x] Dedicated Text2SQL configuration
* [x] OpenRouter integration
* [x] Database schema introspection
* [x] Foreign-key relationship discovery
* [x] SQL generation
* [x] SQL validation
* [x] Generate/Repair separation
* [x] PostgreSQL execution
* [x] SQL repair mechanism
* [x] End-to-end pipeline
* [x] Python tool wrapper
* [x] LangChain tool wrapper
* [x] Agent integration testing
* [x] WebSocket integration testing
* [ ] Read-only PostgreSQL role
* [ ] Advanced SQL validation
* [ ] Result formatting improvements
* [ ] Query performance controls
* [ ] Production monitoring

---

# Design Principles

The Text2SQL subsystem follows these principles:

### 1. Separation of Concerns

Each file has one primary responsibility.

```text
config.py      → configuration
schema.py      → database schema
generator.py   → SQL generation and repair
validator.py   → SQL validation
pipeline.py    → orchestration
```

### 2. Reuse Existing Infrastructure

Database connections are managed by the existing `database` package.

Text2SQL does not create another connection layer.

### 3. LLM Independence

Text2SQL has its own LLM configuration and can use a different model from the main Agent.

### 4. Defense in Depth

Prompt restrictions are combined with application-level SQL validation and, ideally, database-level read-only permissions.

### 5. Agent Independence

The core Text2SQL implementation does not depend on LangChain.

LangChain integration exists only at the adapter layer.

### 6. Controlled Repair

SQL execution errors can trigger a limited repair cycle.

The number of repair attempts is configurable and defaults to one.

---

# Example

A complete request can follow this path:

```text
User:
میانگین قیمت اتاق‌های هر هتل را نشان بده
```

The Agent decides that SQL analysis is appropriate.

```text
query_database_tool
          |
          v
run_text2sql()
          |
          v
get_database_schema()
          |
          v
OpenRouter
          |
          v
SELECT
    h.name,
    AVG(r.price_per_night)
FROM hotel_hotel h
JOIN hotel_room r
    ON r.hotel_id = h.id
GROUP BY h.id, h.name
          |
          v
validate_sql()
          |
          v
execute_query()
          |
          v
PostgreSQL
          |
          v
Database Result
          |
          v
Main Agent
          |
          v
Natural Language Response
```

---

# Future Improvements

Potential future improvements include:

* schema caching
* table/column allowlists generated from configuration
* stronger SQL parsing using a PostgreSQL SQL parser
* query timeout
* row-count limits
* pagination
* result metadata
* column-name preservation in results
* structured JSON results
* query logging
* latency monitoring
* token usage monitoring
* read-only PostgreSQL role
* query cost estimation
* protection against expensive Cartesian joins
* better handling of Persian/English city and hotel names
* semantic database metadata
* few-shot SQL examples
* query confidence scoring
* more advanced repair strategies

---

# Summary

The Text2SQL subsystem is an independent, schema-aware SQL execution layer.

Its core flow is:

```text
Natural Language
       ↓
Schema Introspection
       ↓
OpenRouter LLM
       ↓
SQL Generation
       ↓
SQL Validation
       ↓
PostgreSQL
       ↓
Optional Repair
       ↓
Database Result
       ↓
Main Agent
```

The subsystem is intentionally separated from the main Agent so that it can evolve independently while remaining accessible through a LangChain tool.
