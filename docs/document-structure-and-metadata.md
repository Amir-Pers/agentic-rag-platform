# Phase 11 — Document Structure & Metadata

## Overview

Phase 11 introduces document structure awareness into the RAG
ingestion pipeline.

The main goal is to preserve section information extracted from
PDF documents all the way through:

PDF → ingestion → section extraction → chunking → PostgreSQL
→ retrieval → RAG context → final response sources

## Final Architecture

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
````

## Document Metadata

Every document entering the chunking stage contains:

* `source`
* `page`
* `section`

Example:

```python
{
    "source": "abbasi.pdf",
    "page": 1,
    "section": "شرایط لغو رزرو",
}
```

## Section Extraction

`extract_sections()` detects section headings based on document
structure rather than a fixed hotel-specific vocabulary.

A heading is recognized when:

* it is short;
* it is not a bullet item;
* it contains actual text;
* it does not look like a sentence ending;
* it is immediately followed by a bullet list.

This allows headings such as:

* شرایط لغو رزرو
* قوانین و مقررات هتل
* ضوابط ورود و خروج
* ضوابط صبحانه

to be detected without hardcoding these names.

## Section-Level Documents

Unlike the original page-level ingestion model, section extraction
may split a single page into multiple Documents.

For example:

```text
Page 1
 ├── شرایط لغو رزرو
 ├── قوانین و مقررات هتل
 └── ضوابط ورود و خروج
```

becomes:

```text
Document(section="شرایط لغو رزرو")
Document(section="قوانین و مقررات هتل")
Document(section="ضوابط ورود و خروج")
```

The original `source` and `page` metadata are preserved.

## Cross-Page Sections

If a section continues onto the next page without a new heading,
the active section is propagated to the next page.

Example:

```text
Page 1:
section = ضوابط ورود و خروج

Page 2:
(no new heading)
```

Page 2 continues to use:

```python
section = "ضوابط ورود و خروج"
```

## Sections Without a Reliable Heading

If no section can be identified, the metadata remains:

```python
section = None
```

This is an intentional fallback and is not considered an error.

## Chunking

`split_documents()` uses LangChain's
`RecursiveCharacterTextSplitter`.

LangChain preserves the metadata of the source Document when creating
chunks.

Therefore:

```text
section Document
      │
      ▼
   chunking
      │
      ▼
chunk.metadata["section"]
```

is preserved automatically.

## PostgreSQL

The `rag_chunks` table stores:

* `id`
* `content`
* `source`
* `page`
* `section`
* `embedding`

The `section` value is stored together with every chunk.

## Retrieval

`search_similar_documents()` returns:

```python
{
    "id": ...,
    "content": ...,
    "source": ...,
    "page": ...,
    "section": ...,
    "distance": ...,
}
```

Therefore section metadata is available to the RAG layer after
retrieval.

## RAG Context

Retrieved chunks are rendered into the prompt with:

```text
[CHUNK_ID: 123]
Source: abbasi.pdf
Page: 1
Section: شرایط لغو رزرو
```

This makes the document structure visible to the LLM.

## Final Response

The LLM returns the IDs of the chunks it actually used.

`build_sources()` maps those IDs back to the retrieved chunks and
constructs `RAGSource` objects containing:

* `chunk_id`
* `source`
* `page`
* `section`
* `content`

Thus section metadata reaches the final application response.

## Testing

Phase 11 verifies:

* section extraction;
* section metadata propagation;
* source metadata;
* page metadata;
* `section=None` fallback;
* metadata persistence through chunking;
* PostgreSQL storage;
* retrieval metadata;
* final RAG response metadata.

## Intentionally Deferred

The following metadata features are intentionally deferred:

* `chunk_index`
* stable `document_id`
* explicit document/chunk relationship
* chunk ordering metadata

These can be introduced later when the application requires stable
document-level identity or deterministic chunk ordering.
