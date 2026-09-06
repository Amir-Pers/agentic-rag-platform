from rag.core.config import EMBEDDING_DIMENSION

from rag.storage.database import get_connection

CREATE_DOCUMENTS_TABLE = """
CREATE TABLE IF NOT EXISTS documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    sha256 CHAR(64) NOT NULL UNIQUE,
    file_path TEXT NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


CREATE_RAG_CHUNKS_TABLE = f"""
CREATE TABLE IF NOT EXISTS rag_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id BIGINT NOT NULL
        REFERENCES documents(id)
        ON DELETE CASCADE,

    chunk_index INTEGER NOT NULL,

    content TEXT NOT NULL,
    page INTEGER NOT NULL,
    section VARCHAR(255),

    embedding VECTOR({EMBEDDING_DIMENSION}) NOT NULL,

    search_vector TSVECTOR
        GENERATED ALWAYS AS (
            to_tsvector('simple', content)
        ) STORED,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT rag_chunks_document_chunk_unique
        UNIQUE (document_id, chunk_index),

    CONSTRAINT rag_chunks_chunk_index_nonnegative
        CHECK (chunk_index >= 0)
);
"""


CREATE_DOCUMENT_ID_INDEX = """
CREATE INDEX IF NOT EXISTS idx_rag_chunks_document_id
ON rag_chunks(document_id);
"""


CREATE_SEARCH_VECTOR_INDEX = """
CREATE INDEX IF NOT EXISTS idx_rag_chunks_search_vector
ON rag_chunks
USING GIN(search_vector);
"""


CREATE_EMBEDDING_INDEX = """
CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw
ON rag_chunks
USING hnsw (embedding vector_cosine_ops);
"""


def create_schema():
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(CREATE_DOCUMENTS_TABLE)
            cursor.execute(CREATE_RAG_CHUNKS_TABLE)
            cursor.execute(CREATE_DOCUMENT_ID_INDEX)
            cursor.execute(CREATE_SEARCH_VECTOR_INDEX)
            cursor.execute(CREATE_EMBEDDING_INDEX)

        connection.commit()