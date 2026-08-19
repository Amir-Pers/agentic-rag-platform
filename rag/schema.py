from rag.database import get_connection


CREATE_RAG_CHUNKS_TABLE = """
CREATE TABLE IF NOT EXISTS rag_chunks (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    content TEXT NOT NULL,
    source VARCHAR(255) NOT NULL,
    page INTEGER NOT NULL,
    section VARCHAR(255),
    embedding VECTOR(1024) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def create_schema():
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(CREATE_RAG_CHUNKS_TABLE)

        connection.commit()