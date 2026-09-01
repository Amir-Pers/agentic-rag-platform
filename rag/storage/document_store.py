"""
Document-level storage and deduplication utilities.

This module provides:
    - SHA-256 calculation for uploaded files.
    - Lookup of documents by content hash.
    - Creation of document records.
    - Idempotent document registration based on SHA-256.

The document ID returned by `get_or_create_document()` is used by
the ingestion pipeline to associate chunks with their parent document.
"""

import hashlib
from pathlib import Path

from rag.storage.database import get_connection


def calculate_sha256(file_path: str | Path) -> str:
    """
    Calculate the SHA-256 hash of a file.

    The hash is calculated from the file bytes, so two files with
    identical content produce the same hash regardless of filename.

    Args:
        file_path: Path to the file.

    Returns:
        The hexadecimal SHA-256 digest.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path does not point to a file.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_document_by_sha256(sha256: str) -> dict | None:
    """
    Return an existing document matching the given SHA-256 hash.

    Args:
        sha256: SHA-256 hexadecimal digest.

    Returns:
        A dictionary containing document metadata, or None if no
        matching document exists.

    Raises:
        ValueError: If the SHA-256 value is empty.
    """
    if not sha256 or not sha256.strip():
        raise ValueError("SHA-256 cannot be empty.")

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    id,
                    name,
                    sha256,
                    file_path,
                    uploaded_at
                FROM documents
                WHERE sha256 = %s;
                """,
                (sha256,),
            )

            row = cursor.fetchone()

    if row is None:
        return None

    return {
        "id": row[0],
        "name": row[1],
        "sha256": row[2],
        "file_path": row[3],
        "uploaded_at": row[4],
    }


def create_document(
    name: str,
    sha256: str,
    file_path: str | Path,
) -> int:
    """
    Create a new document record.

    Args:
        name: Original document filename.
        sha256: SHA-256 hash of the document content.
        file_path: Path to the stored document.

    Returns:
        The database ID of the created document.

    Raises:
        ValueError: If required values are empty.
    """
    if not name or not name.strip():
        raise ValueError("Document name cannot be empty.")

    if not sha256 or not sha256.strip():
        raise ValueError("SHA-256 cannot be empty.")

    file_path = Path(file_path)

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO documents (
                    name,
                    sha256,
                    file_path
                )
                VALUES (%s, %s, %s)
                RETURNING id;
                """,
                (
                    name,
                    sha256,
                    str(file_path),
                ),
            )

            row = cursor.fetchone()

        connection.commit()

    return row[0]


def get_or_create_document(file_path: str | Path) -> int:
    """
    Return the document ID for a file, creating the document if needed.

    The file content is identified by its SHA-256 hash. Therefore,
    registering the same file multiple times returns the same
    document ID instead of creating duplicate document records.

    Workflow:

        PDF
         ↓
        SHA-256
         ↓
        existing?
         ├── YES → existing document ID
         └── NO  → create document → document ID

    Args:
        file_path: Path to the document file.

    Returns:
        The database document ID.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path does not point to a file.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    sha256 = calculate_sha256(file_path)

    existing_document = get_document_by_sha256(sha256)

    if existing_document is not None:
        return existing_document["id"]

    return create_document(
        name=file_path.name,
        sha256=sha256,
        file_path=file_path,
    )