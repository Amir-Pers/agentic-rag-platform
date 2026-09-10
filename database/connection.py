import atexit
import os

import psycopg
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from dotenv import load_dotenv


load_dotenv()

_pool: ConnectionPool | None = None


def _configure_connection(connection: psycopg.Connection) -> None:
    """
    Register pgvector types once for each physical connection
    created by the shared PostgreSQL connection pool.
    """
    register_vector(connection)


def _build_conninfo() -> str:
    return (
        f"dbname={os.environ['POSTGRES_DB']} "
        f"user={os.environ['POSTGRES_USER']} "
        f"password={os.environ['POSTGRES_PASSWORD']} "
        f"host={os.environ['POSTGRES_HOST']} "
        f"port={os.environ.get('POSTGRES_PORT', '5432')}"
    )


def _get_pool() -> ConnectionPool:
    global _pool

    if _pool is None:
        _pool = ConnectionPool(
            conninfo=_build_conninfo(),
            min_size=1,
            max_size=10,
            configure=_configure_connection,
            open=True,
        )

        atexit.register(_pool.close)

    return _pool


def get_connection():
    """
    Return a connection from the shared PostgreSQL pool.

    Usage:

        with get_connection() as connection:
            ...
    """
    return _get_pool().connection()


def close_pool() -> None:
    """
    Close the PostgreSQL connection pool.

    Normally this is handled automatically at process exit.
    """
    global _pool

    if _pool is not None:
        _pool.close()
        _pool = None


def get_bootstrap_connection():
    """
    Open a single unpooled connection for database bootstrap tasks.

    This connection does not register pgvector types and should only
    be used for database initialization tasks such as enabling the
    pgvector extension.
    """
    return psycopg.connect(_build_conninfo())