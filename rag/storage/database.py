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
    Run once per physical connection when the pool creates it
    (not on every checkout), so pgvector types are always
    registered without paying that cost per request.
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
    """
    Lazily create the process-wide connection pool.

    A single pool is shared by the whole process; connections are
    reused across requests instead of being opened and closed
    every time.
    """

    global _pool

    if _pool is None:
        _pool = ConnectionPool(
            conninfo=_build_conninfo(),
            min_size=1,
            max_size=10,
            configure=_configure_connection,
            open=True,
        )

        # Without an explicit close, the pool's background worker
        # and scheduler threads may not shut down cleanly when the
        # process exits, which is what produced the "couldn't stop
        # thread" warnings.
        atexit.register(_pool.close)

    return _pool


def get_connection():
    """
    Check out a connection from the shared pool.

    Usage is unchanged at call sites:

        with get_connection() as connection:
            ...

    The connection is returned to the pool (not closed) when the
    ``with`` block exits, so the underlying TCP/auth handshake is
    paid once per pooled connection, not once per call.
    """

    return _get_pool().connection()


def get_bootstrap_connection():
    """
    Open a single, unpooled connection with pgvector types NOT
    registered.

    This is only for one-off setup tasks that must run before
    pgvector can safely be registered — most notably enabling the
    ``vector`` extension itself (``CREATE EXTENSION IF NOT EXISTS
    vector;``) on a fresh database. Registering pgvector before the
    extension exists fails, and the shared pool always registers it
    on every physical connection it opens, so schema-bootstrap code
    must bypass the pool entirely and use this instead.

    Do not use this for regular query/application code — it opens
    a brand new connection with a full handshake every time and
    should only appear in setup scripts like ``create_rag_schema``.
    """

    return psycopg.connect(_build_conninfo())