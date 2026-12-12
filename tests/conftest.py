import os
from urllib.parse import urlsplit

import psycopg
import pytest
from psycopg import sql

os.environ.setdefault(
    "PAPER_LENS_DATABASE_URL",
    "postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens",
)

_INITIAL_SCHEMAS: set[str] = set()
_CONNECTED = False


def _redacted_endpoint(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    return f"{host}:{port}"


def _paper_lens_schemas(connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name LIKE 'paper_lens%'"
        )
    }


def pytest_sessionstart(session):
    global _CONNECTED
    del session
    url = os.environ["PAPER_LENS_DATABASE_URL"]
    try:
        with psycopg.connect(url, connect_timeout=3) as connection:
            _INITIAL_SCHEMAS.update(_paper_lens_schemas(connection))
            _CONNECTED = True
    except psycopg.OperationalError as error:
        endpoint = _redacted_endpoint(url)
        raise pytest.UsageError(
            f"PostgreSQL is not reachable at {endpoint}. "
            "Start it with: docker compose up -d postgres"
        ) from error


def pytest_sessionfinish(session, exitstatus):
    del session, exitstatus
    if not _CONNECTED:
        return
    with psycopg.connect(
        os.environ["PAPER_LENS_DATABASE_URL"], autocommit=True, connect_timeout=3
    ) as connection:
        for schema in _paper_lens_schemas(connection) - _INITIAL_SCHEMAS:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
            )
