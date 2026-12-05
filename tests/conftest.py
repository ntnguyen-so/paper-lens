import os

import psycopg
from psycopg import sql

os.environ.setdefault(
    "PAPER_LENS_DATABASE_URL",
    "postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens",
)

_INITIAL_SCHEMAS: set[str] = set()


def _paper_lens_schemas(connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name LIKE 'paper_lens%'"
        )
    }


def pytest_sessionstart(session):
    del session
    with psycopg.connect(os.environ["PAPER_LENS_DATABASE_URL"]) as connection:
        _INITIAL_SCHEMAS.update(_paper_lens_schemas(connection))


def pytest_sessionfinish(session, exitstatus):
    del session, exitstatus
    with psycopg.connect(os.environ["PAPER_LENS_DATABASE_URL"], autocommit=True) as connection:
        for schema in _paper_lens_schemas(connection) - _INITIAL_SCHEMAS:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
            )
