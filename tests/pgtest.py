"""G3.2c: the PostgreSQL test database, for the tests that need one (test_postgres.py, and the PostgreSQL backend of
test_tenancy.py). They run only when PA_TEST_DATABASE_URL is set, and only against a database that is clearly a test
database on this machine: a loopback host and a database name containing "test". Anything else is refused, so a
mistyped variable can never point the suite at a real or remote database. Each test gets a fresh schema with a random
name, dropped afterwards (CASCADE): nothing outside it is created, read or changed.

The psycopg binary driver connects through libpq (C), which the suite's Python-level network block doesn't see; these
rules are what keep it to the local test database."""

from __future__ import annotations

import contextlib
import os
import uuid
from urllib.parse import urlsplit

import pytest

URL_ENV = "PA_TEST_DATABASE_URL"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}

requires_postgres = pytest.mark.skipif(not os.environ.get(URL_ENV),
                                       reason=f"set {URL_ENV} to a local test PostgreSQL database to run these")


def test_url() -> str:
    url = os.environ.get(URL_ENV) or ""
    parts = urlsplit(url)
    if parts.scheme not in ("postgresql", "postgres"):
        raise RuntimeError(f"{URL_ENV} must be a postgresql:// URL")
    if (parts.hostname or "") not in LOOPBACK:
        raise RuntimeError(f"{URL_ENV} must point at this machine (127.0.0.1, localhost or ::1): the suite never "
                           "touches a remote database")
    if "test" not in parts.path.lower():
        raise RuntimeError(f"{URL_ENV}'s database name must contain 'test'")
    return url


test_url.__test__ = False  # a helper, not a test


@contextlib.contextmanager
def fresh_schema():
    """(url, schema): a new, empty schema in the test database; dropped with everything in it afterwards."""
    import psycopg

    url, schema = test_url(), f"pa_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield url, schema
    finally:
        from personal_agent import pg_pool

        pg_pool.close_all()  # no pooled connection outlives its test schema (or piles up across tests)
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
