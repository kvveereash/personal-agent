"""G3.6: the guards that keep the offline tests away from the owner's real staging setup (tests/conftest.py).
Found in the local staging trial: with a real .streamlit/secrets.toml in the project, page tests read it and wrote
synthetic test rows to the staging database."""

from __future__ import annotations

import os

import pytest

from personal_agent.config import PROJECT_ROOT


def test_streamlit_never_reads_the_projects_secrets_file():
    import streamlit as st
    from streamlit import config

    files = [os.path.normcase(os.path.abspath(f)) for f in config.get_option("secrets.files")]
    real = os.path.normcase(str(PROJECT_ROOT / ".streamlit" / "secrets.toml"))
    assert real not in files and len(files) == 1
    assert "PA_DATABASE_URL" not in st.secrets and "GROQ_DEMO_API_KEY" not in st.secrets


def test_a_remote_database_is_refused_before_any_connection():
    psycopg = pytest.importorskip("psycopg")
    from conftest import NetworkBlocked

    for url in ("postgresql://u:p@ep-example-123.us-east-2.aws.neon.tech/db?sslmode=require",
                "postgresql://u:p@db.example.com:6432/db"):
        with pytest.raises(NetworkBlocked):
            psycopg.connect(url, connect_timeout=1)
    with pytest.raises(NetworkBlocked):
        psycopg.connect("dbname=x", host="db.example.com")


def test_the_staging_store_is_refused_too():
    pytest.importorskip("psycopg")
    from conftest import NetworkBlocked

    from personal_agent import db

    with pytest.raises((NetworkBlocked, db.DatabaseError)):
        db.Database.postgres("postgresql://u:p@ep-example-123.us-east-2.aws.neon.tech/db?sslmode=require").connect()


def test_settings_a_page_copies_into_the_environment_are_undone(request):
    os.environ["PA_STORAGE"] = "database"  # what DemoProfile.setup does with a secret
    request.addfinalizer(lambda: None)


def test_the_previous_tests_page_settings_did_not_leak():
    assert os.environ.get("PA_STORAGE") != "database"
