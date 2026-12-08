"""
Integration tests for STARROCKS_AUTH_MODE=impersonate against a real StarRocks.

Skipped unless STARROCKS_IMPERSONATION_IT=1. They connect as root to create a database, two
tables and three users, then drop them all again:

- mcp_it_service: the service account the MCP server signs in as. It holds IMPERSONATE on
  mcp_it_alice only, and SELECT on mcp_it_sales.salaries, which alice must NOT gain from it.
- mcp_it_alice: SELECT on mcp_it_sales.orders only.
- mcp_it_bob: no grants, and the service account may not impersonate him.

The MCP access token is patched in, as in tests/test_impersonation.py; the StarRocks side is real.

Quick start with open-source StarRocks in Docker:

    docker run -d --name sr-mcp-it -p 9030:9030 -p 8030:8030 -p 8040:8040 \\
        starrocks/allin1-ubuntu:3.5-latest
    # wait until: docker exec sr-mcp-it mysql -P9030 -h127.0.0.1 -uroot -e 'SHOW BACKENDS\\G' | grep 'Alive: true'
    STARROCKS_IMPERSONATION_IT=1 pytest tests/test_impersonation_integration.py -v

Settings: STARROCKS_HOST (default 127.0.0.1), STARROCKS_PORT (default 9030),
STARROCKS_IT_ROOT_USER (default root), STARROCKS_IT_ROOT_PASSWORD (default empty).
"""

import contextlib
import os
from types import SimpleNamespace
from unittest.mock import patch

import mysql.connector
import pytest

from src.mcp_server_starrocks.db_client import DBClient

pytestmark = pytest.mark.skipif(
    os.getenv("STARROCKS_IMPERSONATION_IT") != "1",
    reason="set STARROCKS_IMPERSONATION_IT=1 and run a StarRocks FE on STARROCKS_HOST:STARROCKS_PORT",
)

HOST = os.getenv("STARROCKS_HOST", "127.0.0.1")
PORT = int(os.getenv("STARROCKS_PORT", "9030"))
DB = "mcp_it_sales"
SERVICE, SERVICE_PW = "mcp_it_service", "Svc_pw_1"
USERS = (SERVICE, "mcp_it_alice", "mcp_it_bob")

SETUP = [
    f"CREATE DATABASE {DB}",
    f"CREATE TABLE {DB}.orders (id INT) DUPLICATE KEY(id) DISTRIBUTED BY HASH(id) BUCKETS 1 "
    "PROPERTIES ('replication_num' = '1')",
    f"CREATE TABLE {DB}.salaries (id INT, amount INT) DUPLICATE KEY(id) DISTRIBUTED BY HASH(id) BUCKETS 1 "
    "PROPERTIES ('replication_num' = '1')",
    f"INSERT INTO {DB}.orders VALUES (1), (2)",
    f"INSERT INTO {DB}.salaries VALUES (1, 100)",
    f"CREATE USER '{SERVICE}'@'%' IDENTIFIED BY '{SERVICE_PW}'",
    "CREATE USER 'mcp_it_alice'@'%' IDENTIFIED BY 'Alice_pw_1'",
    "CREATE USER 'mcp_it_bob'@'%' IDENTIFIED BY 'Bob_pw_1'",
    f"GRANT IMPERSONATE ON USER 'mcp_it_alice'@'%' TO USER '{SERVICE}'@'%'",
    f"GRANT SELECT ON TABLE {DB}.orders TO USER 'mcp_it_alice'@'%'",
    f"GRANT SELECT ON TABLE {DB}.salaries TO USER '{SERVICE}'@'%'",
]


def _root():
    return mysql.connector.connect(
        host=HOST, port=PORT, autocommit=True,
        user=os.getenv("STARROCKS_IT_ROOT_USER", "root"),
        password=os.getenv("STARROCKS_IT_ROOT_PASSWORD", ""),
    )


def _cleanup(cursor):
    for user in USERS:
        cursor.execute(f"DROP USER IF EXISTS '{user}'@'%'")
    cursor.execute(f"DROP DATABASE IF EXISTS {DB} FORCE")


@pytest.fixture(scope="module", autouse=True)
def cluster_objects():
    conn = _root()
    cursor = conn.cursor()
    _cleanup(cursor)
    for statement in SETUP:
        cursor.execute(statement)
    yield
    _cleanup(cursor)
    cursor.close()
    conn.close()


ENV = {
    "STARROCKS_HOST": HOST, "STARROCKS_PORT": str(PORT),
    "STARROCKS_USER": SERVICE, "STARROCKS_PASSWORD": SERVICE_PW,
}


@contextlib.contextmanager
def env(**overrides):
    keys = set(ENV) | set(overrides) | {"STARROCKS_AUTH_MODE", "STARROCKS_URL", "STARROCKS_DB"}
    saved = {k: os.environ.pop(k, None) for k in keys}
    try:
        os.environ.update(ENV)
        os.environ.update(overrides)
        yield
    finally:
        for k in keys:
            os.environ.pop(k, None)
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


@pytest.fixture
def client():
    with env(STARROCKS_AUTH_MODE="impersonate"):
        db_client = DBClient()
    yield db_client
    db_client.close()


@contextlib.contextmanager
def as_caller(user):
    tok = SimpleNamespace(claims={"preferred_username": user}, subject=user)
    with patch("fastmcp.server.dependencies.get_access_token", return_value=tok):
        yield


def test_service_account_can_read_salaries():
    """Sanity check: the service account has the privilege that alice must not inherit."""
    with env(STARROCKS_AUTH_MODE="password"):
        db_client = DBClient()
    try:
        result = db_client.execute(f"SELECT amount FROM {DB}.salaries")
        assert result.success, result.error_message
        assert result.rows == [(100,)]
    finally:
        db_client.close()


def test_runs_as_caller(client):
    with as_caller("mcp_it_alice"):
        result = client.execute("SELECT current_user()")
    assert result.success, result.error_message
    assert "mcp_it_alice" in str(result.rows[0][0])


def test_caller_privileges_apply(client):
    with as_caller("mcp_it_alice"):
        result = client.execute(f"SELECT COUNT(*) FROM {DB}.orders")
    assert result.success, result.error_message
    assert result.rows == [(2,)]


def test_service_account_privileges_do_not_leak(client):
    with as_caller("mcp_it_alice"):
        result = client.execute(f"SELECT amount FROM {DB}.salaries")
    assert not result.success
    assert "denied" in result.error_message.lower() or "privilege" in result.error_message.lower()


def test_user_without_impersonate_grant_is_refused(client):
    with as_caller("mcp_it_bob"):
        result = client.execute("SELECT current_user()")
    assert not result.success
    assert "mcp_it_bob" in result.error_message


def test_explicit_db(client):
    with as_caller("mcp_it_alice"):
        result = client.execute("SELECT COUNT(*) FROM orders", db=DB)
    assert result.success, result.error_message
    assert result.rows == [(2,)]


def test_connection_is_reused(client):
    with as_caller("mcp_it_alice"):
        assert client.execute("SELECT 1").success
        assert client.execute("SELECT 2").success
    assert len(client._impersonation._sessions) == 1


def test_resources_and_overview_paths_run_as_caller(client):
    """SHOW statements used by resources and db_summary also see only the caller's objects."""
    with as_caller("mcp_it_alice"):
        result = client.execute(f"SHOW TABLES FROM {DB}")
    assert result.success, result.error_message
    tables = {row[0] for row in result.rows}
    assert "orders" in tables
    assert "salaries" not in tables


def test_database_of_previous_call_does_not_carry_over(client):
    """An unqualified name must not resolve against the database an earlier call selected."""
    with as_caller("mcp_it_alice"):
        assert client.execute("SELECT COUNT(*) FROM orders", db=DB).success
        result = client.execute("SELECT COUNT(*) FROM orders")
    assert not result.success
