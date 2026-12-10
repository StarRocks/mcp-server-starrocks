"""
Unit tests for the impersonation mode (STARROCKS_AUTH_MODE=impersonate).

These tests do NOT require a running StarRocks cluster or identity provider: the StarRocks
connection is replaced with a fake that records statements and the user it runs as, and the
FastMCP access token is patched in.

Run with: pytest tests/test_impersonation.py -v
"""

import asyncio
import contextlib
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.mcp_server_starrocks import impersonation
from src.mcp_server_starrocks.impersonation import (
    CallerMapping,
    ImpersonationError,
    execute_as_statement,
)
from src.mcp_server_starrocks.db_client import DBClient

ENV_KEYS = [
    "STARROCKS_AUTH_MODE", "STARROCKS_IMPERSONATE_CLAIM", "STARROCKS_IMPERSONATE_STRIP_DOMAIN",
    "STARROCKS_IMPERSONATE_USER_PATTERN", "STARROCKS_IMPERSONATE_EXTERNAL",
    "STARROCKS_IMPERSONATE_IDLE_TIMEOUT", "STARROCKS_IMPERSONATE_ALLOWED_DOMAINS", "STARROCKS_USER", "STARROCKS_PASSWORD", "STARROCKS_URL",
    "STARROCKS_DB", "STARROCKS_FE_ARROW_FLIGHT_SQL_PORT", "STARROCKS_DUMMY_TEST",
]


@contextlib.contextmanager
def impersonate_env(**overrides):
    """Clear the env vars this mode reads, apply only the given overrides, then restore."""
    saved = {k: os.environ.pop(k, None) for k in ENV_KEYS}
    try:
        os.environ["STARROCKS_AUTH_MODE"] = "impersonate"
        os.environ["STARROCKS_USER"] = "mcp_service"
        os.environ["STARROCKS_PASSWORD"] = "secret"
        for key, value in overrides.items():
            os.environ[key] = value
        yield
    finally:
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        for key, value in saved.items():
            if value is not None:
                os.environ[key] = value


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.description = None
        self.rowcount = 0

    def execute(self, statement, params=None):
        self.conn.statements.append(statement)
        upper = statement.upper()
        if upper.startswith("EXECUTE AS"):
            if self.conn.refuse_execute_as:
                from mysql.connector import errors
                raise errors.DatabaseError(msg="Access denied; you need the IMPERSONATE privilege",
                                           errno=1227)
            self.conn.current_user = statement.split("'")[1]
        elif upper.startswith("USE") and self.conn.fail_use:
            from mysql.connector import errors
            raise errors.ProgrammingError(msg="Access denied", errno=1044)
        elif upper.startswith("SELECT"):
            self.description = [("current_user()",)]

    def fetchall(self):
        if "COUNT(" in self.conn.statements[-1].upper():
            return [(0,)]
        return [(self.conn.current_user,)]

    def nextset(self):
        return None

    def close(self):
        pass


class FakeConnection:
    refuse_execute_as = False

    def __init__(self, **params):
        self.params = params
        self.current_user = params.get("user")
        self.statements = []
        self.connected = True
        self.fail_use = False

    def cursor(self):
        return FakeCursor(self)

    def is_connected(self):
        return self.connected

    def close(self):
        self.connected = False


@pytest.fixture
def connections():
    """Patch mysql.connector.connect in the impersonation module; collect what it opens."""
    opened = []

    def connect(**params):
        conn = FakeConnection(**params)
        opened.append(conn)
        return conn

    with patch.object(impersonation.mysql.connector, "connect", side_effect=connect):
        yield opened


def token(**claims):
    return SimpleNamespace(claims=claims, subject=claims.get("sub"))


@contextlib.contextmanager
def caller(tok, client="client-1"):
    """Serve the call as an MCP request from ``client`` carrying access token ``tok``."""
    with patch("fastmcp.server.dependencies.get_access_token", return_value=tok), \
            patch.object(impersonation, "current_mcp_session_key", return_value=client):
        yield


# --- mapping a token to a StarRocks user -------------------------------------------------

class TestCallerMapping:
    def test_uses_preferred_username(self):
        assert CallerMapping().user_from_claims({"preferred_username": "alice"}, "00u1") == "alice"

    def test_falls_back_to_subject(self):
        assert CallerMapping().user_from_claims({}, "alice") == "alice"

    def test_configurable_claim(self):
        mapping = CallerMapping(claim="upn")
        assert mapping.user_from_claims({"upn": "bob", "preferred_username": "x"}, None) == "bob"

    def test_strip_domain(self):
        mapping = CallerMapping(strip_domain=True)
        assert mapping.user_from_claims({"preferred_username": "alice@example.com"}, None) == "alice"

    def test_email_rejected_without_strip_domain(self):
        with pytest.raises(ImpersonationError):
            CallerMapping().user_from_claims({"preferred_username": "alice@example.com"}, None)

    def test_configured_claim_does_not_fall_back_to_subject(self):
        mapping = CallerMapping(claim="email", subject_fallback=False)
        with pytest.raises(ImpersonationError, match="no 'email' claim"):
            mapping.user_from_claims({"sub": "alice"}, "alice")

    def test_allowed_domains_accepts_listed_domain(self):
        mapping = CallerMapping(strip_domain=True, allowed_domains=frozenset({"example.com"}))
        assert mapping.user_from_claims({"preferred_username": "alice@Example.COM"}, None) == "alice"

    @pytest.mark.parametrize("value", [
        "alice@evil.example", "alice@sub.example.com", "alice", "@example.com",
        "alice@evil.example@example.com",
    ])
    def test_allowed_domains_refuses_others(self, value):
        mapping = CallerMapping(strip_domain=True, allowed_domains=frozenset({"example.com"}))
        with pytest.raises(ImpersonationError, match="ALLOWED_DOMAINS"):
            mapping.user_from_claims({"preferred_username": value}, None)

    def test_allowed_domains_applies_to_subject_fallback(self):
        mapping = CallerMapping(allowed_domains=frozenset({"example.com"}))
        with pytest.raises(ImpersonationError, match="ALLOWED_DOMAINS"):
            mapping.user_from_claims({}, "00u1abc")

    def test_missing_claim(self):
        with pytest.raises(ImpersonationError, match="no 'preferred_username' claim"):
            CallerMapping().user_from_claims({}, None)

    @pytest.mark.parametrize("name", [
        "a'b", "a\"b", "a`b", "a\\b", "a;b", "a b", "a\nb", "", "alice' WITH NO REVERT; DROP DATABASE x; --",
    ])
    def test_rejects_unsafe_names(self, name):
        with pytest.raises(ImpersonationError):
            CallerMapping().validate(name)

    def test_custom_pattern_cannot_allow_quotes(self):
        mapping = CallerMapping(user_pattern=r".+")
        assert mapping.validate("alice@example.com") == "alice@example.com"
        with pytest.raises(ImpersonationError):
            mapping.validate("a'b")


def test_execute_as_statement_forms():
    assert execute_as_statement("alice", external=False) == "EXECUTE AS 'alice' WITH NO REVERT"
    assert execute_as_statement("alice", external=True) == "EXECUTE AS EXTERNAL USER 'alice' WITH NO REVERT"


# --- configuration ---------------------------------------------------------------------------

def test_rejects_unknown_auth_mode():
    with impersonate_env(STARROCKS_AUTH_MODE="bogus"):
        with pytest.raises(ValueError, match="'password', 'oauth2' or 'impersonate'"):
            DBClient()


def test_rejects_arrow_flight():
    with impersonate_env(STARROCKS_FE_ARROW_FLIGHT_SQL_PORT="9408"):
        with pytest.raises(ValueError, match="Arrow Flight SQL"):
            DBClient()


def test_flags():
    with impersonate_env():
        client = DBClient()
    assert client.impersonation_enabled and client.per_user_enabled and not client.oauth2_enabled
    with impersonate_env(STARROCKS_AUTH_MODE="password"):
        client = DBClient()
    assert not client.impersonation_enabled and not client.per_user_enabled


def test_claim_from_env_disables_subject_fallback():
    with impersonate_env(STARROCKS_IMPERSONATE_CLAIM="email"):
        mapping = DBClient()._caller_mapping
    assert mapping.claim == "email" and not mapping.subject_fallback
    with impersonate_env():
        mapping = DBClient()._caller_mapping
    assert mapping.claim == "preferred_username" and mapping.subject_fallback


def test_allowed_domains_from_env():
    with impersonate_env(STARROCKS_IMPERSONATE_ALLOWED_DOMAINS=" Example.com, @corp.example ,"):
        mapping = DBClient()._caller_mapping
    assert mapping.allowed_domains == frozenset({"example.com", "corp.example"})
    with impersonate_env():
        assert DBClient()._caller_mapping.allowed_domains == frozenset()


# --- executing as the caller -----------------------------------------------------------------

def test_runs_as_caller(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        result = client.execute("SELECT current_user()")
    assert result.success, result.error_message
    assert result.rows == [("alice",)]
    conn = connections[0]
    assert conn.params["user"] == "mcp_service"
    assert "pool_name" not in conn.params
    assert conn.statements == ["EXECUTE AS 'alice' WITH NO REVERT", "SELECT current_user()"]


def test_external_user_form(connections):
    with impersonate_env(STARROCKS_IMPERSONATE_EXTERNAL="true"):
        client = DBClient()
    with caller(token(preferred_username="alice")):
        assert client.execute("SELECT 1").success
    assert connections[0].statements[0] == "EXECUTE AS EXTERNAL USER 'alice' WITH NO REVERT"


def test_no_token_is_refused_not_run_as_service_account(connections):
    with impersonate_env():
        client = DBClient()
    with caller(None):
        result = client.execute("SELECT 1")
    assert not result.success
    assert "no access token" in result.error_message
    assert connections == []


def test_invalid_user_never_reaches_starrocks(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="x' WITH NO REVERT; --")):
        result = client.execute("SELECT 1")
    assert not result.success
    assert connections == []


def test_connection_reused_per_client_and_user(connections):
    with impersonate_env():
        client = DBClient()
    alice = token(preferred_username="alice")
    with caller(alice, client="c1"):
        client.execute("SELECT 1")
        client.execute("SELECT 2")
    with caller(alice, client="c2"):
        client.execute("SELECT 3")
    with caller(token(preferred_username="bob"), client="c1"):
        client.execute("SELECT 4")
    assert len(connections) == 3
    assert connections[0].statements == ["EXECUTE AS 'alice' WITH NO REVERT", "SELECT 1", "SELECT 2"]
    assert connections[2].current_user == "bob"


def test_closed_connection_is_replaced(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1")
        connections[0].connected = False
        assert client.execute("SELECT 2").success
    assert len(connections) == 2
    assert connections[1].statements == ["EXECUTE AS 'alice' WITH NO REVERT", "SELECT 2"]


def test_idle_connection_is_closed(connections):
    with impersonate_env(STARROCKS_IMPERSONATE_IDLE_TIMEOUT="60"):
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1")
    first = connections[0]
    with patch.object(impersonation.time, "time", return_value=time.time() + 120):
        client._impersonation.evict_idle()
    assert not first.connected


def test_close_closes_all(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1")
    client.close()
    assert not connections[0].connected


# --- database selection ----------------------------------------------------------------------

def test_global_default_db_is_not_used(connections):
    with impersonate_env(STARROCKS_DB="service_db"):
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1")
    assert not any(s.startswith("USE") for s in connections[0].statements)


def test_explicit_and_session_db(connections):
    with impersonate_env(STARROCKS_DB="service_db"):
        client = DBClient()
    client.set_session_default_db("s1", "sales")
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1", session_id="s1")
        client.execute("SELECT 2", db="hr", session_id="s1")
    assert connections[0].statements[1:] == ["USE `sales`", "SELECT 1", "USE `hr`", "SELECT 2"]


def test_invalid_db_is_rejected(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        result = client.execute("SELECT 1", db="x`; DROP DATABASE y; --")
    assert not result.success
    assert "Invalid database name" in result.error_message
    assert connections == []


def test_use_failure_is_reported(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1")
        connections[0].fail_use = True
        result = client.execute("SELECT 1", db="secret")
    assert not result.success
    assert "Error switching to database 'secret'" in result.error_message


def test_perf_analysis_runs_as_caller(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")), \
            patch.object(DBClient, "_collect_perf_analysis_input_locked",
                         side_effect=lambda q, db, conn: {"user": conn.current_user}) as collect:
        assert client.collect_perf_analysis_input("SELECT 1") == {"user": "alice"}
    collect.assert_called_once()


# --- server integration ----------------------------------------------------------------------

@pytest.fixture
def server_with_impersonation(connections):
    from src.mcp_server_starrocks import server
    with impersonate_env():
        client = DBClient()
    with patch.object(server, "db_client", client):
        yield server


def test_table_overview_cache_is_not_written(server_with_impersonation):
    server = server_with_impersonation
    server.global_table_overview_cache.clear()
    with caller(token(preferred_username="alice")):
        server._get_table_details("sales", "orders")
    assert server.global_table_overview_cache == {}


def test_server_refuses_stdio(server_with_impersonation):
    server = server_with_impersonation
    with patch.object(sys, "argv", ["mcp-server-starrocks", "--mode", "stdio"]):
        with pytest.raises(SystemExit, match="cannot be used with stdio"):
            asyncio.run(server.main())


def test_server_refuses_http_without_auth(server_with_impersonation):
    server = server_with_impersonation
    with patch.object(sys, "argv", ["mcp-server-starrocks", "--mode", "streamable-http"]), \
            patch.object(server.mcp, "auth", None):
        with pytest.raises(SystemExit, match="needs MCP HTTP authentication"):
            asyncio.run(server.main())


# --- impersonation with MCP auth from the environment (FASTMCP_SERVER_AUTH, #64) -------------

@pytest.fixture
def http_app_with_env_auth(server_with_impersonation, monkeypatch):
    """Start main() over streamable-http with JWT auth from the environment; return (app, keys).

    On FastMCP 3 and later, the provider is only assigned to mcp.auth inside main(), after the
    impersonation startup check, so this is the path that check must accept.
    """
    from fastmcp.server.auth.providers.jwt import RSAKeyPair

    server = server_with_impersonation
    keys = RSAKeyPair.generate()
    monkeypatch.setenv("FASTMCP_SERVER_AUTH", "fastmcp.server.auth.providers.jwt.JWTVerifier")
    monkeypatch.setenv("FASTMCP_SERVER_AUTH_JWT_PUBLIC_KEY", keys.public_key)
    monkeypatch.setenv("FASTMCP_SERVER_AUTH_JWT_ISSUER", "https://idp.example.com")
    monkeypatch.setenv("FASTMCP_SERVER_AUTH_JWT_AUDIENCE", "starrocks-mcp")
    monkeypatch.setattr(sys, "argv", ["mcp-server-starrocks", "--mode", "streamable-http"])
    monkeypatch.setattr(server.mcp, "auth", None)
    monkeypatch.setattr(server, "start_connection_health_checker", lambda: None)
    monkeypatch.setattr(server, "stop_connection_health_checker", lambda: None)
    monkeypatch.setattr(server, "close_db_connections", lambda: None)

    app = None

    async def build_app(*, transport, middleware, **kwargs):
        nonlocal app
        app = server.mcp.http_app(transport=transport, middleware=middleware, json_response=True)

    monkeypatch.setattr(server.mcp, "run_async", build_app)
    asyncio.run(server.main())
    return app, keys


def _mcp_call(client, headers, method, params, request_id):
    response = client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
    return response


def test_starts_with_env_auth_and_runs_as_token_user(http_app_with_env_auth, connections):
    from starlette.testclient import TestClient

    app, keys = http_app_with_env_auth
    bearer = keys.create_token(
        subject="00u1abc", issuer="https://idp.example.com", audience="starrocks-mcp",
        additional_claims={"preferred_username": "alice"})
    headers = {"Accept": "application/json, text/event-stream"}

    with TestClient(app) as client:
        unauthenticated = _mcp_call(client, headers, "tools/list", {}, 1)
        assert unauthenticated.status_code == 401

        headers["Authorization"] = f"Bearer {bearer}"
        init = _mcp_call(client, headers, "initialize", {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"}}, 2)
        assert init.status_code == 200
        headers["Mcp-Session-Id"] = init.headers["Mcp-Session-Id"]
        client.post("/mcp", headers=headers,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        result = _mcp_call(client, headers, "tools/call", {
            "name": "read_query", "arguments": {"query": "SELECT current_user()"}}, 3)

    assert result.status_code == 200, result.text
    assert "alice" in result.text
    assert any(s == "EXECUTE AS 'alice' WITH NO REVERT" for c in connections for s in c.statements)


def test_one_liveness_check_per_call(connections):
    """A new connection is used without a PING; an existing one gets exactly one per call."""
    with impersonate_env():
        client = DBClient()
    pings = []
    original = FakeConnection.is_connected

    def counting(self):
        pings.append(self)
        return original(self)

    with patch.object(FakeConnection, "is_connected", counting), \
            caller(token(preferred_username="alice")):
        assert client.execute("SELECT 1").success
        assert pings == []
        assert client.execute("SELECT 2").success
        assert len(pings) == 1


def test_evicted_session_is_not_used(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1")
        client._impersonation.close_all()
        assert client.execute("SELECT 2").success
    assert len(connections) == 2 and connections[1].statements[-1] == "SELECT 2"


def test_startup_logs_caller_mapping():
    from loguru import logger
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="INFO")
    try:
        with impersonate_env(STARROCKS_IMPERSONATE_CLAIM="email",
                             STARROCKS_IMPERSONATE_ALLOWED_DOMAINS="example.com",
                             STARROCKS_IMPERSONATE_STRIP_DOMAIN="true"):
            DBClient()
    finally:
        logger.remove(sink)
    line = next(m for m in messages if "STARROCKS_AUTH_MODE=impersonate" in m)
    assert "'email'" in line and "no fallback to sub" in line
    assert "strip_domain=True" in line and "['example.com']" in line and "external=False" in line


# --- database state between calls ------------------------------------------------------------

def test_database_of_previous_call_does_not_carry_over(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1", db="sales")
        client.execute("SELECT 2")
    assert len(connections) == 2 and not connections[0].connected
    assert connections[1].statements == ["EXECUTE AS 'alice' WITH NO REVERT", "SELECT 2"]


def test_same_database_is_not_selected_again(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("SELECT 1", db="sales")
        client.execute("SELECT 2", db="sales")
    assert connections[0].statements[1:] == ["USE `sales`", "SELECT 1", "SELECT 2"]


def test_statement_with_use_makes_database_unknown(connections):
    with impersonate_env():
        client = DBClient()
    with caller(token(preferred_username="alice")):
        client.execute("USE hr", db="sales")
        client.execute("SELECT 1", db="sales")
        client.execute("USE hr")
        client.execute("SELECT 2")
    assert connections[0].statements[1:] == ["USE `sales`", "USE hr", "USE `sales`", "SELECT 1"]
    assert connections[1].statements[1:] == ["USE hr"]
    assert connections[2].statements[1:] == ["SELECT 2"]


# --- errors ----------------------------------------------------------------------------------

def test_refused_execute_as_is_reported_with_code(connections):
    with impersonate_env():
        client = DBClient()
    with patch.object(FakeConnection, "refuse_execute_as", True), \
            caller(token(preferred_username="alice")):
        result = client.execute("SELECT 1")
    assert not result.success
    assert "refused EXECUTE AS for user 'alice' (error 1227:" in result.error_message
    assert not connections[0].connected


def test_connection_failure_is_reported_with_code():
    from mysql.connector import errors
    with impersonate_env():
        client = DBClient()
    failure = errors.InterfaceError(msg="Can't connect to MySQL server", errno=2003)
    with patch.object(impersonation.mysql.connector, "connect", side_effect=failure), \
            caller(token(preferred_username="alice")):
        result = client.execute("SELECT 1")
    assert not result.success
    assert "Could not connect to StarRocks to run as user 'alice' (error 2003:" in result.error_message
