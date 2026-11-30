"""
Unit tests for the OAuth2 login mode (STARROCKS_AUTH_MODE=oauth2).

These tests do NOT require a running StarRocks cluster or identity provider: the
StarRocks connection is replaced with a fake that refuses statements with error 5207
until it is told the browser sign-in happened.

Run with: pytest tests/test_oauth2_session.py -v
"""

import os
import time
import threading
import contextlib
import pytest
from unittest.mock import patch

from mysql.connector import errors as mysql_errors

from src.mcp_server_starrocks import oauth2_session
from src.mcp_server_starrocks.oauth2_session import (
    OAuth2GatedConnection,
    OAuth2SessionManager,
    extract_login_url,
)
from src.mcp_server_starrocks.db_client import DBClient

LOGIN_URL = ("https://idp.example.com/oauth2/authorize?response_type=code&client_id=abc"
             "&redirect_uri=https%3A%2F%2Ffe.example.com%2Fapi%2Foauth2&state=42&scope=openid")
GATE_MSG = f"Access denied; Need to access the URL [{LOGIN_URL}] to complete the OAuth2 authentication operation"

ENV_KEYS = [
    "STARROCKS_AUTH_MODE", "STARROCKS_OAUTH2_SESSION_SCOPE", "STARROCKS_OAUTH2_IDLE_TIMEOUT",
    "STARROCKS_USER", "STARROCKS_URL", "STARROCKS_FE_ARROW_FLIGHT_SQL_PORT", "STARROCKS_DUMMY_TEST",
]


@contextlib.contextmanager
def oauth2_env(**overrides):
    """Clear the env vars this mode reads, apply only the given overrides, then restore."""
    saved = {k: os.environ.pop(k, None) for k in ENV_KEYS}
    try:
        for key, value in overrides.items():
            os.environ[key] = value
        yield
    finally:
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        for key, value in saved.items():
            if value is not None:
                os.environ[key] = value


def gate_error():
    return mysql_errors.ProgrammingError(msg=GATE_MSG, errno=5207, sqlstate="42000")


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.description = None
        self.rowcount = 0

    def execute(self, statement, params=None):
        if not self.conn.signed_in:
            raise gate_error()
        self.conn.statements.append(statement)
        if statement.lower().startswith("select"):
            self.description = [("current_user()",)]

    def fetchall(self):
        return [(f"'{self.conn.user}'@'%'",)]

    def nextset(self):
        return None

    def close(self):
        pass


class FakeConnection:
    """Stands in for OAuth2GatedConnection: gated until ``signed_in`` is set."""

    def __init__(self, user):
        self.user = user
        self.signed_in = False
        self.login_url = LOGIN_URL
        self.statements = []
        self.closed = False

    def finish_login(self):
        if self.signed_in:
            self.login_url = None
        return self.signed_in

    def cursor(self):
        return FakeCursor(self)

    def is_connected(self):
        return not self.closed

    def close(self):
        self.closed = True


class TestExtractLoginUrl:
    def test_from_error(self):
        assert extract_login_url(gate_error()) == LOGIN_URL

    def test_from_error_message_text(self):
        assert extract_login_url(f"Error executing statement 'select 1': 5207 (42000): {GATE_MSG}") == LOGIN_URL

    def test_other_errors_are_not_login_requests(self):
        other = mysql_errors.ProgrammingError(msg="Access denied for user", errno=1045)
        assert extract_login_url(other) is None
        assert extract_login_url("1045 (28000): Access denied") is None
        assert extract_login_url(None) is None


class TestOAuth2GatedConnection:
    def _bare(self):
        return OAuth2GatedConnection.__new__(OAuth2GatedConnection)

    def test_gate_on_first_statement_is_kept_not_raised(self):
        conn = self._bare()
        with patch("mysql.connector.connection.MySQLConnection._post_connection", side_effect=gate_error()):
            conn._post_connection()
        assert conn.login_url == LOGIN_URL

    def test_other_errors_still_fail_the_connect(self):
        conn = self._bare()
        other = mysql_errors.ProgrammingError(msg="boom", errno=1105)
        with patch("mysql.connector.connection.MySQLConnection._post_connection", side_effect=other):
            with pytest.raises(mysql_errors.ProgrammingError):
                conn._post_connection()

    def test_finish_login_until_signed_in(self):
        conn = self._bare()
        conn.login_url = LOGIN_URL
        with patch("mysql.connector.connection.MySQLConnection._post_connection", side_effect=gate_error()):
            assert conn.finish_login() is False
        assert conn.login_url == LOGIN_URL
        with patch("mysql.connector.connection.MySQLConnection._post_connection") as post:
            assert conn.finish_login() is True
            assert conn.finish_login() is True
        assert conn.login_url is None
        post.assert_called_once()


class TestOAuth2SessionManager:
    def _manager(self, idle_timeout=3600):
        manager = OAuth2SessionManager(connect_params={}, idle_timeout=idle_timeout)
        manager._connect = FakeConnection
        return manager

    def test_sessions_are_isolated(self):
        manager = self._manager()
        a = manager.start("a", "alice")
        b = manager.start("b", "bob")
        assert manager.get("a") is a and manager.get("b") is b
        assert a.conn is not b.conn

    def test_start_again_replaces_and_closes_previous(self):
        manager = self._manager()
        first = manager.start("a", "alice")
        second = manager.start("a", "bob")
        assert first.conn.closed and not second.conn.closed
        assert manager.get("a").user == "bob"

    def test_end_closes(self):
        manager = self._manager()
        session = manager.start("a", "alice")
        assert manager.end("a") is session
        assert session.conn.closed
        assert manager.get("a") is None
        assert manager.end("a") is None

    def test_idle_sessions_are_evicted(self):
        manager = self._manager(idle_timeout=60)
        session = manager.start("a", "alice")
        session.last_used -= 120
        manager.evict_idle()
        assert manager.get("a") is None
        assert session.conn.closed


class TestDBClientOAuth2Mode:
    def _client(self, **env):
        with oauth2_env(STARROCKS_AUTH_MODE="oauth2", **env):
            client = DBClient()
        client._oauth2._connect = FakeConnection
        return client

    @pytest.fixture(autouse=True)
    def no_mcp_request(self):
        # Outside an MCP request: the login is keyed by the session id passed in.
        with patch.object(oauth2_session, "current_mcp_session_key", return_value=None), \
                patch("src.mcp_server_starrocks.db_client.current_mcp_session_key", return_value=None):
            yield

    def test_password_mode_is_the_default(self):
        with oauth2_env():
            assert DBClient().oauth2_enabled is False

    def test_invalid_settings_are_rejected(self):
        with oauth2_env(STARROCKS_AUTH_MODE="kerberos"):
            with pytest.raises(ValueError):
                DBClient()
        with oauth2_env(STARROCKS_AUTH_MODE="oauth2", STARROCKS_OAUTH2_SESSION_SCOPE="global"):
            with pytest.raises(ValueError):
                DBClient()
        with oauth2_env(STARROCKS_AUTH_MODE="oauth2", STARROCKS_FE_ARROW_FLIGHT_SQL_PORT="9408"):
            with pytest.raises(ValueError):
                DBClient()

    def test_not_signed_in(self):
        result = self._client().execute("select 1", session_id="s1")
        assert not result.success
        assert "oauth2_login" in result.error_message

    def test_login_flow(self):
        client = self._client()
        message = client.oauth2_login("alice", "s1")
        assert LOGIN_URL in message

        gated = client.execute("select current_user()", session_id="s1")
        assert not gated.success and LOGIN_URL in gated.error_message

        client._oauth2.get("s1").conn.signed_in = True  # the browser sign-in
        result = client.execute("select current_user()", session_id="s1")
        assert result.success
        assert result.rows == [("'alice'@'%'",)]

    def test_each_session_uses_its_own_login(self):
        client = self._client()
        client.oauth2_login("alice", "s1")
        client.oauth2_login("bob", "s2")
        for key in ("s1", "s2"):
            client._oauth2.get(key).conn.signed_in = True
        assert client.execute("select current_user()", session_id="s1").rows == [("'alice'@'%'",)]
        assert client.execute("select current_user()", session_id="s2").rows == [("'bob'@'%'",)]
        assert not client.execute("select 1", session_id="s3").success

    def test_server_scope_shares_one_login(self):
        client = self._client(STARROCKS_OAUTH2_SESSION_SCOPE="server")
        client.oauth2_login("alice", "s1")
        client._oauth2.get("server").conn.signed_in = True
        assert client.execute("select current_user()", session_id="s2").rows == [("'alice'@'%'",)]

    def test_default_user_starts_login_on_first_call(self):
        client = self._client(STARROCKS_USER="alice")
        result = client.execute("select 1", session_id="s1")
        assert not result.success and LOGIN_URL in result.error_message
        assert client._oauth2.get("s1").user == "alice"

    def test_default_user_connect_failure_is_reported(self):
        client = self._client(STARROCKS_USER="alice")
        client._oauth2._connect = lambda user: (_ for _ in ()).throw(
            mysql_errors.InterfaceError(msg="Can't connect to MySQL server", errno=2003))
        result = client.execute("select 1", session_id="s1")
        assert not result.success and "Can't connect" in result.error_message

    def test_login_without_user(self):
        assert client_message_has(self._client().oauth2_login(None, "s1"), "STARROCKS_USER")

    def test_uses_target_db_on_session_connection(self):
        client = self._client()
        client.oauth2_login("alice", "s1")
        conn = client._oauth2.get("s1").conn
        conn.signed_in = True
        assert client.execute("select 1", db="sales", session_id="s1").success
        assert conn.statements == ["USE `sales`", "select 1"]
        assert not conn.closed  # the session keeps its connection

    def test_logout(self):
        client = self._client()
        client.oauth2_login("alice", "s1")
        conn = client._oauth2.get("s1").conn
        assert "alice" in client.oauth2_logout("s1")
        assert conn.closed
        assert "No StarRocks login" in client.oauth2_logout("s1")

    def test_stateless_client_without_scope_is_refused(self):
        client = self._client()
        with patch("src.mcp_server_starrocks.db_client.current_mcp_session_key",
                   side_effect=oauth2_session.NoStableMCPSession("stateless")):
            assert client.oauth2_login("alice", "s1").startswith("Error: stateless")
            result = client.execute("select 1", session_id="s1")
        assert not result.success and "stateless" in result.error_message


def client_message_has(message, text):
    return message.startswith("Error") and text in message


class TestConnectionNotClosedUnderStatement:
    """Review point 2: a connection is only closed when no statement is running on it."""

    def _manager(self, idle_timeout=60):
        manager = OAuth2SessionManager(connect_params={}, idle_timeout=idle_timeout)
        manager._connect = FakeConnection
        return manager

    def test_eviction_skips_a_session_running_a_statement(self):
        manager = self._manager()
        session = manager.start("a", "alice")
        session.last_used -= 120
        with session.lock:  # a long statement is running
            manager.evict_idle()
            assert manager.get("a") is session
            assert not session.conn.closed

    def test_eviction_rechecks_last_used_under_the_lock(self):
        manager = self._manager()
        session = manager.start("a", "alice")
        session.last_used -= 120
        real_acquire = session.lock.acquire

        def acquire_after_statement_finished(*args, **kwargs):
            got = real_acquire(*args, **kwargs)
            session.last_used = time.time()  # the statement ended just before eviction got the lock
            return got
        session.lock = type("L", (), {"acquire": staticmethod(acquire_after_statement_finished),
                                      "release": session.lock.release})()
        manager.evict_idle()
        assert not session.conn.closed

    def test_logout_waits_for_running_statement(self):
        manager = self._manager()
        session = manager.start("a", "alice")
        statement_running, closed = threading.Event(), threading.Event()

        def long_statement():
            with session.lock:
                statement_running.set()
                time.sleep(0.3)
                assert not session.conn.closed  # still open while the statement runs

        worker = threading.Thread(target=long_statement)
        worker.start()
        statement_running.wait()
        logout = threading.Thread(target=lambda: (manager.end("a"), closed.set()))
        logout.start()
        assert not closed.wait(0.1)
        worker.join()
        logout.join()
        assert session.conn.closed and closed.is_set()

    def test_new_login_waits_before_closing_the_previous_one(self):
        manager = self._manager()
        first = manager.start("a", "alice")
        with first.lock:
            replaced = threading.Thread(target=manager.start, args=("a", "bob"))
            replaced.start()
            time.sleep(0.1)
            assert not first.conn.closed
        replaced.join()
        assert first.conn.closed and manager.get("a").user == "bob"

    def test_last_used_is_refreshed_after_the_statement(self):
        with oauth2_env(STARROCKS_AUTH_MODE="oauth2"):
            client = DBClient()
        client._oauth2._connect = FakeConnection
        with patch("src.mcp_server_starrocks.db_client.current_mcp_session_key", return_value=None):
            client.oauth2_login("alice", "s1")
            session = client._oauth2.get("s1")
            session.conn.signed_in = True
            started = time.time() - 10  # used a while ago, but not yet idle
            session.last_used = started
            assert client.execute("select 1", session_id="s1").success
        assert session.last_used > started + 5

    def test_call_after_logout_reports_closed_login(self):
        with oauth2_env(STARROCKS_AUTH_MODE="oauth2"):
            client = DBClient()
        client._oauth2._connect = FakeConnection
        with patch("src.mcp_server_starrocks.db_client.current_mcp_session_key", return_value=None):
            client.oauth2_login("alice", "s1")
            session = client._oauth2.get("s1")
            session.conn.signed_in = True
            session.conn.closed = True  # closed by a logout while this call waited for the lock
            result = client.execute("select 1", session_id="s1")
        assert not result.success and "oauth2_login" in result.error_message
        assert client._oauth2.get("s1") is None


class TestShutdownAndReset:
    """Review point 3: logins close on shutdown, but not on another call's error recovery."""

    def _client(self):
        with oauth2_env(STARROCKS_AUTH_MODE="oauth2"):
            client = DBClient()
        client._oauth2._connect = FakeConnection
        return client

    def test_reset_connections_keeps_logins(self):
        client = self._client()
        with patch("src.mcp_server_starrocks.db_client.current_mcp_session_key", return_value=None):
            client.oauth2_login("alice", "s1")
            client.oauth2_login("bob", "s2")
        client.reset_connections()
        assert not client._oauth2.get("s1").conn.closed
        assert not client._oauth2.get("s2").conn.closed

    def test_close_ends_every_login(self):
        client = self._client()
        with patch("src.mcp_server_starrocks.db_client.current_mcp_session_key", return_value=None):
            client.oauth2_login("alice", "s1")
            client.oauth2_login("bob", "s2")
        conns = [client._oauth2.get(k).conn for k in ("s1", "s2")]
        client.close()
        assert all(c.closed for c in conns)
        assert client._oauth2.get("s1") is None and client._oauth2.get("s2") is None


class TestSummaryIsolation:
    """Review point 1: in oauth2 mode db_summary never reads another user's cached tables."""

    def test_each_call_uses_a_private_summary_manager(self):
        from src.mcp_server_starrocks import server
        seen = []

        def fake_summary(self, database, limit=10000, refresh=False):
            seen.append((id(self), refresh))
            self.table_cache[(database, f"t{len(seen)}")] = object()
            return f"tables={sorted(k[1] for k in self.table_cache)}"

        with patch.object(server.db_client, "_oauth2", object()), \
                patch.object(server.DatabaseSummaryManager, "get_database_summary", fake_summary):
            first = server.db_summary("hedgefund")
            second = server.db_summary("hedgefund")
        assert first == "tables=['t1']" and second == "tables=['t2']"
        assert seen[0][0] != id(server.db_summary_manager) and all(r for _, r in seen)
        assert not server.db_summary_manager.table_cache

    def test_password_mode_keeps_the_shared_manager(self):
        from src.mcp_server_starrocks import server
        with patch.object(server.db_summary_manager, "get_database_summary", return_value="shared") as shared:
            assert server.db_summary("hedgefund") == "shared"
        shared.assert_called_once_with("hedgefund", limit=10000, refresh=False)

    def test_table_details_are_not_cached_in_oauth2_mode(self):
        from src.mcp_server_starrocks import server
        from src.mcp_server_starrocks.db_client import ResultSet
        server.global_table_overview_cache.clear()
        with patch.object(server.db_client, "_oauth2", object()), \
                patch.object(server.db_client, "execute",
                             return_value=ResultSet(success=True, column_names=["c"], rows=[[0]])):
            server._get_table_details("hedgefund", "fact_trade")
        assert not server.global_table_overview_cache
