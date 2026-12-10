# Copyright 2021-present StarRocks, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run each MCP request as its authenticated caller, via ``EXECUTE AS ... WITH NO REVERT``.

With ``STARROCKS_AUTH_MODE=impersonate`` the server signs in to StarRocks as a service account
that holds the ``IMPERSONATE`` privilege on the users who may use MCP. For each tool call the
caller is read from the FastMCP access token, and the statement runs on a connection that
switched to that user. StarRocks then checks the caller's own privileges and roles, and its
audit log records the caller.

``WITH NO REVERT`` cannot be undone on a connection, so an impersonated connection is never
handed back to the shared pool. Each (MCP client, user) pair keeps a dedicated connection
until it has been idle for ``STARROCKS_IMPERSONATE_IDLE_TIMEOUT`` seconds.
"""

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import mysql.connector
from loguru import logger

from .oauth2_session import NoStableMCPSession, current_mcp_session_key

DEFAULT_USER_PATTERN = r"[A-Za-z0-9_.\-]+"
# Never allowed in an impersonated user name, whatever STARROCKS_IMPERSONATE_USER_PATTERN says:
# EXECUTE AS takes no bound parameters, so the name is interpolated into a quoted string.
_FORBIDDEN_CHARS = set("'\"`\\;") | {chr(c) for c in range(32)}


class ImpersonationError(Exception):
    """The call cannot run as its caller; the message says why."""


@dataclass(frozen=True)
class CallerMapping:
    """How an access token is turned into the StarRocks user to impersonate."""

    claim: str = "preferred_username"
    # Use the token subject when the claim is missing. Only for the default claim: when an
    # operator names a claim, a token without it is refused rather than run as its subject.
    subject_fallback: bool = True
    strip_domain: bool = False
    user_pattern: str = DEFAULT_USER_PATTERN
    # When set, the claim must be an address in one of these domains (exact, case-insensitive
    # match), checked before strip_domain removes the domain.
    allowed_domains: frozenset = frozenset()

    def user_from_claims(self, claims: dict, subject: Optional[str]) -> str:
        value = claims.get(self.claim)
        if not value and self.subject_fallback and self.claim != "sub":
            value = subject or claims.get("sub")
        if not value or not isinstance(value, str):
            raise ImpersonationError(
                f"The access token has no '{self.claim}' claim to identify the StarRocks user.")
        if self.allowed_domains:
            local, _, domain = value.partition("@")
            if value.count("@") != 1 or not local or domain.lower() not in self.allowed_domains:
                raise ImpersonationError(
                    f"Refusing to impersonate {value!r}: its domain is not in "
                    "STARROCKS_IMPERSONATE_ALLOWED_DOMAINS.")
        if self.strip_domain:
            value = value.split("@", 1)[0]
        return self.validate(value)

    def validate(self, user: str) -> str:
        if not user or any(ch in _FORBIDDEN_CHARS for ch in user) \
                or not re.fullmatch(self.user_pattern, user):
            raise ImpersonationError(f"Refusing to impersonate invalid StarRocks user name {user!r}.")
        return user


def current_caller(mapping: CallerMapping) -> str:
    """StarRocks user of the MCP request being served, from its access token.

    Raises ImpersonationError when the request carries no access token: in this mode a call is
    never run as the service account instead.
    """
    try:
        from fastmcp.server.dependencies import get_access_token
        token = get_access_token()
    except Exception:
        token = None
    if token is None:
        raise ImpersonationError(
            "STARROCKS_AUTH_MODE=impersonate needs an authenticated MCP request, and this one "
            "carries no access token. Configure HTTP authentication for the MCP server.")
    return mapping.user_from_claims(token.claims or {}, token.subject)


def execute_as_statement(user: str, external: bool) -> str:
    target = f"EXTERNAL USER '{user}'" if external else f"'{user}'"
    return f"EXECUTE AS {target} WITH NO REVERT"


@dataclass
class ImpersonatedSession:
    user: str
    conn: object
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_used: float = field(default_factory=time.time)
    # Just opened: EXECUTE AS has run on it, so the first call needs no liveness check.
    fresh: bool = True
    # Closed by this manager (idle eviction, shutdown, replacement); never used again.
    closed: bool = False
    # Database selected on the connection by our own USE. Opened without one (None). When a
    # statement may have run its own USE, it is unknown (database_known False).
    database: Optional[str] = None
    database_known: bool = True

    def close(self) -> None:
        with self.lock:
            self.close_locked()

    def close_locked(self) -> None:
        """Close the connection; the caller holds ``lock``."""
        self.closed = True
        _close_quietly(self.conn)


class ImpersonationManager:
    """Owns one dedicated, impersonated connection per (MCP client, user)."""

    def __init__(self, connect_params: Callable[[], dict], idle_timeout: int, external: bool):
        # A callable, so the service account's password is resolved only when connecting.
        self._connect_params = connect_params
        self._idle_timeout = idle_timeout
        self._external = external
        self._sessions: dict[tuple[str, str], ImpersonatedSession] = {}
        self._lock = threading.Lock()

    def _connect(self, user: str):
        # Never reconnect these connections (e.g. ping(reconnect=True)): a new connection would
        # run as the service account, not as the impersonated user.
        conn = mysql.connector.connect(**self._connect_params())
        cursor = conn.cursor()
        try:
            cursor.execute(execute_as_statement(user, self._external))
        except mysql.connector.Error as e:
            _close_quietly(conn)
            # Connected, but StarRocks would not switch users: tell it apart from a failure to connect.
            raise ImpersonationError(
                f"StarRocks refused EXECUTE AS for user '{user}' ({describe_mysql_error(e)}). "
                "Check that the service account holds IMPERSONATE on this user and that it exists.")
        except Exception:
            _close_quietly(conn)
            raise
        finally:
            try:
                cursor.close()
            except Exception:
                pass
        logger.info(f"Opened impersonated StarRocks connection for user '{user}'")
        return conn

    def acquire(self, user: str) -> ImpersonatedSession:
        """Return the session of ``user`` for the current MCP client, opening it if needed.

        Does not check that an existing connection is alive: the caller does that once, under
        the session lock, right before using it (see DBClient._impersonated_connection).
        """
        try:
            client = current_mcp_session_key() or ""
        except NoStableMCPSession:
            client = ""
        key = (client, user)
        self.evict_idle()
        with self._lock:
            session = self._sessions.get(key)
        if session is not None and not session.closed:
            session.last_used = time.time()
            return session
        if session is not None:
            self.discard(key, session)
        session = ImpersonatedSession(user=user, conn=self._connect(user))
        with self._lock:
            previous = self._sessions.get(key)
            self._sessions[key] = session
        if previous is not None:
            previous.close()
        return session

    def discard(self, key: tuple[str, str], session: ImpersonatedSession) -> None:
        with self._lock:
            if self._sessions.get(key) is session:
                del self._sessions[key]

    def discard_session(self, session: ImpersonatedSession) -> None:
        with self._lock:
            for key, current in list(self._sessions.items()):
                if current is session:
                    del self._sessions[key]

    def evict_idle(self) -> None:
        cutoff = time.time() - self._idle_timeout
        with self._lock:
            stale = [(k, s) for k, s in self._sessions.items() if s.last_used < cutoff]
        for key, session in stale:
            if not session.lock.acquire(blocking=False):
                continue
            try:
                with self._lock:
                    if self._sessions.get(key) is not session or session.last_used >= cutoff:
                        continue
                    del self._sessions[key]
                logger.info(f"Closing idle impersonated connection of user '{session.user}'")
                session.closed = True
                _close_quietly(session.conn)
            finally:
                session.lock.release()

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.close()


def describe_mysql_error(e: Exception) -> str:
    """``error <code>: <message>`` for a mysql-connector error, so codes are always shown."""
    errno = getattr(e, "errno", None)
    msg = getattr(e, "msg", None) or str(e)
    return f"error {errno}: {msg}" if errno else msg


_USE_WORD = re.compile(r"\buse\b", re.IGNORECASE)


def may_change_database(statement: str) -> bool:
    """Whether ``statement`` might run its own USE. Errs on the side of yes."""
    return bool(_USE_WORD.search(statement or ""))


def _close_quietly(conn) -> None:
    try:
        conn.close()
    except Exception:
        pass
