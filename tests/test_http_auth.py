import asyncio
import sys

import pytest
from starlette.testclient import TestClient

from src.mcp_server_starrocks import server


@pytest.fixture
def http_app(monkeypatch):
    monkeypatch.delenv("FASTMCP_SERVER_AUTH", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["mcp-server-starrocks", "--mode", "streamable-http"]
    )
    monkeypatch.setattr(server, "start_connection_health_checker", lambda: None)
    monkeypatch.setattr(server, "stop_connection_health_checker", lambda: None)
    monkeypatch.setattr(server, "close_db_connections", lambda: None)

    app = None

    async def build_app(*, transport, middleware, **kwargs):
        nonlocal app
        app = server.mcp.http_app(
            transport=transport, middleware=middleware, json_response=True
        )

    monkeypatch.setattr(server.mcp, "run_async", build_app)

    def start():
        asyncio.run(server.main())
        return app

    return start


def test_http_auth_challenges_clients_and_serves_discovery(http_app, monkeypatch):
    monkeypatch.setenv(
        "FASTMCP_SERVER_AUTH", "fastmcp.server.auth.providers.workos.AuthKitProvider"
    )
    monkeypatch.setenv(
        "FASTMCP_SERVER_AUTH_AUTHKITPROVIDER_AUTHKIT_DOMAIN", "https://auth.example.com"
    )
    monkeypatch.setenv(
        "FASTMCP_SERVER_AUTH_AUTHKITPROVIDER_BASE_URL", "https://mcp.example.com"
    )
    monkeypatch.setenv(
        "fastmcp_server_auth_authkitprovider_required_scopes", '["mcp.read"]'
    )

    with TestClient(http_app()) as client:
        response = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        )
        assert response.status_code == 401
        metadata_path = "/.well-known/oauth-protected-resource/mcp"
        assert (
            f'resource_metadata="https://mcp.example.com{metadata_path}"'
            in response.headers["WWW-Authenticate"]
        )

        metadata = client.get(metadata_path)
        assert metadata.status_code == 200
        assert metadata.json()["resource"] == "https://mcp.example.com/mcp"
        issuer_urls = metadata.json()["authorization_servers"]
        assert [url.rstrip("/") for url in issuer_urls] == ["https://auth.example.com"]
        assert metadata.json()["scopes_supported"] == ["mcp.read"]


def test_http_without_auth_lists_tools(http_app):
    headers = {"Accept": "application/json, text/event-stream"}
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    with TestClient(http_app()) as client:
        response = client.post("/mcp", json=initialize, headers=headers)
        assert response.status_code == 200
        headers["Mcp-Session-Id"] = response.headers["Mcp-Session-Id"]
        notification = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        client.post("/mcp", json=notification, headers=headers)
        request = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        response = client.post("/mcp", json=request, headers=headers)

    assert response.status_code == 200
    assert "read_query" in {tool["name"] for tool in response.json()["result"]["tools"]}


def test_http_invalid_auth_provider_aborts_startup(http_app, monkeypatch):
    monkeypatch.setenv("FASTMCP_SERVER_AUTH", "tls.Disabled")
    with pytest.raises(ValueError, match="FASTMCP_SERVER_AUTH"):
        http_app()


def test_http_unsupported_provider_setting_aborts_startup(http_app, monkeypatch):
    monkeypatch.setenv(
        "FASTMCP_SERVER_AUTH", "fastmcp.server.auth.providers.jwt.JWTVerifier"
    )
    setting = "FASTMCP_SERVER_AUTH_JWT_SSRF_SAFE"
    monkeypatch.setenv(setting, "false")
    with pytest.raises(ValueError, match=setting):
        http_app()
