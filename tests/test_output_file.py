"""
Unit tests for read_query's output_file: it may only create a new data file in
STARROCKS_MCP_OUTPUT_DIR, and only when the server runs over stdio.

These tests use a mocked db_client and temporary directories, and do NOT require
a running StarRocks cluster.

Run with: pytest tests/test_output_file.py -v
"""

import json
import os
import stat
from unittest.mock import MagicMock

import pytest

from src.mcp_server_starrocks import server
from src.mcp_server_starrocks.db_client import ResultSet


@pytest.fixture
def client(monkeypatch):
    client = MagicMock()
    client.execute.return_value = ResultSet(
        success=True, column_names=["id", "name"], rows=[[1, "a"], [2, "b"]], execution_time=0.0)
    monkeypatch.setattr(server, "db_client", client)
    monkeypatch.setattr(server, "_transport_mode", "stdio")
    return client


@pytest.fixture
def out(tmp_path, monkeypatch):
    """The output directory. Not created, as on a first run."""
    out = tmp_path / "out"
    monkeypatch.setattr(server, "output_dir", str(out))
    return out


def _assert_rejected(result, client):
    assert result.structured_content["success"] is False
    assert "The query was not run" in result.content[0].text
    client.execute.assert_not_called()


@pytest.mark.parametrize("name, expected", [
    ("r.csv", "id,name\n1,a\n2,b\n"),
    ("r.tsv", "id\tname\n1\ta\n2\tb\n"),
    ("r.json", json.dumps([{"id": 1, "name": "a"}, {"id": 2, "name": "b"}])),
    ("r.ndjson", '{"id": 1, "name": "a"}\n{"id": 2, "name": "b"}\n'),
    ("2026 Q4..report-v1.CSV", "id,name\n1,a\n2,b\n"),
    ("销售.csv", "id,name\n1,a\n2,b\n"),
])
def test_writes_file_in_output_dir(client, out, name, expected):
    result = server.read_query("SELECT 1", output_file=name)
    assert result.structured_content["output_file"] == str(out / name)
    assert result.structured_content["rows_written"] == 2
    assert "rows" not in result.structured_content
    assert (out / name).read_text(encoding="utf-8") == expected


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_file_is_private(client, out):
    server.read_query("SELECT 1", output_file="r.csv")
    assert stat.S_IMODE((out / "r.csv").stat().st_mode) == 0o600
    assert stat.S_IMODE(out.stat().st_mode) == 0o700


@pytest.mark.parametrize("name", [
    "/etc/x.csv", "~/x.csv", "~root/x.csv", "../x.csv", "a/x.csv", "a/../x.csv", "./x.csv",
    "..\\x.csv", "C:\\x.csv", "C:x.csv", "\\\\host\\share\\x.csv", "x.txt:y.csv",
    ".zshrc", ".csv", "..csv", ".hidden.csv", "x", "x.py", "x.csv.sh",
    "x.csv\n", "x.csv\0", "x\n.csv", "$HOME.csv", " x.csv", "-x.csv",
])
def test_anything_but_a_data_file_name_is_rejected(client, out, tmp_path, name):
    _assert_rejected(server.read_query("SELECT 1", output_file=name), client)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mode", [None, "http", "streamable-http", "sse"])
def test_rejected_unless_stdio(client, out, monkeypatch, mode):
    monkeypatch.setattr(server, "_transport_mode", mode)
    _assert_rejected(server.read_query("SELECT 1", output_file="r.csv"), client)
    assert not out.exists()


def test_transport_is_not_assumed_at_import():
    assert server._transport_mode is None


def test_unsupported_format_is_rejected(client, out):
    _assert_rejected(server.read_query("SELECT 1", output_file="r.csv", output_format="sh"), client)


def test_existing_file_is_not_overwritten(client, out):
    out.mkdir()
    (out / "r.csv").write_text("keep")
    _assert_rejected(server.read_query("SELECT 1", output_file="r.csv"), client)
    assert (out / "r.csv").read_text() == "keep"


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
@pytest.mark.parametrize("target_exists", [True, False])
@pytest.mark.parametrize("during_query", [True, False])
def test_symlink_is_not_followed(client, out, tmp_path, target_exists, during_query):
    out.mkdir()
    target = tmp_path / "target"
    if target_exists:
        target.write_text("keep")
    rows = client.execute.return_value

    def execute(*args, **kwargs):
        (out / "r.csv").symlink_to(target)
        return rows

    if during_query:
        client.execute.side_effect = execute
    else:
        (out / "r.csv").symlink_to(target)
    result = server.read_query("SELECT 1", output_file="r.csv")
    assert result.content[0].text.startswith("Error")
    assert (out / "r.csv").is_symlink()
    assert target.exists() is target_exists
    if target_exists:
        assert target.read_text() == "keep"


def test_failed_write_leaves_no_partial_file(tmp_path):
    result = ResultSet(success=True, column_names=["a"], rows=[["ok"], ["\ud800"]], execution_time=0.0)
    with pytest.raises(UnicodeEncodeError):
        server._write_result_to_file(result, str(tmp_path / "r.csv"), "csv")
    assert list(tmp_path.iterdir()) == []


def test_failed_query_creates_nothing(client, out):
    client.execute.return_value = ResultSet(success=False, error_message="boom")
    result = server.read_query("SELECT 1", output_file="r.csv")
    assert result.structured_content["error_message"] == "boom"
    assert not out.exists()


def test_query_without_output_file_works_over_http(client, out, monkeypatch):
    monkeypatch.setattr(server, "_transport_mode", "http")
    assert server.read_query("SELECT 1").structured_content["success"] is True
