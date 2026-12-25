"""
Unit tests for how read_query resolves output_file: a relative path must stay
inside STARROCKS_MCP_OUTPUT_DIR, and a rejected path must fail before the query
runs or a directory is created (issue #60).

These tests use a mocked db_client and temporary directories, and do NOT require
a running StarRocks cluster.

Run with: pytest tests/test_output_file_path.py -v
"""

import os
from unittest.mock import MagicMock

import pytest

from src.mcp_server_starrocks import server
from src.mcp_server_starrocks.db_client import ResultSet


@pytest.fixture
def client(monkeypatch):
    client = MagicMock()
    client.execute.return_value = ResultSet(
        success=True, column_names=["id"], rows=[[1], [2]], execution_time=0.0)
    monkeypatch.setattr(server, "db_client", client)
    return client


@pytest.fixture
def out(tmp_path, monkeypatch):
    """The output directory. Not created, as on a first run."""
    out = tmp_path / "out"
    monkeypatch.setattr(server, "output_dir", str(out))
    return out


@pytest.fixture
def symlink():
    def make(link, target):
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks are not available here")
    return make


def _assert_written(result, path):
    assert result.structured_content["output_file"] == str(path)
    assert path.read_text().split() == ["id", "1", "2"]


def _assert_rejected(result, client):
    assert result.structured_content["success"] is False
    assert "output directory" in result.structured_content["error_message"]
    assert "The query was not run" in result.content[0].text
    client.execute.assert_not_called()


class TestRelativePath:
    @pytest.mark.parametrize("name", [
        "ok.csv",
        "a/b/ok.csv",
        "a/../ok.csv",
        "..ok.csv",
        "~no_such_user/ok.csv",
    ])
    def test_inside_is_written(self, client, out, name):
        result = server.read_query("SELECT 1", output_file=name)
        _assert_written(result, out / os.path.normpath(name))

    @pytest.mark.parametrize("name", [
        "../x.csv",
        "new/../../sibling/x.csv",
        "../out_sibling/x.csv",  # shares the "out" prefix, but is another directory
    ])
    def test_outside_is_rejected(self, client, out, tmp_path, name):
        _assert_rejected(server.read_query("SELECT 1", output_file=name), client)
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("name", [".", "a/.."])
    def test_the_directory_itself_is_rejected(self, client, out, name):
        _assert_rejected(server.read_query("SELECT 1", output_file=name), client)
        assert not out.exists()

    def test_symlink_to_outside_is_rejected(self, client, out, tmp_path, symlink):
        out.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        symlink(out / "dir", outside)
        symlink(out / "file.csv", outside / "new.csv")
        for name in ("dir/x.csv", "file.csv"):
            _assert_rejected(server.read_query("SELECT 1", output_file=name), client)
        assert list(outside.iterdir()) == []

    def test_symlink_added_while_the_query_runs_is_rejected(self, client, out, tmp_path, symlink):
        out.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        rows = client.execute.return_value

        def execute(*args, **kwargs):
            symlink(out / "dir", outside)
            return rows

        client.execute.side_effect = execute
        result = server.read_query("SELECT 1", output_file="dir/x.csv")
        assert "output directory" in result.content[0].text
        assert list(outside.iterdir()) == []

    def test_symlink_to_inside_is_written(self, client, out, symlink):
        (out / "real").mkdir(parents=True)
        symlink(out / "link", out / "real")
        result = server.read_query("SELECT 1", output_file="link/x.csv")
        _assert_written(result, out / "link" / "x.csv")

    def test_output_dir_may_be_a_symlink(self, client, out, tmp_path, symlink):
        (tmp_path / "real").mkdir()
        symlink(out, tmp_path / "real")
        _assert_written(server.read_query("SELECT 1", output_file="x.csv"), out / "x.csv")

    def test_failed_query_creates_no_directory(self, client, out):
        client.execute.return_value = ResultSet(success=False, error_message="boom")
        result = server.read_query("SELECT 1", output_file="a/x.csv")
        assert result.structured_content["error_message"] == "boom"
        assert not out.exists()


class TestAbsolutePath:
    def test_used_as_is_by_default(self, client, out, tmp_path):
        path = tmp_path / "elsewhere" / "x.csv"
        _assert_written(server.read_query("SELECT 1", output_file=str(path)), path)

    def test_home_is_expanded(self, client, out, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        result = server.read_query("SELECT 1", output_file="~/x.csv")
        _assert_written(result, tmp_path / "x.csv")

    def test_output_dir_only_rejects_outside(self, client, out, tmp_path, monkeypatch):
        monkeypatch.setattr(server, "output_dir_only", True)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        for name in (str(tmp_path / "elsewhere" / "x.csv"), "~/x.csv"):
            _assert_rejected(server.read_query("SELECT 1", output_file=name), client)
        assert list(tmp_path.iterdir()) == []

    def test_output_dir_only_allows_inside(self, client, out, monkeypatch):
        monkeypatch.setattr(server, "output_dir_only", True)
        path = out / "x.csv"
        _assert_written(server.read_query("SELECT 1", output_file=str(path)), path)
