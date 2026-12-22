import io
import json
import urllib.error

import pytest

from scripts import session_health_publish as pub


def _http_error(code: int, message: str = "error") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://api.github.com/test",
        code=code,
        msg=message,
        hdrs=None,
        fp=io.BytesIO(json.dumps({"message": message}).encode()),
    )


def test_ensure_branch_noop_when_branch_exists(monkeypatch):
    monkeypatch.setenv("REPOSITORY", "owner/repo")
    calls = []

    def fake_request(method, path, payload=None):
        calls.append((method, path, payload))
        return {"name": "session-health"}

    monkeypatch.setattr(pub, "_request", fake_request)
    pub._ensure_branch("session-health")

    assert calls == [("GET", "/repos/owner/repo/branches/session-health", None)]


def test_ensure_branch_creates_branch_on_404(monkeypatch):
    monkeypatch.setenv("REPOSITORY", "owner/repo")
    calls = []

    def fake_request(method, path, payload=None):
        calls.append((method, path, payload))
        if method == "GET" and path.endswith("/branches/session-health"):
            raise _http_error(404, "Branch not found")
        if method == "GET" and path == "/repos/owner/repo":
            return {"default_branch": "main"}
        if method == "GET" and path == "/repos/owner/repo/git/ref/heads/main":
            return {"object": {"sha": "abc123def4567890"}}
        if method == "POST" and path == "/repos/owner/repo/git/refs":
            return {"ref": "refs/heads/session-health"}
        raise AssertionError(f"Unexpected call: {method} {path}")

    monkeypatch.setattr(pub, "_request", fake_request)
    pub._ensure_branch("session-health")

    assert (
        "POST",
        "/repos/owner/repo/git/refs",
        {"ref": "refs/heads/session-health", "sha": "abc123def4567890"},
    ) in calls


def test_ensure_branch_handles_422_concurrent_create(monkeypatch):
    monkeypatch.setenv("REPOSITORY", "owner/repo")
    branch_checks = {"count": 0}

    def fake_request(method, path, payload=None):
        if method == "GET" and path.endswith("/branches/session-health"):
            branch_checks["count"] += 1
            if branch_checks["count"] == 1:
                raise _http_error(404, "Branch not found")
            return {"name": "session-health"}
        if method == "GET" and path == "/repos/owner/repo":
            return {"default_branch": "main"}
        if method == "GET" and path == "/repos/owner/repo/git/ref/heads/main":
            return {"object": {"sha": "abc123def4567890"}}
        if method == "POST" and path == "/repos/owner/repo/git/refs":
            raise _http_error(422, "Reference already exists")
        raise AssertionError(f"Unexpected call: {method} {path}")

    monkeypatch.setattr(pub, "_request", fake_request)
    pub._ensure_branch("session-health")
    assert branch_checks["count"] == 2


def test_ensure_branch_logs_actionable_error_on_403(monkeypatch, capsys):
    monkeypatch.setenv("REPOSITORY", "owner/repo")

    def fake_request(method, path, payload=None):
        if method == "GET" and path.endswith("/branches/session-health"):
            raise _http_error(404, "Branch not found")
        if method == "GET" and path == "/repos/owner/repo":
            return {"default_branch": "main"}
        if method == "GET" and path == "/repos/owner/repo/git/ref/heads/main":
            return {"object": {"sha": "abc123def4567890"}}
        if method == "POST" and path == "/repos/owner/repo/git/refs":
            raise _http_error(403, "Resource not accessible by integration")
        raise AssertionError(f"Unexpected call: {method} {path}")

    monkeypatch.setattr(pub, "_request", fake_request)
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        pub._ensure_branch("session-health")

    assert exc_info.value.code == 403
    err = capsys.readouterr().err
    assert "HTTP 403" in err
    assert "contents:write" in err


def test_main_ensures_branch_and_publishes(monkeypatch, tmp_path):
    monkeypatch.setenv("REPOSITORY", "owner/repo")
    health_file = tmp_path / "health.json"
    health_file.write_text(json.dumps({"checked_at_ist": "2026-12-22T15:30:00+05:30", "verdict": "LIVE_OK"}))
    monkeypatch.setattr("sys.argv", ["session_health_publish.py", str(health_file)])

    events = []
    monkeypatch.setattr(pub, "_ensure_branch", lambda branch: events.append(("ensure", branch)))
    monkeypatch.setattr(pub, "_get_file", lambda path: (None, None))
    monkeypatch.setattr(
        pub,
        "_put_file",
        lambda path, content, sha, message: events.append(("put", path, sha)),
    )

    rc = pub.main()
    assert rc == 0
    assert events == [
        ("ensure", "session-health"),
        ("put", "session_health/latest.json", None),
        ("put", "session_health/history.jsonl", None),
    ]
