#!/usr/bin/env python3
"""Publish one session health record to the session-health branch.

Uses the GitHub Contents API with the workflow token so the write is atomic
and its failure mode is a plain HTTP status instead of a git rebase dance.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request

API = "https://api.github.com"
BRANCH = "session-health"
KEEP_HISTORY_LINES = 2000


def _format_http_error(method: str, path: str, exc: urllib.error.HTTPError) -> str:
    try:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
    except Exception:
        detail = ""
    suffix = f" ({detail})" if detail else ""
    return f"GitHub API {method} {path} failed with HTTP {exc.code}{suffix}"


def _request(method: str, path: str, payload: dict | None = None) -> dict:
    token = os.environ["GH_TOKEN"]
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        API + path,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            body = response.read()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            print(_format_http_error(method, path, exc), file=sys.stderr, flush=True)
        raise


def _ensure_branch(branch: str = BRANCH) -> None:
    repo = os.environ["REPOSITORY"]
    branch_path = f"/repos/{repo}/branches/{branch}"
    try:
        _request("GET", branch_path)
        return
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    try:
        meta = _request("GET", f"/repos/{repo}")
        default_branch = str(meta.get("default_branch") or "main")
        head = _request("GET", f"/repos/{repo}/git/ref/heads/{default_branch}")
        sha = str(((head.get("object") or {}).get("sha")) or "")
        if not sha:
            raise RuntimeError(
                f"Could not resolve HEAD SHA for default branch '{default_branch}' in {repo}."
            )
        try:
            _request(
                "POST",
                f"/repos/{repo}/git/refs",
                {"ref": f"refs/heads/{branch}", "sha": sha},
            )
            print(f"CREATED_BRANCH {branch} from {default_branch}@{sha[:12]}", flush=True)
        except urllib.error.HTTPError as post_exc:
            if post_exc.code == 422:
                # A concurrent supervisor job may have just created the branch.
                _request("GET", branch_path)
                return
            raise
    except urllib.error.HTTPError as exc:
        print(
            _format_http_error("POST", f"/repos/{repo}/git/refs", exc)
            + f"; ensure workflow token has contents:write or create branch '{branch}' manually.",
            file=sys.stderr,
            flush=True,
        )
        raise


def _get_file(path: str) -> tuple[bytes | None, str | None]:
    try:
        payload = _request("GET", f"/repos/{os.environ['REPOSITORY']}/contents/{path}?ref={BRANCH}")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None, None
        raise
    return base64.b64decode(payload["content"]), payload.get("sha")


def _put_file(path: str, content: bytes, sha: str | None, message: str) -> None:
    body = {
        "message": message,
        "content": base64.b64encode(content).decode(),
        "branch": BRANCH,
    }
    if sha:
        body["sha"] = sha
    _request("PUT", f"/repos/{os.environ['REPOSITORY']}/contents/{path}", body)


def main() -> int:
    source = sys.argv[1]
    with open(source, "r", encoding="utf-8") as handle:
        health = json.load(handle)
    stamp = str(health.get("checked_at_ist") or "")
    pretty = (json.dumps(health, indent=2, sort_keys=True) + "\n").encode()

    _ensure_branch(BRANCH)

    _, sha = _get_file("session_health/latest.json")
    _put_file("session_health/latest.json", pretty, sha, f"Session health {stamp}")

    raw, sha = _get_file("session_health/history.jsonl")
    lines = (raw or b"").decode().splitlines()
    lines.append(json.dumps(health, sort_keys=True, default=str))
    lines = lines[-KEEP_HISTORY_LINES:]
    _put_file(
        "session_health/history.jsonl",
        ("\n".join(lines) + "\n").encode(),
        sha,
        f"Session health {stamp}",
    )
    print("PUBLISHED", stamp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
