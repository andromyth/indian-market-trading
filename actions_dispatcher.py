"""Bridge Google Cloud Scheduler to GitHub Actions ``workflow_dispatch``.

GitHub's ``schedule`` event is best effort and is routinely delayed or dropped
for this repository, so the three after-market pipeline stages are triggered by
Cloud Scheduler instead. Cloud Scheduler authenticates with an OIDC identity
token; the private Cloud Run service (and not this app) enforces that the caller
may invoke it. The only credential this app needs is a GitHub token with write
access to Actions, supplied from Secret Manager.

Endpoints:
    GET  /healthz   lightweight readiness probe
    POST /dispatch  {"workflow": "<file>.yml"} or {"stage": "1"|"2"|"3"}

A successful run of the requested workflow since 15:30 IST today suppresses a
second dispatch, so a manual re-run or a late GitHub cron event cannot cause a
duplicate Cloud Run backfill / retrain.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
GITHUB_API = "https://api.github.com"

# Only these workflows may be dispatched through this endpoint.
STAGE_WORKFLOWS = {
    "1": "daily_snapshot_backfill_pipeline.yml",
    "2": "compile_nse_predictions_pipeline.yml",
    "3": "model_retraining_pipeline.yml",
}
ALLOWED_WORKFLOWS = frozenset(STAGE_WORKFLOWS.values())


class DispatchError(Exception):
    """Raised when GitHub cannot accept the dispatch."""


def resolve_workflow(payload: dict) -> str:
    """Return an allow-listed workflow file for a dispatch request."""
    workflow = payload.get("workflow") or STAGE_WORKFLOWS.get(str(payload.get("stage", "")))
    if workflow not in ALLOWED_WORKFLOWS:
        raise ValueError(f"workflow not allowed: {workflow!r}")
    return workflow


def ist_close_cutoff(now: datetime | None = None) -> str:
    """UTC timestamp for 15:30 IST on the current trading day."""
    now = now or datetime.now(IST)
    cutoff = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < cutoff:
        cutoff = cutoff.replace(day=cutoff.day - 1)
    return cutoff.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def already_succeeded(runs_payload: dict, cutoff: str) -> bool:
    """True when a run since ``cutoff`` has already completed successfully."""
    return any(
        run.get("conclusion") == "success" and run.get("created_at", "") >= cutoff
        for run in runs_payload.get("workflow_runs", [])
    )


def github_request(method: str, path: str, token: str, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(
        f"{GITHUB_API}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "actions-dispatcher",
            "Content-Type": "application/json",
        },
    )
    with urlopen(request, timeout=20) as response:
        raw = response.read()
    return json.loads(raw) if raw else {}


def dispatch_pipeline(workflow: str, repository: str, token: str) -> str:
    """Dispatch one pipeline stage unless an equivalent run already succeeded."""
    from urllib.parse import urlencode

    cutoff = ist_close_cutoff()
    query = urlencode({"per_page": 50, "created": f">={cutoff}"})
    runs = github_request("GET", f"/repos/{repository}/actions/workflows/{workflow}/runs?{query}", token)
    if already_succeeded(runs, cutoff):
        return "skipped_already_succeeded"

    github_request(
        "POST",
        f"/repos/{repository}/actions/workflows/{workflow}/dispatches",
        token,
        {"ref": "main"},
    )
    return "dispatched"


class Handler(BaseHTTPRequestHandler):
    server_version = "ActionsDispatcher/1"

    def _respond(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if self.path.split("?", 1)[0] == "/healthz":
            self._respond(200, {"ok": True})
        else:
            self._respond(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if self.path.split("?", 1)[0] != "/dispatch":
            self._respond(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            workflow = resolve_workflow(payload)
        except (ValueError, json.JSONDecodeError) as exc:
            self._respond(400, {"error": str(exc)})
            return

        repository = os.environ.get("GITHUB_REPOSITORY", "")
        token = os.environ.get("GITHUB_TOKEN", "")
        if not repository or not token:
            self._respond(500, {"error": "dispatcher is not configured"})
            return
        try:
            outcome = dispatch_pipeline(workflow, repository, token)
        except (HTTPError, URLError, DispatchError) as exc:
            logging.exception("dispatch failed for %s", workflow)
            self._respond(502, {"error": f"GitHub dispatch failed: {exc}"})
            return

        logging.info("DISPATCH_RESULT workflow=%s result=%s", workflow, outcome)
        self._respond(200, {"workflow": workflow, "result": outcome})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    port = int(os.environ.get("PORT", "8080"))
    logging.info("ACTIONS_DISPATCHER_STARTED port=%d", port)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
