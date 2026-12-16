#!/usr/bin/env python3
"""Operator CLI for the permanent paper-trading memory.

The paper-trading account, immutable simulated fills and consolidated daily
balance/P&L history live in a local SQLite ledger plus a portable JSON
snapshot. When Google Drive is configured the snapshot is mirrored to
``paper_trading.REMOTE_MEMORY_PATH`` and hydrated again on a fresh start.

This module does not add a second store. It is a thin command surface over
``paper_trading`` so the permanent memory can be initialised, inspected,
backed up, restored, verified and deleted without opening the UI. It never
places orders and never touches the production prediction ledgers.

Usage::

    python scripts/paper_trading_memory.py status
    python scripts/paper_trading_memory.py init
    python scripts/paper_trading_memory.py backup --drive
    python scripts/paper_trading_memory.py restore --drive
    python scripts/paper_trading_memory.py verify
    python scripts/paper_trading_memory.py privacy
    python scripts/paper_trading_memory.py delete --confirm
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import paper_trading as paper  # noqa: E402

# Paths that must never be committed to this public repository.
MEMORY_PATH_PATTERNS = (
    "data/paper_trading.sqlite3",
    "data/paper_trading_memory.json",
    "production_data/paper_trading/paper_trading_memory.json",
    ".streamlit/secrets.toml",
)


def drive_configured() -> bool:
    """True when Google Drive credentials are resolvable for mirroring."""
    try:
        from persistent_store import gdrive_config

        return bool(gdrive_config().get("configured"))
    except Exception:
        return False


def _account_memory() -> dict:
    return paper.get_account_memory(consolidate=False, hydrate=False, sync_drive=False)


def describe() -> dict:
    """Collect a read-only summary of the durable memory."""
    memory = _account_memory()
    account = memory.get("account")
    db_path = paper._database_path()  # noqa: SLF001 - single source of truth
    snapshot_path = paper._memory_snapshot_path()  # noqa: SLF001
    return {
        "account_created_at": (account or {}).get("created_at"),
        "initial_cash": (account or {}).get("initial_cash"),
        "fills": memory.get("fills_count", 0),
        "days_recorded": memory.get("days_recorded", 0),
        "database_path": str(db_path),
        "database_exists": db_path.exists(),
        "database_bytes": db_path.stat().st_size if db_path.exists() else 0,
        "snapshot_path": str(snapshot_path),
        "snapshot_exists": snapshot_path.exists(),
        "snapshot_bytes": snapshot_path.stat().st_size if snapshot_path.exists() else 0,
        "drive_configured": drive_configured(),
        "drive_remote_path": paper.REMOTE_MEMORY_PATH,
    }


def _print_status(summary: dict) -> None:
    print("Paper-trading permanent memory")
    print(f"  account created : {summary['account_created_at'] or 'NOT CREATED'}")
    if summary["initial_cash"] is not None:
        print(f"  starting capital: INR {float(summary['initial_cash']):,.2f}")
    print(f"  fills           : {summary['fills']}")
    print(f"  days recorded   : {summary['days_recorded']}")
    print(f"  sqlite ledger   : {summary['database_path']} "
          f"({'present' if summary['database_exists'] else 'missing'}, "
          f"{summary['database_bytes']} bytes)")
    print(f"  json snapshot   : {summary['snapshot_path']} "
          f"({'present' if summary['snapshot_exists'] else 'missing'}, "
          f"{summary['snapshot_bytes']} bytes)")
    if summary["drive_configured"]:
        print(f"  google drive    : configured -> {summary['drive_remote_path']}")
    else:
        print("  google drive    : NOT CONFIGURED (memory is local to this machine)")


CREDENTIAL_NAMES = (
    "credentials.json",
    "token.json",
    "google_drive_oauth_token.json",
)


def is_private_tracked_path(name: str) -> bool:
    """True when a tracked path is account data or a credential file.

    Matching is on the basename and extension so the guard flags data
    artifacts (``data/paper_trading_memory.json``) but not the code and docs
    that implement them (``scripts/paper_trading_memory.py``,
    ``PAPER_TRADING_MEMORY.md``).
    """
    normalized = name.replace("\\", "/")
    basename = normalized.rsplit("/", 1)[-1].lower()
    lowered = normalized.lower()
    if lowered == ".streamlit/secrets.toml":
        return True
    if basename in CREDENTIAL_NAMES:
        return True
    if basename.startswith("client_secret") and basename.endswith(".json"):
        return True
    if basename.startswith("paper_trading") and basename.endswith(
        (".sqlite3", ".sqlite3-wal", ".sqlite3-shm")
    ):
        return True
    return basename.endswith(".json") and "paper_trading_memory" in basename


def check_privacy() -> list[str]:
    """Return public-repo exposure problems for the memory paths."""
    problems: list[str] = []
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except Exception as exc:  # git missing or not a repository checkout
        return [f"SKIPPED: cannot inspect git index ({type(exc).__name__})"]

    tracked_names = [name for name in tracked.split("\0") if name]
    for name in tracked_names:
        if is_private_tracked_path(name):
            problems.append(f"TRACKED: {name}")

    for candidate in MEMORY_PATH_PATTERNS:
        result = subprocess.run(
            ["git", "check-ignore", "--quiet", "--no-index", candidate],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            problems.append(f"NOT IGNORED: {candidate}")
    return problems


def verify() -> list[str]:
    """Check that the ledger and the JSON snapshot carry the same memory."""
    problems: list[str] = []
    exported = paper.export_account_memory()
    stored = paper.hydrate_account_memory(force=False, sync_drive=False)
    memory = _account_memory()
    account = memory.get("account")
    if exported.get("account") != (account or None):
        problems.append("account row differs between ledger and exported memory")

    snapshot_path = paper._memory_snapshot_path()  # noqa: SLF001
    if not account:
        # A prepared-but-unused desk is valid: the schema exists and no memory
        # has been written yet. Only the privacy rules need to hold.
        if stored.get("drive_error"):
            problems.append(f"drive error: {stored['drive_error']}")
        return problems

    if not snapshot_path.exists():
        problems.append(f"missing json snapshot: {snapshot_path}")
    else:
        try:
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except Exception as exc:
            problems.append(f"unreadable json snapshot ({type(exc).__name__})")
        else:
            if (snapshot.get("account") or None) != (account or None):
                problems.append("account row differs between ledger and json snapshot")
            if len(snapshot.get("fills") or []) != memory.get("fills_count", 0):
                problems.append(
                    "fill count differs: "
                    f"snapshot={len(snapshot.get('fills') or [])} "
                    f"ledger={memory.get('fills_count', 0)}"
                )

    if stored.get("drive_error"):
        problems.append(f"drive error: {stored['drive_error']}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "command",
        choices=("status", "init", "backup", "restore", "verify", "privacy", "delete"),
    )
    parser.add_argument(
        "--drive",
        action="store_true",
        help="Include Google Drive in backup/restore (default: local JSON only).",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow a backup before any account exists.",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required by delete: permanently erase the permanent memory.",
    )
    args = parser.parse_args(argv)

    if args.command == "status":
        _print_status(describe())
        return 0

    if args.command == "init":
        paper.init_db()
        summary = describe()
        _print_status(summary)
        if not summary["account_created_at"]:
            print("\nSchema ready. Create the one-time account in the UI: "
                  "streamlit run app.py -> Paper Trading.")
        return 0

    if args.command == "backup":
        memory = _account_memory()
        if not memory.get("account") and not args.allow_empty:
            print("No account exists yet; refusing to overwrite the stored memory. "
                  "Create the account first, or pass --allow-empty.")
            return 1
        result = paper.sync_account_memory(sync_drive=args.drive)
        persist = result["persist"]
        print(f"local snapshot : {persist['local_path']}")
        print(f"days consolidated: {result['days_consolidated']}")
        print(f"drive configured : {persist['drive_configured']}")
        print(f"drive synced     : {persist['drive_synced']}")
        if persist["drive_error"]:
            print(f"drive error      : {persist['drive_error']}")
            return 1
        return 0

    if args.command == "restore":
        result = paper.hydrate_account_memory(force=True, sync_drive=args.drive)
        print(f"hydrated : {result['hydrated']}")
        print(f"source   : {result['source']}")
        print(f"drive    : {result['drive_configured']}")
        if result["drive_error"]:
            print(f"drive error: {result['drive_error']}")
            return 1
        _print_status(describe())
        return 0

    if args.command == "verify":
        paper.init_db()
        paper.hydrate_account_memory(force=False, sync_drive=False)
        problems = verify() + check_privacy()
        if problems:
            print("Permanent memory verification FAILED")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print("Permanent memory verification OK")
        _print_status(describe())
        return 0

    if args.command == "privacy":
        problems = check_privacy()
        if problems:
            print("Paper-trading memory privacy check FAILED")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print("Paper-trading memory privacy check OK: no memory or credential file is tracked.")
        return 0

    if not args.confirm:
        print("Refusing to delete. Re-run with --confirm to erase local and Drive memory.")
        return 1
    result = paper.delete_account_memory(create_fresh=False, sync_drive=args.drive)
    print(f"local account deleted : {result.get('local_deleted')}")
    print(f"drive configured      : {result.get('drive_configured')}")
    print(f"drive deleted         : {result.get('drive_deleted')}")
    if result.get("drive_error"):
        print(f"drive error           : {result['drive_error']}")
        return 1
    print("Permanent memory erased. The next account you create becomes the new final memory.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
