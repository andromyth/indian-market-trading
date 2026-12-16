# Permanent Paper-Trading Memory

This document describes the durable account memory for the Paper Trading desk:
where it lives, how it survives restarts, how it is backed up to Google Drive,
how to verify it, and how to erase it.

The desk is a simulator. Nothing here places broker orders or touches the
production prediction/actuals ledgers.

## What is stored

| Layer | Path (default) | Purpose |
| --- | --- | --- |
| SQLite ledger | `data/paper_trading.sqlite3` | Account, immutable simulated fills, consolidated daily balance & P&L history |
| JSON snapshot | `data/paper_trading_memory.json` | Portable copy of the same memory, written on every fill/consolidation |
| Google Drive | `production_data/paper_trading/paper_trading_memory.json` | Off-machine mirror, hydrated back on fresh starts or new browsers |
| **Not** stored | — | Broker credentials, PAN/bank data, real order IDs. The account is simulated only. |

Every fill is tagged `INTRADAY`, `DELIVERY` or `LEGACY`, and each IST trading day
gets a consolidated row per book plus `COMBINED`. See `PAPER_TRADING.md` for the
execution and margin model.

## One-time account rule

The account is created once and is final:

1. Start the app: `streamlit run app.py`.
2. Select **Paper Trading**, enter the starting capital, and confirm.
3. From then on the account, fills and daily history are permanent. There is no
   "reset account" path in the UI — only the delete-memory action below.

Deleting the memory is the only way to start over, and it is explicit and
destructive.

## Erase the memory

The memory can be erased in two places:

- **UI:** Paper Trading → **History** tab → *Danger zone · Delete account memory*.
  Requires the confirmation checkbox. Clears fills, daily history, the SQLite
  account row, the local JSON snapshot and the Drive file, then creates a clean
  default account so the desk is immediately usable.
- **CLI:** leave the desk uninitialised (so you can create the next account
  yourself):

  ```bash
  python scripts/paper_trading_memory.py delete --confirm
  ```

  Add `--drive` to also delete the Google Drive copy.

Both paths are irreversible. There is no undo.

## Operator CLI

```bash
python scripts/paper_trading_memory.py status    # paths, account, fills, days, Drive state
python scripts/paper_trading_memory.py init      # create the SQLite schema only (no account)
python scripts/paper_trading_memory.py backup    # consolidate today + write snapshot
python scripts/paper_trading_memory.py restore   # hydrate SQLite from snapshot
python scripts/paper_trading_memory.py verify    # ledger vs snapshot + privacy check
python scripts/paper_trading_memory.py privacy   # fail if memory/credentials are tracked by git
python scripts/paper_trading_memory.py delete --confirm [--drive]
```

`backup` and `restore` are local-only by default; pass `--drive` to include the
Google Drive mirror. `backup` refuses to run before an account exists unless
`--allow-empty` is passed, so an empty snapshot can never overwrite a real one.

## Google Drive mirror (recommended)

The Drive mirror is what makes the memory survive a re-clone, a new machine, or
an ephemeral host. It is optional and never required for local use.

1. In Google Cloud Console create a **Desktop app** OAuth client and download
   the JSON (keep it outside the repository).
2. Mint a refresh token:

   ```bash
   python google_drive_oauth_login.py --client-secrets C:\path\to\client_secret.json
   ```

   This writes `google_drive_oauth_token.json` (already git-ignored).
3. Provide the credentials to the app, either as environment variables:

   ```powershell
   $env:GOOGLE_DRIVE_ROOT_ID      = "<drive-folder-id>"
   $env:GOOGLE_DRIVE_ROOT_FOLDER_NAME = "Indian_Market_Research"
   $env:GOOGLE_OAUTH_TOKEN_JSON   = Get-Content -Raw google_drive_oauth_token.json
   ```

   or in `.streamlit/secrets.toml` (git-ignored):

   ```toml
   [gdrive]
   root_folder_id = "<drive-folder-id>"
   root_folder_name = "Indian_Market_Research"
   oauth_token_json = '''{ ...contents of google_drive_oauth_token.json... }'''
   ```

4. Confirm the mirror is live:

   ```bash
   python scripts/paper_trading_memory.py status   # google drive: configured
   python scripts/paper_trading_memory.py backup --drive
   ```

With Drive configured, every fill, consolidation and UI refresh pushes the
snapshot, and every fresh browser session pulls it, so the same account appears
on all devices. Set `PAPER_TRADING_DRIVE_SYNC=0` to force local-only operation.

## Path overrides

Use these when the checkout lives on an ephemeral filesystem:

| Variable | Effect |
| --- | --- |
| `PAPER_TRADING_DB_PATH` | SQLite ledger path (e.g. `/mnt/persistent/paper_trading.sqlite3`) |
| `PAPER_TRADING_MEMORY_PATH` | JSON snapshot path; defaults to `<db-stem>_memory.json` next to the ledger |
| `PAPER_TRADING_DRIVE_SYNC` | `0`/`false`/`off` disables the Drive mirror |

## Security (public repository)

The account, fills and daily P&L history are private. `.gitignore` blocks:

```text
data/paper_trading.sqlite3*          # ledger + -wal/-shm
data/paper_trading_memory.json*
paper_trading*.sqlite3*              # custom PAPER_TRADING_DB_PATH locations
*paper_trading_memory*.json          # custom snapshot locations
production_data/paper_trading/       # Drive staging path
.streamlit/secrets.toml              # Drive credentials
credentials.json, token.json, google_drive_oauth_token.json, client_secret*.json
```

Before committing or pushing, run:

```bash
python scripts/paper_trading_memory.py privacy
```

It exits non-zero if any memory or credential file is tracked by git, or if a
known memory path is not ignored. CI runs the same check in
`.github/workflows/paper-trading-ci.yml`. Never paste a token, client secret or
memory JSON into an issue, pull request or commit message.

## Verifying persistence

```bash
python scripts/paper_trading_memory.py backup
python scripts/paper_trading_memory.py verify
```

Then prove the restore path on demand (with Drive configured):

```bash
python scripts/paper_trading_memory.py restore --drive
```

Expected: account, fills and daily history are unchanged; `status` shows the
same `account created` timestamp, fill count and days recorded.

## Failure modes and limits

- **Drive not configured** — memory is durable only on this machine and dies
  with the checkout. `status` reports `NOT CONFIGURED`.
- **No account yet** — the ledger exists but `status` shows `NOT CREATED`; open
  the UI once to create the final account.
- **Two writers** — the snapshot is last-write-wins per export timestamp.
  Concurrent containers should share `PAPER_TRADING_DB_PATH`, not separate
  ledgers pushed to the same Drive file.
- **Drive deletion fails** — local memory is still erased; `delete` reports the
  Drive error and exits non-zero so the remote copy can be removed manually.
