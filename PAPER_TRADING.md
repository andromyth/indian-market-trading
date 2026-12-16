# Paper Trading Workspace

## Launch

Run the existing Streamlit application:

```bash
streamlit run app.py
```

Choose **Paper Trading** from the Interface selector. The paper-trading page is part of the existing application; it is not a separate production service.

## Scope and execution model

- NSE cash-equity symbols only; long and short positions are supported.
- Separate **Intraday** and **Delivery** strategy books. Each book has its own positions, fills, realised P&L and unrealised P&L; positions in the same symbol do not net across books.
- Intraday, Delivery and Legacy have separate opening cash allocations, cash balances, positions, and margin calculations. The combined account sums the books without duplicating starting capital.
- A new ₹100,000 account allocates ₹5,000 to Intraday and ₹95,000 to Delivery by default. Existing accounts are migrated without deleting fills; old unclassified fills remain funded in Legacy, with ₹5,000 allocated to Intraday. Allocations can be edited without resetting the ledger; they must sum to the account's total opening capital.
- Risk-increasing orders are checked against the selected book's free cash and margin, not the combined account's unused funds.
- Existing fills without a strategy tag are preserved in **Legacy / Unassigned** and are not silently classified as Intraday or Delivery.
- Manual simulated BUY and SELL fills. A user must select a strategy book and submit and confirm each order.
- A SELL closes existing long shares first, then opens or increases a short position for any excess quantity. A BUY covers existing short shares first, then opens or increases a long position for any excess quantity.
- No broker order endpoints, real-money execution, leveraged long buying, or F&O.
- Short-sale proceeds are credited to simulated cash but constrained by a 150% initial-margin reserve against the marked short liability. Maintenance margin is 30% of marked short liability.
- New risk-increasing orders are blocked when free cash after initial-margin reserve is negative or a new short would breach maintenance margin. Risk-reducing orders, including buy-to-cover, remain available during a margin call.
- Open shorts are marked to market using the latest available quote for each held symbol. If a usable quote is unavailable, the position uses its entry basis and the UI identifies that fallback. Net liquidation value includes short liabilities.
- By default, the order reference is the latest completed intraday bar supplied by the repository's existing broker-first market-data adapter.
- The simulator applies directional slippage to the reference price and itemises brokerage, STT, stamp duty, NSE transaction charges, NSE IPFT, SEBI turnover fees and GST for each fill. Brokerage remains configurable because tariffs differ by broker.
- A stale or last-session quote requires an explicit override. A manual reference price can also be entered.
- The Intraday panel displays one end-of-session forecast: the probability that the same-session 15:30 IST close will be above the decision price, with the expected return and the minutes remaining to close. It reads the symbol's stored ALL-NSE prediction row; the Paper Trading page never runs a second on-demand model. On a fresh clone without Google Drive configured, `app.py` reads local captures from `data/local_capture/` (created via `python scripts/capture_local_all_nse_snapshot.py`) or the checked-in `fixtures/all_nse_capture/` sample fixture (labelled `LOCAL_FIXTURE`). Row readiness uses the shared `prediction_readiness.stored_prediction_is_ready` contract (stored, snapshot-linked, `PREDICTED*`, finite probability). Paper Trading additionally requires the capture cycle to be at most 12 minutes old; the Live desk uses the slot-based `LIVE_OK`/`LIVE_DELAYED`/`LIVE_STALE`/`SESSION_FINAL` classification instead. Otherwise the stored values are shown with the blocking reason. Below the chart, the Intraday panel also renders the same 5-minute session-slots trajectory chart and prediction table (`render_slot_predictions_table` / `build_slot_table_rows`) as Live Test, including horizon-bundle forecasts, carried-row fallbacks, and post-close retention until two hours before the next NSE open.
- The Order Ticket estimates round-trip friction (statutory charges on both sides plus two-sided slippage) and exposes a **friction-aware entry filter** (`evaluate_friction_entry_filter` / `place_order(..., enforce_friction_filter=True)`) that warns or blocks entries whose directional expected edge is below round-trip break-even (~36–37 bps at default 10 bps brokerage + 5 bps/side slippage).
- The Delivery panel displays the existing horizon-conditioned daily OHLC model for up to seven future NSE trading sessions (Open, High, Low and Close), using the selected symbol's completed daily history. It validates the latest-history date and target dates before display. If the first target session is already underway, that +1 session is withheld and only the remaining future modelled sessions are shown. Low holdout skill or an ineligible validation status is explicitly disclosed; the forecast is not represented as a trading-grade signal.
- The selected session-close Intraday forecast or seven-session Delivery OHLC forecast is stored with each fill as model context; neither model submits orders.

The Intraday prediction is a same-session 15:30 IST close forecast, refreshed by the ALL-NSE five-minute capture. The Delivery prediction is a horizon-conditioned forecast across up to seven NSE sessions and displays four OHLC estimates per session. These are distinct model outputs; the Delivery path does not reuse the next-session Beta V2 cross-sectional probability. The initial assumptions are 10 bps configurable brokerage, 5 bps slippage per fill, 150% initial short margin, and 30% maintenance margin against short liability. The 2026 NSE cash-equity charge schedule is estimated per executed side: delivery STT 0.1% on buy and sell; intraday STT 0.025% on sell only; stamp duty 0.015% delivery / 0.003% intraday on buy only; NSE transaction charges ₹306.99/crore; NSE IPFT ₹0.01/crore; SEBI turnover fee ₹10/crore; and 18% GST on brokerage, exchange transaction, SEBI and IPFT charges. The rates are sourced from NSE's 2026 schedules and circulars. Per-fill paise rounding can differ slightly from an exchange/broker contract note.

Brokerage is an editable estimate and is not asserted to match a particular broker's tariff, per-order cap or free-delivery rules. DP/depository charges, auto square-off fees, penalties, borrow fees, and other broker-specific items are not modelled. Entry charges are included in open-position cost basis; exit charges are deducted from realised P&L when shares are closed. Short-margin percentages are illustrative simulator assumptions, not exchange, SEBI or broker requirements. The MVP does not model order-book depth, queue priority, partial fills, borrow availability/fees, corporate-action recalls or market impact.

## Ledger, Daily History Consolidation, and Account Memory

For the permanent-memory layout, backup/restore/verify commands, Google Drive setup and the public-repository privacy rules, see [`PAPER_TRADING_MEMORY.md`](PAPER_TRADING_MEMORY.md).

The account, settings, immutable simulated fills, and consolidated daily balance & P&L snapshots (`paper_daily_history`) are stored in SQLite, independently of the production prediction and actuals ledgers. Each fill has a `segment` tag (`INTRADAY`, `DELIVERY`, or `LEGACY`). A schema-only migration adds that tag to an existing database; previous untagged rows receive `LEGACY` and remain intact, and unrecorded fill dates are automatically backfilled into daily history.

Every IST trading day's consolidated opening balance, ending cash, long market value, short liability, net equity (ending balance), daily/cumulative realised P&L, unrealised P&L, daily/total P&L, turnover, and charges are tracked both per book (`INTRADAY`, `DELIVERY`, `LEGACY`) and `COMBINED`. Whenever a paper trade is executed or the paper trading desk/memory is fetched (`get_account_memory`, `get_daily_history`, `consolidate_daily_history`, or opening the Paper Trading UI), today's daily consolidation is updated and saved to a portable JSON memory snapshot (`data/paper_trading_memory.json` by default, or `PAPER_TRADING_MEMORY_PATH`).

When Google Drive persistence is configured via `persistent_store`, account memory is automatically mirrored to `production_data/paper_trading/paper_trading_memory.json` on execution/updates and hydrated back into SQLite on fresh container starts or refreshes so multi-day balances and P&L history remain durable across ephemeral restarts. Every fresh browser session also pulls the Drive snapshot, so the same account, fills and daily history appear on every browser and device.

The **History** tab exposes **Danger zone · Delete account memory**. With an explicit confirmation it permanently clears every fill, daily history row, the local SQLite database, the local JSON snapshot and the Google Drive memory file, then creates a clean default account so the desk is immediately usable again. Use this when you want to start over everywhere rather than just resetting the active books.

Default local paths:

```text
data/paper_trading.sqlite3
data/paper_trading_memory.json
```

Set `PAPER_TRADING_DB_PATH` to a mounted persistent path when the hosting filesystem is ephemeral, for example:

```bash
PAPER_TRADING_DB_PATH=/mnt/persistent/paper_trading.sqlite3
```

The existing fill history is retained. Existing untagged BUY/SELL fills replay in Legacy / Unassigned and are not reclassified. For an existing account, the allocation migration assigns ₹5,000 to Intraday and the remaining opening capital to Legacy when unclassified fills exist, otherwise to Delivery. Classified historical fills retain their strategy tag. The active strategy book is the main account summary; combined cash, market value, liabilities and P&L are available in a collapsed combined-account section. Each book tab also displays its own starting allocation, cash, free cash, margin excess, positions, P&L and itemised ledger.

The schema migration preserves old fill rows. For already classified Intraday/Delivery fills, the previous generic charges estimate is retained as the brokerage component and missing statutory levies are added once; unclassified Legacy fills retain their previous unitemised charge value. Resetting the paper account clears every book and still requires an explicit confirmation checkbox.

## Tests

Run the focused ledger and risk-control tests:

```bash
pytest -q tests/test_paper_trading.py
python -m compileall -q app.py paper_trading.py
```
