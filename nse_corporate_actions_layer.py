#!/usr/bin/env python3
"""Official NSE Corporate Actions ingestion, parsing, and cash-equity adjustment layer.

Builds a point-in-time-safe corporate-actions table (equities + SME) and
produces a split/bonus/dividend-adjusted cash-equity research panel on top of
the identity-preserved NSE cash master without modifying the master itself.
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import requests

NSE_HOME = "https://www.nseindia.com/"
CA_API = "https://www.nseindia.com/api/corporates-corporateActions"

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "data" / "nse_official"
DEFAULT_CASH_MASTER = DEFAULT_CACHE_DIR / "ALL_NSE_CASH_HISTORY_2016_2026_IDENTITY_PRESERVED.parquet"
DEFAULT_CA_RAW_PATH = DEFAULT_CACHE_DIR / "nse_corporate_actions_2016_20260506.parquet"
DEFAULT_ADJUSTED_OUT = DEFAULT_CACHE_DIR / "ALL_NSE_CASH_EQUITY_ADJUSTED_2016_20260506.parquet"

RESEARCH_SERIES = ("EQ", "BE", "BZ", "SM", "ST", "SZ")
SERIES_PRIORITY = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4, "SZ": 5}

# Regexes for parsing NSE corporate action `subject` strings.
_SPLIT_FV_RE = re.compile(
    r"(?:face\s*value\s*split|fv\s*splt|sub[-\s]*division|consolidation)"
    r".*?(?:from|frm)\s+(?:rs\.?|re\.?|inr)?\s*(\d+(?:\.\d+)?)\s*/?-?.*?\bto\b\s*(?:rs\.?|re\.?|inr)?\s*(\d+(?:\.\d+)?)",
    re.I,
)
_SPLIT_FV_NODASH_RE = re.compile(
    r"(?:consolidation|face\s*value\s*split|fv\s*splt|sub[-\s]*division)"
    r".*?(?:rs\.?|re\.?|inr)\s*(\d+(?:\.\d+)?)\s*(?:/-)?\s*\bto\b\s*(?:rs\.?|re\.?|inr)\s*(\d+(?:\.\d+)?)",
    re.I,
)
_SPLIT_RATIO_RE = re.compile(
    r"(?:face\s*value\s*split|fv\s*splt|sub[-\s]*division|split).*?\b(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\b",
    re.I,
)
_BONUS_RE = re.compile(
    r"\bbonus\b(?![^/]*\b(?:debenture|ncrps|ncd|preference|pref|warrant)s?\b)[^0-9]*?(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)",
    re.I,
)
_DIV_WORD = r"\b(?:div(?:idend|dend|ided)?)\b"
_DIV_RE = re.compile(
    rf"{_DIV_WORD}[^0-9/]*?(?:rs\.?|re\.?|inr)\s*[-:]?\s*(\d+(?:\.\.+\d+|\.\d+)?)\s*(?:per\s*(?:share|unit)|/-)?",
    re.I,
)
_DIV_ALT_RE = re.compile(
    rf"{_DIV_WORD}\s*[-:@]?\s*(?:s\s+)?(\d+(?:\.\d+)?)\s*(?:per\s*(?:share|unit)|/-)",
    re.I,
)
_DEMERGER_RE = re.compile(
    r"\b(?:demerger|spin[-\s]*off|de-merger|scheme\s+of\s+ar+angement)\b",
    re.I,
)
_NON_EQUITY_BONUS_RE = re.compile(
    r"\b(?:debenture|ncrps|ncd|preference|pref|warrant)s?\b",
    re.I,
)
_RIGHTS_RE = re.compile(r"\brights?\b", re.I)

# Verified SME->Mainboard migration splits/bonuses omitted by NSE's live CA endpoint.
MANUAL_CA_OVERRIDES: tuple[dict[str, Any], ...] = (
    {
        "symbol": "JSLL",
        "series": "SM",
        "isin": "INE0J5801029",
        "ex_date": "2025-06-12",
        "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share",
    },
    {
        "symbol": "GICL",
        "series": "SM",
        "isin": "INE947T01022",
        "ex_date": "2025-10-15",
        "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 5/- Per Share",
    },
    {
        "symbol": "GICL",
        "series": "SM",
        "isin": "INE947T01022",
        "ex_date": "2025-10-15",
        "subject": "Bonus 1:1",
    },
    {
        "symbol": "KEERTI",
        "series": "EQ",
        "isin": "INE586X01012",
        "ex_date": "2020-07-01",
        "subject": "Bonus 21:10",
    },
    {
        "symbol": "NANDANI",
        "series": "EQ",
        "isin": "INE696V01013",
        "ex_date": "2019-04-30",
        "subject": "Bonus 3:2",
    },
    {
        "symbol": "SILLYMONKS",
        "series": "EQ",
        "isin": "INE203Y01012",
        "ex_date": "2020-02-19",
        "subject": "Bonus 6:5",
    },
    {
        "symbol": "CCAVENUE",
        "series": "EQ",
        "isin": "INE483S01020",
        "ex_date": "2026-10-13",
        "subject": "Consolidation Of Equity Shares From Re 1 Per Share To Rs 10 Per Share",
    },
)


def _nse_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/134 Safari/537.36",
        "Accept": "application/json,text/plain,*/*",
        "Accept-Language": "en-GB,en-US;q=0.9,en;q=0.8",
        "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-actions",
        "X-Requested-With": "XMLHttpRequest",
        "Connection": "keep-alive",
    })
    for attempt in range(4):
        try:
            r = s.get(NSE_HOME, timeout=20)
            if r.status_code in (200, 403):
                return s
        except Exception:
            pass
        time.sleep(1.5 * (attempt + 1))
    return s


def _fetch_ca_chunk(
    s: requests.Session,
    index_name: str,
    start: date,
    end: date,
) -> list[dict[str, Any]]:
    params = {
        "index": index_name,
        "from_date": start.strftime("%d-%m-%Y"),
        "to_date": end.strftime("%d-%m-%Y"),
    }
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            r = s.get(CA_API, params=params, timeout=45)
            if r.status_code == 200:
                payload = r.json()
                if isinstance(payload, list):
                    return [x for x in payload if isinstance(x, dict)]
                if isinstance(payload, dict):
                    for k in ("data", "records", "results", "items"):
                        if isinstance(payload.get(k), list):
                            return [x for x in payload[k] if isinstance(x, dict)]
                return []
            if r.status_code in (401, 403, 429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {r.status_code}")
                time.sleep(min(12.0, 1.5 * (attempt + 1)))
                if r.status_code in (401, 403):
                    try:
                        s.get(NSE_HOME, timeout=15)
                    except Exception:
                        pass
                continue
            r.raise_for_status()
        except Exception as exc:
            last_err = exc
            time.sleep(min(12.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Failed NSE CA chunk ({index_name}) {start}..{end}: {last_err}")


def fetch_all_nse_corporate_actions(
    start: date = date(2016, 1, 1),
    end: date = date(2026, 5, 6),
    *,
    indices: tuple[str, ...] = ("equities", "sme"),
    sleep_seconds: float = 0.2,
) -> pd.DataFrame:
    """Fetch official NSE corporate actions (equities + sme) in quarterly chunks."""
    s = _nse_session()
    rows: list[dict[str, Any]] = []
    for index_name in indices:
        cur = start
        while cur <= end:
            nxt = min(end, cur + timedelta(days=90))
            chunk = _fetch_ca_chunk(s, index_name, cur, nxt)
            for rec in chunk:
                rec["_ca_index"] = index_name
            rows.extend(chunk)
            print(f"CA fetch [{index_name}] {cur}..{nxt}: {len(chunk)} rows", flush=True)
            cur = nxt + timedelta(days=1)
            if cur <= end and sleep_seconds > 0:
                time.sleep(sleep_seconds)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "symbol": df.get("symbol", "").astype(str).str.strip().str.upper(),
        "series": df.get("series", "").astype(str).str.strip().str.upper(),
        "isin": df.get("isin", "").astype(str).str.strip().str.upper(),
        "company": df.get("comp", "").astype(str).str.strip(),
        "ex_date": pd.to_datetime(df.get("exDate"), format="%d-%b-%Y", errors="coerce").dt.normalize(),
        "rec_date": pd.to_datetime(df.get("recDate"), format="%d-%b-%Y", errors="coerce").dt.normalize(),
        "face_val": pd.to_numeric(df.get("faceVal"), errors="coerce"),
        "subject": df.get("subject", "").astype(str).str.strip(),
        "ca_index": df.get("_ca_index", "").astype(str).str.strip(),
    })
    if out["ex_date"].isna().any():
        alt = pd.to_datetime(df.get("exDate"), errors="coerce", dayfirst=True).dt.normalize()
        out["ex_date"] = out["ex_date"].fillna(alt)

    out = out.dropna(subset=["symbol", "ex_date"]).copy()
    out = out[out["ex_date"] <= pd.Timestamp(end)].copy()
    out = out.drop_duplicates(subset=["symbol", "series", "isin", "ex_date", "subject"]).reset_index(drop=True)
    return out


def parse_corporate_action_subject(subject: str) -> dict[str, Any]:
    """Parse one NSE corporate action subject string into structured adjustment factors."""
    text = re.sub(r"\s+", " ", str(subject or "")).strip()
    # Fix missing space after 'Rs.' / 'Re.' on leading-zero decimals (e.g., 'Rs.0125' -> 'Rs 0.125').
    text = re.sub(r"\b(rs|re)\.0(\d+)", r"\1 0.\2", text, flags=re.I)
    split_factor = 1.0
    bonus_factor = 1.0
    dividend_cash = 0.0
    is_demerger = bool(_DEMERGER_RE.search(text)) and not bool(_NON_EQUITY_BONUS_RE.search(text))
    is_rights = bool(_RIGHTS_RE.search(text))

    m_fv = _SPLIT_FV_RE.search(text) or _SPLIT_FV_NODASH_RE.search(text)
    if m_fv:
        old_fv = float(m_fv.group(1))
        new_fv = float(m_fv.group(2))
        if old_fv > 0 and new_fv > 0:
            split_factor *= old_fv / new_fv
    else:
        m_sr = _SPLIT_RATIO_RE.search(text)
        if m_sr:
            a, b = float(m_sr.group(1)), float(m_sr.group(2))
            if a > 0 and b > 0:
                split_factor *= a / b

    m_bon = _BONUS_RE.search(text)
    if m_bon:
        new_shares = float(m_bon.group(1))
        held_shares = float(m_bon.group(2))
        if new_shares > 0 and held_shares > 0:
            bonus_factor *= 1.0 + (new_shares / held_shares)

    for m_div in _DIV_RE.finditer(text):
        raw_num = m_div.group(1).replace("..", ".")
        try:
            dividend_cash += float(raw_num)
        except ValueError:
            pass
    if dividend_cash == 0.0:
        for m_div in _DIV_ALT_RE.finditer(text):
            try:
                dividend_cash += float(m_div.group(1))
            except ValueError:
                pass

    tags = []
    if abs(split_factor - 1.0) > 1e-9:
        tags.append("SPLIT")
    if abs(bonus_factor - 1.0) > 1e-9:
        tags.append("BONUS")
    if dividend_cash > 0:
        tags.append("DIVIDEND")
    if is_demerger:
        tags.append("DEMERGER")
    if is_rights:
        tags.append("RIGHTS")

    return {
        "split_factor": split_factor,
        "bonus_factor": bonus_factor,
        "dividend_cash": dividend_cash,
        "is_demerger": is_demerger,
        "is_rights": is_rights,
        "action_types": "|".join(tags) if tags else "OTHER",
    }


def build_continuity_table(
    cash_master: Path = DEFAULT_CASH_MASTER,
    max_date: date = date(2026, 5, 6),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load canonical cash-equity rows (INE%01%, RESEARCH_SERIES) and assign security_uid."""
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    p_sql = str(cash_master).replace("'", "''")
    d_sql = max_date.isoformat()

    pairs = con.execute(
        f"""
        SELECT DISTINCT
            UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
            UPPER(TRIM(CAST(isin AS VARCHAR))) AS isin,
            SUBSTR(UPPER(TRIM(CAST(isin AS VARCHAR))), 1, 9) AS isin9,
            MIN(CAST(TRY_CAST(date AS DATE) AS DATE)) AS dmin,
            MAX(CAST(TRY_CAST(date AS DATE) AS DATE)) AS dmax
        FROM read_parquet('{p_sql}')
        WHERE TRY_CAST(date AS DATE) <= DATE '{d_sql}'
          AND UPPER(TRIM(CAST(series AS VARCHAR))) IN ('EQ','BE','BZ','SM','ST','SZ')
          AND UPPER(TRIM(CAST(isin AS VARCHAR))) LIKE 'INE%'
          AND SUBSTR(UPPER(TRIM(CAST(isin AS VARCHAR))), 8, 2) = '01'
          AND TRY_CAST(close AS DOUBLE) > 0
        GROUP BY 1, 2, 3
        """
    ).df()

    parent = list(range(len(pairs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_isin: dict[str, int] = {}
    by_sym9: dict[tuple[str, str], int] = {}
    for idx, row in pairs.iterrows():
        isin = str(row["isin"])
        if isin in by_isin:
            union(idx, by_isin[isin])
        else:
            by_isin[isin] = idx
        key = (str(row["symbol"]), str(row["isin9"]))
        if key in by_sym9:
            union(idx, by_sym9[key])
        else:
            by_sym9[key] = idx

    pairs["component"] = [find(i) for i in range(len(pairs))]
    latest = (
        pairs.sort_values(["dmax", "isin", "symbol"])
        .groupby("component", as_index=False)
        .last()[["component", "symbol", "isin9"]]
        .rename(columns={"symbol": "canonical_symbol", "isin9": "canonical_isin9"})
    )
    latest["security_uid"] = latest["canonical_isin9"] + "_" + latest["canonical_symbol"]
    pairs = pairs.merge(latest[["component", "security_uid", "canonical_symbol"]], on="component", how="left")

    con.register("uid_map_df", pairs[["symbol", "isin", "security_uid", "canonical_symbol"]])
    cash = con.execute(
        f"""
        WITH eligible AS (
            SELECT
                m.security_uid,
                m.canonical_symbol,
                UPPER(TRIM(CAST(t.symbol AS VARCHAR))) AS symbol,
                CAST(TRY_CAST(t.date AS DATE) AS DATE) AS date,
                UPPER(TRIM(CAST(t.series AS VARCHAR))) AS series,
                UPPER(TRIM(CAST(t.isin AS VARCHAR))) AS isin,
                t.economic_security_id,
                t.listing_id,
                CAST(t.open AS DOUBLE) AS open,
                CAST(t.high AS DOUBLE) AS high,
                CAST(t.low AS DOUBLE) AS low,
                CAST(t.close AS DOUBLE) AS close,
                CAST(t.last AS DOUBLE) AS last,
                CAST(t.prev_close AS DOUBLE) AS prev_close,
                CAST(t.research_price AS DOUBLE) AS research_price,
                CAST(t.volume AS DOUBLE) AS volume,
                CAST(t.traded_value AS DOUBLE) AS traded_value,
                CAST(t.num_trades AS DOUBLE) AS num_trades,
                CASE UPPER(TRIM(CAST(t.series AS VARCHAR)))
                    WHEN 'EQ' THEN 0
                    WHEN 'BE' THEN 1
                    WHEN 'BZ' THEN 2
                    WHEN 'SM' THEN 3
                    WHEN 'ST' THEN 4
                    WHEN 'SZ' THEN 5
                    ELSE 99
                END AS series_priority
            FROM read_parquet('{p_sql}') t
            JOIN uid_map_df m
              ON UPPER(TRIM(CAST(t.symbol AS VARCHAR))) = m.symbol
             AND UPPER(TRIM(CAST(t.isin AS VARCHAR))) = m.isin
            WHERE TRY_CAST(t.date AS DATE) <= DATE '{d_sql}'
              AND UPPER(TRIM(CAST(t.series AS VARCHAR))) IN ('EQ','BE','BZ','SM','ST','SZ')
              AND TRY_CAST(t.close AS DOUBLE) > 0
        )
        SELECT * EXCLUDE (series_priority)
        FROM eligible
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY security_uid, date
            ORDER BY series_priority ASC, CAST(listing_id AS VARCHAR) ASC
        ) = 1
        ORDER BY security_uid, date
        """
    ).df()
    con.close()
    cash["date"] = pd.to_datetime(cash["date"]).dt.normalize()
    return cash, pairs


def map_ca_to_security_uid(
    ca: pd.DataFrame,
    uid_pairs: pd.DataFrame,
    *,
    include_manual_overrides: bool = True,
) -> pd.DataFrame:
    """Attach canonical security_uid to each parsed corporate action row."""
    base = ca.reset_index(drop=True).copy()
    if include_manual_overrides and MANUAL_CA_OVERRIDES:
        ov = pd.DataFrame(MANUAL_CA_OVERRIDES)
        ov["ex_date"] = pd.to_datetime(ov["ex_date"]).dt.normalize()
        if not base.empty and "ex_date" in base.columns:
            max_ex = pd.to_datetime(base["ex_date"]).max()
            if pd.notna(max_ex):
                ov = ov[ov["ex_date"] <= max_ex]
        base = pd.concat([base, ov], ignore_index=True)

    parsed = base["subject"].apply(parse_corporate_action_subject).apply(pd.Series)
    work = pd.concat([base, parsed], axis=1)
    work = work[work["action_types"] != "OTHER"].copy()

    # Priority: exact isin -> exact symbol -> unambiguous 9-char isin prefix
    isin_to_uid = uid_pairs.drop_duplicates("isin").set_index("isin")["security_uid"].to_dict()
    sym_to_uid = (
        uid_pairs.sort_values("dmax")
        .drop_duplicates("symbol", keep="last")
        .set_index("symbol")["security_uid"]
        .to_dict()
    )
    isin9_counts = uid_pairs.groupby("isin9")["security_uid"].nunique()
    unique_isin9 = set(isin9_counts[isin9_counts == 1].index)
    isin9_to_uid = (
        uid_pairs[uid_pairs["isin9"].isin(unique_isin9)]
        .drop_duplicates("isin9")
        .set_index("isin9")["security_uid"]
        .to_dict()
    )

    uids = []
    for sym, isin in zip(work["symbol"], work["isin"]):
        uid = isin_to_uid.get(isin)
        if uid is None:
            uid = sym_to_uid.get(sym)
        if uid is None and isinstance(isin, str) and len(isin) >= 9:
            uid = isin9_to_uid.get(isin[:9])
        uids.append(uid)

    work["security_uid"] = uids
    work = work.dropna(subset=["security_uid"]).copy()
    # Deduplicate identical CA records across equities/sme indices or revised subjects
    work = work.drop_duplicates(
        subset=["security_uid", "ex_date", "split_factor", "bonus_factor", "dividend_cash", "is_demerger", "is_rights"]
    ).reset_index(drop=True)
    return work


def apply_corporate_actions(cash: pd.DataFrame, ca_mapped: pd.DataFrame) -> pd.DataFrame:
    """Attach ex-date events to first traded session >= ex_date and compute adjusted series."""
    df = cash.sort_values(["security_uid", "date"]).reset_index(drop=True)
    df["prev_trade_date"] = df.groupby("security_uid")["date"].shift(1)

    # Match each CA row to the first traded row of that security_uid with prev_trade_date < ex_date <= date.
    # For efficiency, use DuckDB ASOF-style / range join on (security_uid, prev_trade_date < ex_date <= date).
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    con.register(
        "trades_win",
        df[["security_uid", "date", "prev_trade_date"]].dropna(subset=["prev_trade_date"]),
    )
    con.register(
        "ca_events",
        ca_mapped[
            [
                "security_uid",
                "ex_date",
                "split_factor",
                "bonus_factor",
                "dividend_cash",
                "is_demerger",
                "is_rights",
            ]
        ],
    )
    matched = con.execute(
        """
        WITH linked AS (
            SELECT
                c.security_uid,
                c.ex_date,
                MIN(t.date) AS eff_date,
                ANY_VALUE(c.split_factor) AS split_factor,
                ANY_VALUE(c.bonus_factor) AS bonus_factor,
                ANY_VALUE(c.dividend_cash) AS dividend_cash,
                BOOL_OR(c.is_demerger) AS is_demerger,
                BOOL_OR(c.is_rights) AS is_rights
            FROM ca_events c
            JOIN trades_win t
              ON c.security_uid = t.security_uid
             AND t.prev_trade_date < c.ex_date
             AND c.ex_date <= t.date
            GROUP BY c.security_uid, c.ex_date, c.split_factor, c.bonus_factor, c.dividend_cash
        )
        SELECT
            security_uid,
            eff_date AS date,
            PRODUCT(split_factor * bonus_factor) AS ca_split_bonus_factor,
            SUM(dividend_cash) AS ca_dividend_cash,
            BOOL_OR(is_demerger) AS is_demerger_ex,
            BOOL_OR(is_rights) AS is_rights_ex
        FROM linked
        GROUP BY security_uid, eff_date
        """
    ).df()
    con.close()

    matched["date"] = pd.to_datetime(matched["date"]).dt.normalize()
    df = df.merge(matched, on=["security_uid", "date"], how="left")
    df["ca_split_bonus_factor"] = df["ca_split_bonus_factor"].fillna(1.0).astype(float)
    df["ca_dividend_cash"] = df["ca_dividend_cash"].fillna(0.0).astype(float)
    df["is_demerger_ex"] = df["is_demerger_ex"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    df["is_rights_ex"] = df["is_rights_ex"].astype("boolean").fillna(False).to_numpy(dtype=bool)

    # Backward cumulative split/bonus factor: adj_factor[t] = prod_{tau > t} (1 / factor[tau]).
    # Computed cleanly via reverse cumulative product of (1 / factor) shifted by 1 within each security_uid.
    df["_inv_f"] = 1.0 / df["ca_split_bonus_factor"]
    # Reverse within group, cumprod, shift forward in reverse (= shift(-1) in forward order)
    rev_cum = df.iloc[::-1].groupby("security_uid")["_inv_f"].cumprod().iloc[::-1]
    df["adj_factor"] = rev_cum.groupby(df["security_uid"]).shift(-1).fillna(1.0)

    for col in ("open", "high", "low", "close", "research_price"):
        df[f"adj_{col}"] = df[col] * df["adj_factor"]
    df["adj_volume"] = df["volume"] / df["adj_factor"]

    prev_adj_close = df.groupby("security_uid")["adj_close"].shift(1)
    df["ret_raw"] = df["close"] / df.groupby("security_uid")["close"].shift(1) - 1.0
    df["ret_split_adj"] = df["adj_close"] / prev_adj_close - 1.0
    df["ret_total"] = (df["adj_close"] + df["ca_dividend_cash"] * df["adj_factor"]) / prev_adj_close - 1.0

    df["prev_trade_gap_days"] = (df["date"] - df["prev_trade_date"]).dt.days.astype(float)
    df["adv_20d_inr"] = df.groupby("security_uid")["traded_value"].transform(
        lambda s: s.rolling(20, min_periods=5).mean()
    )
    df["is_return_clean"] = (
        df["prev_trade_gap_days"].le(21).fillna(False).to_numpy(dtype=bool)
        & (~df["is_demerger_ex"])
        & (~df["is_rights_ex"])
    )

    # Clean up helper column
    df = df.drop(columns=["_inv_f", "prev_trade_date"])
    return df


def adjust_swing_history(panel: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Rebuild affected features from raw snapshots without changing exchange quotes.

    The basis is common only for ratios and forward labels. Price floors and
    actual quotes remain in each session's units. No price-derived event guesses.
    """
    from colab_build_all_nse_delivery_multifactor_candidate import add_features

    if panel.empty or actions.empty:
        return panel.copy()
    out = panel.reset_index(drop=True).copy()
    if "date" not in out:
        out["date"] = pd.to_datetime(out["decision_timestamp"], utc=True).dt.tz_convert("Asia/Kolkata").dt.date
    dates = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    symbols = out["symbol"].astype(str).str.strip().str.upper()
    if dates.isna().any() or pd.DataFrame({"symbol": symbols, "date": dates}).duplicated().any():
        raise ValueError("Swing history needs one row per security and session")
    events = pd.concat([actions, pd.DataFrame(MANUAL_CA_OVERRIDES)], ignore_index=True)
    events["symbol"] = events["symbol"].astype(str).str.strip().str.upper()
    events["ex_date"] = pd.to_datetime(events["ex_date"], format="mixed").dt.tz_localize(None).dt.normalize()
    events = events[events["ex_date"].between(dates.min(), dates.max()) & events.symbol.isin(symbols)]
    if events.empty:
        return panel.copy()

    # One record can cover both a split and a bonus. Deduplicate each leg
    # independently across the NSE equity and SME feeds.
    parts = events["subject"].map(parse_corporate_action_subject).apply(pd.Series)
    unknown = events["subject"].str.contains(
        r"\b(?:bonus|split|splt|sub[- ]?division|consolidation)\b", case=False, na=False
    ) & (parts["split_factor"] == 1) & (parts["bonus_factor"] == 1)
    parts["review"] = unknown | parts["is_rights"] | parts["is_demerger"]
    events = events.join(parts)
    events = events[(events["split_factor"] != 1) | (events["bonus_factor"] != 1) | events["review"]]
    out["ca_split_bonus_factor"] = 1.0
    out["ca_review"] = False
    out["ca_last_ex_date"] = pd.NaT
    isin_col = next((c for c in ("ISIN", "isin") if c in out), None)
    by_symbol = dates.groupby(symbols, sort=False).groups
    for (sym, ex_date), rows in events.groupby(["symbol", "ex_date"]):
        sessions = dates.loc[by_symbol[sym]].sort_values()
        pos = sessions.searchsorted(ex_date)
        if pos == len(sessions):
            continue
        first = sessions.index[pos]
        # A split may change the ISIN suffix, but must not cross issuers.
        ids = rows["isin"].dropna().astype(str).str.upper().str[:9]
        local_id = str(out.at[first, isin_col]).upper() if isin_col else ""
        mismatch = len(local_id) >= 9 and not ids[ids.str.len() == 9].eq(local_id[:9]).all()
        split = rows.loc[rows.split_factor != 1, "split_factor"].unique()
        bonus = rows.loc[rows.bonus_factor != 1, "bonus_factor"].unique()
        out.loc[sessions.index[pos:], "ca_last_ex_date"] = ex_date
        if mismatch or rows.review.any() or len(split) > 1 or len(bonus) > 1:
            out.loc[sessions.index[pos:pos + 60], "ca_review"] = True
        elif pos:
            out.at[first, "ca_split_bonus_factor"] *= float(split.prod() * bonus.prod())

    if not out["ca_last_ex_date"].notna().any():
        return panel.copy()
    # Factor on the effective session applies only to earlier bars. Two
    # adjustments in a holding period must compound, including suspensions.
    ordered = out.loc[dates.sort_values(kind="stable").index, "ca_split_bonus_factor"]
    rev = ordered.iloc[::-1].groupby(symbols, sort=False).cumprod().iloc[::-1]
    scale = (ordered / rev).reindex(out.index)
    for col in ("open", "high", "low", "close"):
        out["adj_" + col] = out[col] * scale
    out["adj_volume"] = out["volume"] / scale
    if "delivery_qty" in out:
        out["adj_delivery_qty"] = out["delivery_qty"] / scale

    changed = symbols[out.ca_split_bonus_factor != 1].unique()
    for sym in changed:
        ix = dates.loc[by_symbol[sym]].sort_values().index
        g = out.loc[ix].copy()
        for col in ("open", "high", "low", "close", "volume", "delivery_qty"):
            if "adj_" + col in g:
                g[col] = g["adj_" + col]
        z = add_features(g)
        after = g.ca_split_bonus_factor.ne(1).cummax()
        first = int(after.to_numpy().argmax())
        # Seed Wilder ATR with the last stored, unaffected value so a short
        # serving window does not reset its history on the ex-date.
        if first and "atr14" in g and pd.notna(g.atr14.iloc[first - 1]):
            prev = g.close.shift()
            tr = pd.concat([g.high - g.low, (g.high - prev).abs(), (g.low - prev).abs()], axis=1).max(axis=1)
            tr.iloc[first - 1] = g.atr14.iloc[first - 1] * scale.loc[ix[first - 1]]
            z["atr14"] = tr.iloc[first - 1:].ewm(alpha=1/14, adjust=False).mean()
        z["atr14"] /= scale.loc[ix]
        for lag in (1, 6, 12):
            market = f"market_ret_{lag}"
            if market in g:
                z[f"relative_ret_{lag}"] = z[f"ret_{lag}"] - g[market]
        cols = [
            "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48", "rsi14", "atr14",
            "ma20_ratio", "ma50_ratio", "volume_ratio", "volume_z20",
            "delivery_qty_ratio20", "delivery_qty_z20",
        ]
        cols += [f"relative_ret_{n}" for n in (1, 6, 12) if f"market_ret_{n}" in g]
        out.loc[ix[after], cols] = z.loc[ix[after], cols]
    out.index = panel.index
    return out


def compute_multiweek_forward_returns(
    adj_df: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (5, 10, 20),
    max_gap_days: int = 21,
) -> pd.DataFrame:
    """Compute h-session compounded total returns masked across demergers, rights, or large gaps."""
    out = adj_df.sort_values(["security_uid", "date"]).reset_index(drop=True).copy()
    step_clean = (
        out["prev_trade_gap_days"].le(max_gap_days).fillna(False).to_numpy(dtype=bool)
        & (~out["is_demerger_ex"].astype(bool))
        & (~out["is_rights_ex"].astype(bool))
        & out["ret_total"].notna().to_numpy(dtype=bool)
    )
    out["_step_clean"] = step_clean
    out["_log_1p_ret"] = np.where(step_clean, np.log1p(out["ret_total"].clip(lower=-0.999999)), np.nan)

    for h in horizons:
        # Forward sum over (t+1 .. t+h] via reversed rolling sum shifted back
        rev_sum = (
            out.iloc[::-1]
            .groupby("security_uid", sort=False)["_log_1p_ret"]
            .rolling(h, min_periods=h)
            .sum()
            .reset_index(level=0, drop=True)
            .reindex(out.index)
        )
        fwd_log = rev_sum.groupby(out["security_uid"], sort=False).shift(-1)
        out[f"fwd_ret_{h}d"] = np.expm1(fwd_log)

    out = out.drop(columns=["_step_clean", "_log_1p_ret"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-ca", action="store_true", help="Fetch NSE CA archive (equities + sme)")
    ap.add_argument("--build-adjusted", action="store_true", help="Build adjusted cash-equity parquet")
    ap.add_argument("--max-date", default="2026-05-06")
    args = ap.parse_args()

    max_d = date.fromisoformat(args.max_date)
    if args.fetch_ca or not DEFAULT_CA_RAW_PATH.exists():
        ca = fetch_all_nse_corporate_actions(date(2016, 1, 1), max_d)
        DEFAULT_CA_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        ca.to_parquet(DEFAULT_CA_RAW_PATH, index=False)
        print(f"Saved CA raw archive: {DEFAULT_CA_RAW_PATH} rows={len(ca):,}", flush=True)

    if args.build_adjusted:
        ca = pd.read_parquet(DEFAULT_CA_RAW_PATH)
        cash, uid_pairs = build_continuity_table(DEFAULT_CASH_MASTER, max_d)
        ca_mapped = map_ca_to_security_uid(ca, uid_pairs)
        adj = apply_corporate_actions(cash, ca_mapped)
        adj.to_parquet(DEFAULT_ADJUSTED_OUT, index=False)
        print(f"Saved adjusted cash equity: {DEFAULT_ADJUSTED_OUT} rows={len(adj):,}", flush=True)


if __name__ == "__main__":
    main()
