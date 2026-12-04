#!/usr/bin/env python3
"""Compare two frozen-holdout training reports from a matched A/B run.

Both reports must come from the same frozen input snapshot and the same
``--target-session-date`` / ``--holdout-sessions``, so the only remaining
difference is the code ref (recipe). Read-only: writes only the two output
files named by ``--out``.

Usage::

    python scripts/paired_ab_compare.py \
        --old reports/old/training_report.json \
        --new reports/new/training_report.json \
        --out paired_eval \
        --label-old 012921a6 --label-new 75dacb24
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _result(doc: dict[str, Any]) -> dict[str, Any]:
    result = doc.get("result")
    return result if isinstance(result, dict) else doc


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _block(result: dict[str, Any], key: str) -> dict[str, Any]:
    value = result.get(key)
    return value if isinstance(value, dict) else {}


def _metric(result: dict[str, Any]) -> dict[str, Any]:
    auc = _block(result, "holdout_auc")
    trading = _block(result, "holdout_trading")
    ic = _block(result, "holdout_return_ic")
    return {
        "auc_mean": _num(auc.get("mean")),
        "auc_lower": _num(auc.get("lower")),
        "auc_sessions": _num(auc.get("sessions")),
        "hit_rate": _num(trading.get("gross_hit_rate")),
        "net_bps_mean": _num(trading.get("mean_net_bps")),
        "net_bps_lower": _num(trading.get("lower_net_bps")),
        "net_bps_se": _num(trading.get("se_bps")),
        "trades": _num(trading.get("n")),
        "trade_sessions": _num(trading.get("sessions")),
        "coverage": _num(trading.get("coverage")),
        "return_ic_mean": _num(ic.get("mean")),
        "return_ic_lower": _num(ic.get("lower")),
        "holdout_sessions": _num(result.get("holdout_sessions")),
        "cv_sessions": _num(result.get("cv_sessions")),
        "feature_count": _num(result.get("feature_count")),
        "target_mode": result.get("target_mode"),
        "cv_folds_positive": result.get("cv_folds_positive"),
        "verdict": result.get("verdict"),
        "gate": result.get("gate"),
        "by_time_left": result.get("holdout_auc_by_time_left"),
        "by_horizon": result.get("holdout_auc_by_horizon"),
        "brier": _num(result.get("holdout_brier")),
        "brier_baseline": _num(result.get("holdout_brier_baseline")),
    }


HIGHER_IS_BETTER = {
    "auc_mean",
    "auc_lower",
    "hit_rate",
    "net_bps_mean",
    "net_bps_lower",
    "return_ic_mean",
    "return_ic_lower",
}


def _delta(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, old_value in old.items():
        if key in ("by_time_left", "by_horizon", "gate", "target_mode", "verdict", "cv_folds_positive"):
            continue
        new_value = new.get(key)
        old_num, new_num = _num(old_value), _num(new_value)
        if old_num is None or new_num is None:
            continue
        delta = new_num - old_num
        pct = (delta / abs(old_num) * 100.0) if old_num else None
        out[key] = {"old": old_num, "new": new_num, "delta": delta, "pct": pct,
                    "better": ("new" if delta > 0 else "old" if delta < 0 else "tie")
                    if key in HIGHER_IS_BETTER else None}
    for key in ("by_time_left", "by_horizon"):
        old_b, new_b = old.get(key) or {}, new.get(key) or {}
        rows = {}
        for bucket in sorted(set(old_b) | set(new_b)):
            old_mean = _num((old_b.get(bucket) or {}).get("mean"))
            new_mean = _num((new_b.get(bucket) or {}).get("mean"))
            if old_mean is None or new_mean is None:
                continue
            rows[bucket] = {"old": old_mean, "new": new_mean, "delta": new_mean - old_mean,
                            "better": "new" if new_mean > old_mean else "old" if new_mean < old_mean else "tie"}
        if rows:
            out[key] = rows
    return out


def _verdict(delta: dict[str, Any]) -> tuple[str, list[str]]:
    notes: list[str] = []
    auc = delta.get("auc_lower") or delta.get("auc_mean")
    net = delta.get("net_bps_lower") or delta.get("net_bps_mean")
    hit = delta.get("hit_rate")
    auc_better = bool(auc and auc["delta"] > 0)
    net_better = bool(net and net["delta"] > 0)
    hit_better = bool(hit and hit["delta"] > 0)
    if auc_better and net_better:
        verdict = "NEW_BETTER"
    elif not auc_better and not net_better:
        verdict = "OLD_BETTER"
    else:
        verdict = "MIXED"
    if auc and abs(auc["delta"]) < 0.005:
        notes.append("AUC delta is under 0.005; treat it as marginal unless the paired replay confirms it.")
    if net and abs(net["delta"]) < 5.0:
        notes.append("Net-expectancy delta is under 5 bps; treat it as marginal.")
    if auc_better != net_better:
        notes.append("Discrimination and trading expectancy disagree; prefer the head's primary objective.")
    if hit and hit_better != net_better:
        notes.append("Hit rate and net expectancy disagree; net expectancy is the trading-relevant metric.")
    return verdict, notes


def compare(old_doc: dict[str, Any], new_doc: dict[str, Any], *, label_old: str, label_new: str) -> dict[str, Any]:
    old_result, new_result = _result(old_doc), _result(new_doc)
    old_metric, new_metric = _metric(old_result), _metric(new_result)
    delta = _delta(old_metric, new_metric)
    verdict, notes = _verdict(delta)
    return {
        "label_old": label_old,
        "label_new": label_new,
        "old": {"trained_through": old_doc.get("trained_through"), **old_metric},
        "new": {"trained_through": new_doc.get("trained_through"), **new_metric},
        "delta": delta,
        "verdict": verdict,
        "notes": notes,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown(doc: dict[str, Any]) -> str:
    old, new, delta = doc["old"], doc["new"], doc["delta"]
    lines = [
        f"# Paired champion A/B: {doc['label_old']} → {doc['label_new']}",
        "",
        f"**Verdict: {doc['verdict']}**",
        "",
        "| Metric | Old | New | Delta | Better |",
        "|---|---:|---:|---:|---|",
    ]
    rows = [
        ("Holdout AUC (mean)", "auc_mean"),
        ("Holdout AUC (lower)", "auc_lower"),
        ("Hit rate", "hit_rate"),
        ("Net expectancy (bps)", "net_bps_mean"),
        ("Net expectancy lower (bps)", "net_bps_lower"),
        ("Trades", "trades"),
        ("Coverage", "coverage"),
        ("Return IC (mean)", "return_ic_mean"),
        ("Return IC (lower)", "return_ic_lower"),
    ]
    for title, key in rows:
        row = delta.get(key)
        if not row:
            continue
        lines.append(
            f"| {title} | {_fmt(row['old'])} | {_fmt(row['new'])} | {row['delta']:+.4f} | {row.get('better') or ''} |"
        )
    for bucket_key, title in (("by_time_left", "AUC by time left"), ("by_horizon", "AUC by horizon")):
        buckets = delta.get(bucket_key)
        if not buckets:
            continue
        lines += ["", f"**{title}**", "", "| Bucket | Old | New | Delta | Better |", "|---|---:|---:|---:|---|"]
        for bucket, row in buckets.items():
            lines.append(
                f"| {bucket} | {_fmt(row['old'])} | {_fmt(row['new'])} | {row['delta']:+.4f} | {row['better']} |"
            )
    lines += [
        "",
        f"- Old verdict: {old.get('verdict')} (gate: `{json.dumps(old.get('gate'), sort_keys=True)}`)",
        f"- New verdict: {new.get('verdict')} (gate: `{json.dumps(new.get('gate'), sort_keys=True)}`)",
        f"- Holdout sessions: old {old.get('holdout_sessions')}, new {new.get('holdout_sessions')}",
    ]
    if doc.get("notes"):
        lines += ["", "**Notes**"] + [f"- {note}" for note in doc["notes"]]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", required=True, help="Old-ref training_report.json")
    ap.add_argument("--new", required=True, help="New-ref training_report.json")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--label-old", default="old")
    ap.add_argument("--label-new", default="new")
    args = ap.parse_args(argv)

    old_doc = json.loads(Path(args.old).read_text(encoding="utf-8"))
    new_doc = json.loads(Path(args.new).read_text(encoding="utf-8"))
    doc = compare(old_doc, new_doc, label_old=args.label_old, label_new=args.label_new)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    (out / "summary.md").write_text(_markdown(doc), encoding="utf-8")
    print(_markdown(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
