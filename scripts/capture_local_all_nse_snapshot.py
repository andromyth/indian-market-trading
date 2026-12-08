#!/usr/bin/env python3
"""On-demand local ALL-NSE 5m capture command for fresh clones without Drive."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from local_capture import DEFAULT_CAPTURE_SYMBOLS, LOCAL_CAPTURE_DIR, run_local_capture


def main() -> None:
    ap = argparse.ArgumentParser(description="Run an on-demand local 5m capture + model inference")
    ap.add_argument("--symbols", nargs="+", default=DEFAULT_CAPTURE_SYMBOLS)
    ap.add_argument("--period", default="10d")
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--out-dir", default=str(LOCAL_CAPTURE_DIR))
    ap.add_argument("--fixture", action="store_true", help="Write as a sample fixture capture")
    args = ap.parse_args()
    result = run_local_capture(
        symbols=args.symbols,
        out_dir=Path(args.out_dir),
        period=args.period,
        interval=args.interval,
        is_fixture=bool(args.fixture),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
