"""
Paper Trading Performance Tracker
=================================
Reads dated inference records from files/inference/records/,
looks up actual returns for picks where the hold period has elapsed,
and saves a running P&L log.

Assumes perfect execution: buy Monday close, hold 10 days, sell at close.

Usage:
  python scripts/track_performance.py              # Update tracker
  python scripts/track_performance.py --force      # Re-evaluate all records

Output:
  files/inference/pnl_tracker.csv
"""

import argparse
import re
import sys
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FILES_DIR = REPO_ROOT / "files"
RECORDS_DIR = FILES_DIR / "inference" / "records"
TRACKER_PATH = FILES_DIR / "inference" / "pnl_tracker.csv"


def parse_record(filepath):
    """Parse a dated inference markdown record into structured data."""
    text = filepath.read_text(encoding="utf-8")
    fname = filepath.stem  # e.g. 2026-04-01_10d
    parts = fname.split("_")
    date_str = parts[0]
    horizon_str = parts[1] if len(parts) > 1 else "10d"
    horizon = int(horizon_str.replace("d", ""))
    record_date = pd.Timestamp(date_str)

    picks = []

    # Parse long stocks
    long_section = False
    short_section = False
    for line in text.split("\n"):
        if "## Long" in line:
            long_section = True
            short_section = False
            continue
        if "## Short" in line:
            long_section = False
            short_section = True
            continue
        if line.startswith("## ") and "Long" not in line and "Short" not in line:
            long_section = False
            short_section = False
            continue

        # Parse table rows: | # | **TICKER** | Sector | Price | Score | ...
        if (long_section or short_section) and line.startswith("|") and "---" not in line and "#" not in line:
            cols = [c.strip() for c in line.split("|")]
            cols = [c for c in cols if c]  # Remove empty strings
            if len(cols) >= 5:
                try:
                    rank = int(cols[0])
                except (ValueError, IndexError):
                    continue
                ticker = cols[1].replace("**", "").strip()
                try:
                    # Price is in column 3 (after sector)
                    price_str = cols[3].replace("$", "").replace(",", "").strip()
                    entry_price = float(price_str)
                except (ValueError, IndexError):
                    entry_price = np.nan
                try:
                    score = float(cols[4])
                except (ValueError, IndexError):
                    score = np.nan

                side = "LONG" if long_section else "SHORT"
                picks.append({
                    "record_date": record_date,
                    "horizon": horizon,
                    "ticker": ticker,
                    "side": side,
                    "entry_price": entry_price,
                    "predicted_score": score,
                    "rank": rank,
                })

    return picks


def _safe_yf_download(tickers, start, end):
    """
    Download close prices from yfinance, handling MultiIndex formats robustly.

    yfinance v2 returns MultiIndex columns as (Price, Ticker) — e.g. ("Close", "AAPL").
    Single-ticker downloads return flat columns like "Close".
    This function normalizes both cases to a DataFrame with ticker columns.
    """
    import yfinance as yf

    if not tickers:
        return pd.DataFrame()

    # Ensure list
    if isinstance(tickers, str):
        tickers = [tickers]

    try:
        data = yf.download(tickers, start=start, end=end, progress=False)
    except Exception as e:
        print(f"    yfinance download failed: {e}")
        return pd.DataFrame()

    if data.empty:
        return pd.DataFrame()

    # Handle MultiIndex columns (batch download)
    if isinstance(data.columns, pd.MultiIndex):
        # Try ("Close", ticker) format first (yfinance v2)
        if "Close" in data.columns.get_level_values(0):
            closes = data["Close"]
        elif "Close" in data.columns.get_level_values(1):
            # Swapped levels
            closes = data.xs("Close", level=1, axis=1)
        else:
            # Fallback: try first level name that looks like price
            level0_names = data.columns.get_level_values(0).unique()
            price_col = None
            for name in level0_names:
                if "close" in str(name).lower():
                    price_col = name
                    break
            if price_col:
                closes = data[price_col]
            else:
                print(f"    Could not find Close in MultiIndex: {data.columns.tolist()[:5]}")
                return pd.DataFrame()
    else:
        # Single ticker — flat columns
        if "Close" in data.columns:
            closes = data[["Close"]]
            closes.columns = tickers[:1]
        else:
            print(f"    No Close column in: {data.columns.tolist()}")
            return pd.DataFrame()

    # Ensure DataFrame (not Series)
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=tickers[0])

    return closes


def _load_local_latest_prices():
    """
    Load latest close prices from local OHLCV parquet.
    Returns dict: ticker -> latest_close_price.
    """
    ohlcv_path = DATA_DIR / "ohlcv" / "sp500_ohlcv.parquet"
    if not ohlcv_path.exists():
        print("    Local OHLCV not found, will use yfinance")
        return {}

    try:
        ohlcv = pd.read_parquet(ohlcv_path, columns=["Close"])
        # MultiIndex: (date, ticker) -> get last available close per ticker
        latest_date = ohlcv.index.get_level_values(0).max()
        # Get prices from last 5 trading days to maximize ticker coverage
        recent = ohlcv.loc[ohlcv.index.get_level_values(0) >= latest_date - pd.offsets.BDay(5)]
        # For each ticker, get the most recent close
        latest = recent.groupby(level="ticker")["Close"].last()
        price_map = latest.to_dict()
        print(f"    Loaded {len(price_map)} latest prices from local OHLCV (as of {latest_date.strftime('%Y-%m-%d')})")
        return price_map
    except Exception as e:
        print(f"    Failed to load local OHLCV: {e}")
        return {}


def _load_local_price_on_date(tickers, target_date):
    """
    Load close prices for specific tickers on/near a target date from local OHLCV.
    Returns dict: ticker -> close_price.
    """
    ohlcv_path = DATA_DIR / "ohlcv" / "sp500_ohlcv.parquet"
    if not ohlcv_path.exists():
        return {}

    try:
        ohlcv = pd.read_parquet(ohlcv_path, columns=["Close"])
        # Get prices within 2 business days of target
        start = target_date - pd.offsets.BDay(2)
        end = target_date + pd.offsets.BDay(2)
        window = ohlcv.loc[
            (ohlcv.index.get_level_values(0) >= start) &
            (ohlcv.index.get_level_values(0) <= end)
        ]

        price_map = {}
        for ticker in tickers:
            try:
                ticker_data = window.xs(ticker, level="ticker")["Close"].dropna()
                # Get closest date <= target
                valid = ticker_data[ticker_data.index <= target_date]
                if len(valid) > 0:
                    price_map[ticker] = float(valid.iloc[-1])
                elif len(ticker_data) > 0:
                    price_map[ticker] = float(ticker_data.iloc[0])
            except (KeyError, IndexError):
                continue
        return price_map
    except Exception:
        return {}


def evaluate_picks(picks_df):
    """
    Look up prices and compute returns for all picks.

    - OPEN trades (hold period not elapsed): fetch CURRENT (latest) price,
      compute current_return = (current_price - entry_price) / entry_price.
    - CLOSED trades (hold period elapsed): fetch exit-date price for actual_return,
      AND fetch latest price for current_return.

    Uses local OHLCV parquet as primary source, yfinance as fallback.
    """
    today = pd.Timestamp.now().normalize()
    results = []

    # Load latest prices from local OHLCV (much more reliable than yfinance for future dates)
    print("  Loading latest prices from local data...")
    local_latest = _load_local_latest_prices()

    # Fallback: yfinance for any missing tickers
    all_tickers = picks_df["ticker"].unique().tolist()
    missing_tickers = [t for t in all_tickers if t not in local_latest]

    if missing_tickers:
        print(f"  Fetching {len(missing_tickers)} missing tickers from yfinance...")
        latest_start = (today - pd.offsets.BDay(5)).strftime("%Y-%m-%d")
        latest_end = (today + timedelta(days=1)).strftime("%Y-%m-%d")
        BATCH_SIZE = 50
        for i in range(0, len(missing_tickers), BATCH_SIZE):
            batch = missing_tickers[i:i + BATCH_SIZE]
            batch_closes = _safe_yf_download(batch, latest_start, latest_end)
            if not batch_closes.empty:
                for ticker in batch_closes.columns:
                    avail = batch_closes[ticker].dropna()
                    if len(avail) > 0:
                        local_latest[ticker] = float(avail.iloc[-1])

    print(f"  Total latest prices available: {len(local_latest)} / {len(all_tickers)} tickers")

    def get_latest_price(ticker):
        """Get the most recent available close price for a ticker."""
        return local_latest.get(ticker, np.nan)

    # Group by record_date to minimize API calls
    for (record_date, horizon), group in picks_df.groupby(["record_date", "horizon"]):
        # Exit date = record_date + horizon business days
        exit_date = record_date + pd.offsets.BDay(horizon)

        if exit_date > today:
            # OPEN — not yet matured, show current price + current return
            for _, row in group.iterrows():
                row_dict = row.to_dict()
                row_dict["exit_date"] = exit_date  # expected exit date
                row_dict["exit_price"] = np.nan     # no exit yet
                ticker = row["ticker"]
                current_price = get_latest_price(ticker)
                row_dict["current_price"] = current_price

                if not np.isnan(current_price) and not np.isnan(row["entry_price"]) and row["entry_price"] > 0:
                    raw_return = (current_price - row["entry_price"]) / row["entry_price"]
                    if row["side"] == "SHORT":
                        row_dict["current_return"] = -raw_return
                    else:
                        row_dict["current_return"] = raw_return
                else:
                    row_dict["current_return"] = np.nan

                row_dict["actual_return"] = np.nan
                row_dict["status"] = "OPEN"
                results.append(row_dict)
            continue

        # CLOSED — hold period elapsed, get exit-date prices from local OHLCV
        tickers = group["ticker"].unique().tolist()
        local_exit_prices = _load_local_price_on_date(tickers, exit_date)

        # Fallback to yfinance for missing exit prices
        missing_exit = [t for t in tickers if t not in local_exit_prices]
        yf_exit_prices = {}
        if missing_exit:
            fetch_start = (exit_date - pd.offsets.BDay(2)).strftime("%Y-%m-%d")
            fetch_end = (exit_date + pd.offsets.BDay(2)).strftime("%Y-%m-%d")
            closes = _safe_yf_download(missing_exit, fetch_start, fetch_end)
            for t in missing_exit:
                if t in closes.columns:
                    avail = closes[t].dropna()
                    valid = avail[avail.index <= exit_date]
                    if len(valid) > 0:
                        yf_exit_prices[t] = float(valid.iloc[-1])
                    elif len(avail) > 0:
                        yf_exit_prices[t] = float(avail.iloc[0])

        for _, row in group.iterrows():
            row_dict = row.to_dict()
            row_dict["exit_date"] = exit_date
            ticker = row["ticker"]

            # Exit price = close on exit date (local first, then yfinance)
            exit_price = local_exit_prices.get(ticker, yf_exit_prices.get(ticker, np.nan))
            row_dict["exit_price"] = exit_price

            # Current price (latest available)
            current_price = get_latest_price(ticker)
            row_dict["current_price"] = current_price

            if not np.isnan(current_price) and not np.isnan(row["entry_price"]) and row["entry_price"] > 0:
                raw_cur = (current_price - row["entry_price"]) / row["entry_price"]
                if row["side"] == "SHORT":
                    row_dict["current_return"] = -raw_cur
                else:
                    row_dict["current_return"] = raw_cur
            else:
                row_dict["current_return"] = np.nan

            if not np.isnan(exit_price) and not np.isnan(row["entry_price"]) and row["entry_price"] > 0:
                raw_return = (exit_price - row["entry_price"]) / row["entry_price"]
                if row["side"] == "SHORT":
                    row_dict["actual_return"] = -raw_return
                else:
                    row_dict["actual_return"] = raw_return
                row_dict["status"] = "CLOSED"
            else:
                row_dict["actual_return"] = np.nan
                row_dict["status"] = "NO_DATA"

            results.append(row_dict)

    return pd.DataFrame(results)


def compute_summary(tracker_df):
    """Print summary statistics."""
    closed = tracker_df[tracker_df["status"] == "CLOSED"]
    open_trades = tracker_df[tracker_df["status"] == "OPEN"]

    if len(closed) == 0:
        print("\n  No closed trades yet.")
        return

    print(f"\n  === Paper Trading Summary ===")
    print(f"  Closed trades: {len(closed)}")
    print(f"  Open trades:   {len(open_trades)}")

    # Per-record portfolio returns (equal weight L/S)
    record_returns = []
    for record_date, group in closed.groupby("record_date"):
        longs = group[group["side"] == "LONG"]["actual_return"]
        shorts = group[group["side"] == "SHORT"]["actual_return"]
        long_ret = longs.mean() if len(longs) > 0 else 0
        short_ret = shorts.mean() if len(shorts) > 0 else 0
        if len(shorts) == 0:
            portfolio_ret = long_ret               # Long-only: full capital
        elif len(longs) == 0:
            portfolio_ret = short_ret              # Short-only
        else:
            portfolio_ret = (long_ret + short_ret) / 2  # Equal weight L/S
        record_returns.append({
            "date": record_date,
            "long_return": long_ret,
            "short_return": short_ret,
            "portfolio_return": portfolio_ret,
            "n_longs": len(longs),
            "n_shorts": len(shorts),
        })

    rr = pd.DataFrame(record_returns).sort_values("date")
    print(f"\n  Portfolio returns by inference date:")
    for _, row in rr.iterrows():
        print(f"    {row['date'].strftime('%Y-%m-%d')}: "
              f"L={row['long_return']:+.2%}  S={row['short_return']:+.2%}  "
              f"L/S={row['portfolio_return']:+.2%}")

    total_ret = (1 + rr["portfolio_return"]).prod() - 1
    print(f"\n  Cumulative L/S return: {total_ret:+.2%}")

    # IC: rank correlation between predicted_score and actual_return
    from scipy.stats import spearmanr
    valid = closed.dropna(subset=["predicted_score", "actual_return"])
    if len(valid) > 10:
        ic, pval = spearmanr(valid["predicted_score"], valid["actual_return"])
        print(f"  Live IC (Spearman): {ic:.4f} (p={pval:.4f})")
        print(f"  Backtest IC (10D):  0.0510")


def main():
    parser = argparse.ArgumentParser(description="Track paper trading performance")
    parser.add_argument("--force", action="store_true", help="Re-evaluate all records")
    args = parser.parse_args()

    if not RECORDS_DIR.exists():
        print("  No inference records found.")
        sys.exit(0)

    # Find all record files
    record_files = sorted(RECORDS_DIR.glob("*_*d.md"))
    if not record_files:
        print("  No inference records found.")
        sys.exit(0)

    print(f"  Found {len(record_files)} inference records:")
    for f in record_files:
        print(f"    {f.name}")

    # Parse all records
    all_picks = []
    for f in record_files:
        picks = parse_record(f)
        all_picks.extend(picks)
        print(f"    {f.name}: {len(picks)} picks")

    if not all_picks:
        print("  No picks parsed from records.")
        sys.exit(0)

    picks_df = pd.DataFrame(all_picks)

    # Load existing tracker if not forcing
    if not args.force and TRACKER_PATH.exists():
        existing = pd.read_csv(TRACKER_PATH, parse_dates=["record_date", "exit_date"])
        # Only evaluate new records
        existing_dates = set(existing["record_date"].unique())
        new_picks = picks_df[~picks_df["record_date"].isin(existing_dates)]
        if len(new_picks) == 0:
            # Re-evaluate open trades from existing
            open_trades = existing[existing["status"] == "OPEN"]
            if len(open_trades) > 0:
                print(f"\n  Re-evaluating {len(open_trades)} open trades...")
                updated = evaluate_picks(open_trades)
                closed_existing = existing[existing["status"] != "OPEN"]
                tracker = pd.concat([closed_existing, updated], ignore_index=True)
            else:
                print("\n  No new records or open trades to evaluate.")
                tracker = existing
        else:
            print(f"\n  Evaluating {len(new_picks)} new picks...")
            new_results = evaluate_picks(new_picks)
            tracker = pd.concat([existing, new_results], ignore_index=True)
    else:
        print(f"\n  Evaluating {len(picks_df)} picks...")
        tracker = evaluate_picks(picks_df)

    # Save
    save_cols = ["record_date", "ticker", "side", "horizon", "entry_price",
                 "current_price", "current_return",
                 "exit_date", "exit_price", "actual_return", "predicted_score",
                 "rank", "status"]
    tracker = tracker[[c for c in save_cols if c in tracker.columns]]
    tracker = tracker.sort_values(["record_date", "side", "rank"]).reset_index(drop=True)
    tracker.to_csv(TRACKER_PATH, index=False)
    print(f"\n  Saved tracker: {TRACKER_PATH} ({len(tracker)} rows)")

    compute_summary(tracker)


if __name__ == "__main__":
    main()
