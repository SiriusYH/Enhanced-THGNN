"""
Rewrite E019 Module 1: Historical S&P 500 Universe
- All historical constituents (current + removed) from 2000 onwards
- Keep stocks until delisted from NYSE/NASDAQ
- Drop duplicate share classes (GOOG/GOOGL, FOX/FOXA, NWS/NWSA, BRK.A/BRK.B)
- Start date: 2000-01-03
"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = "DIP_E019_Data_Scraper.ipynb"
nb = json.load(open(nb_path, encoding='utf-8'))

# Find Module 1 cell (cell id 642f4843)
target_idx = None
for i, cell in enumerate(nb['cells']):
    if cell.get('id') == '642f4843':
        target_idx = i
        break

if target_idx is None:
    print("ERROR: Could not find Module 1 cell (id=642f4843)")
    sys.exit(1)

print(f"Found Module 1 code cell at index {target_idx}")

new_source = '''print("=" * 70)
print("MODULE 1: HISTORICAL S&P 500 UNIVERSE (2000+)")
print("=" * 70)

module1_status = "ok"
module1_errors = []

try:
    # ── 1A: Current constituents ──
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    _resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DIP-Scraper/1.0"})
    _resp.raise_for_status()
    tables = pd.read_html(StringIO(_resp.text))

    sp500 = tables[0].copy()
    sp500 = sp500.rename(columns={
        "Symbol": "Symbol",
        "Security": "Security",
        "GICS Sector": "GICS_Sector",
        "GICS Sub-Industry": "GICS_Sub_Industry",
        "CIK": "CIK",
        "Date added": "Date_Added",
    })
    sp500["Symbol_yf"] = sp500["Symbol"].str.replace(".", "-", regex=False)
    keep_cols = [c for c in ["Symbol", "Symbol_yf", "Security", "GICS_Sector",
                              "GICS_Sub_Industry", "CIK", "Date_Added"] if c in sp500.columns]
    sp500 = sp500[keep_cols].copy()
    sp500.to_parquet(DATA_DIR / "universe" / "sp500_constituents.parquet", index=False)
    current_tickers = set(sp500["Symbol"].tolist())
    print(f"  Current S&P 500: {len(current_tickers)} tickers")

    # ── 1B: Historical changes (additions/removals) ──
    sp500_changes = pd.DataFrame()
    removed_tickers = set()
    if len(tables) > 1:
        sp500_changes = tables[1].copy()
        sp500_changes.to_parquet(DATA_DIR / "universe" / "sp500_changes.parquet", index=False)

        # Extract all removed tickers (historically in S&P 500 but since removed)
        removed_col = [c for c in sp500_changes.columns if "Removed" in str(c) and "Ticker" in str(c)]
        if removed_col:
            removed_tickers = set(sp500_changes[removed_col[0]].dropna().unique())
        else:
            # Handle multi-level columns from Wikipedia
            for c in sp500_changes.columns:
                if "Removed" in str(c) and "Ticker" in str(c):
                    removed_tickers = set(sp500_changes[c].dropna().unique())
                    break
            if not removed_tickers:
                # Try positional: column index 3 is typically removed ticker
                try:
                    removed_tickers = set(sp500_changes.iloc[:, 3].dropna().unique())
                except:
                    pass

        print(f"  Historical removals found: {len(removed_tickers)} tickers")
    else:
        module1_errors.append("Changes table not found on Wikipedia")

    # ── 1C: Build full historical universe ──
    # All stocks that were EVER in S&P 500
    all_tickers_raw = current_tickers | removed_tickers

    # ── 1D: Drop duplicate share classes ──
    # Keep only the more liquid / index-included class
    DUPLICATE_DROP = {
        "GOOGL",   # Keep GOOG (Class C, in index), drop GOOGL (Class A)
        "FOXA",    # Keep FOX (Class B), drop FOXA (Class A)
        "NWSA",    # Keep NWS (Class B), drop NWSA (Class A)
        "BRK.A",   # Keep BRK.B (Class B, more liquid), drop BRK.A
        "DISCA",   # Discovery Class A (now WBD)
        "DISCK",   # Discovery Class C (now WBD)
        "LBTYA",   # Liberty Broadband Class A
        "LBTYK",   # Liberty Broadband Class C
    }
    all_tickers_clean = {t for t in all_tickers_raw if t not in DUPLICATE_DROP}
    dropped_dupes = all_tickers_raw - all_tickers_clean
    if dropped_dupes:
        print(f"  Dropped duplicate share classes: {sorted(dropped_dupes)}")

    # Convert to yfinance format (. -> -)
    all_tickers_yf = sorted([t.replace(".", "-") for t in all_tickers_clean])
    print(f"  Total universe (current + historical): {len(all_tickers_yf)} tickers")

    # ── 1E: Download OHLCV for full universe ──
    START_DATE = "2000-01-03"
    END_DATE = None  # today

    print(f"\\n  Downloading OHLCV from {START_DATE} to present...")
    print(f"  This will take a while for {len(all_tickers_yf)} tickers...")

    # Download in batches to avoid timeouts
    BATCH_SIZE = 50
    all_ohlcv = []
    failed_downloads = []

    for batch_start in range(0, len(all_tickers_yf), BATCH_SIZE):
        batch = all_tickers_yf[batch_start:batch_start + BATCH_SIZE]
        batch_str = " ".join(batch)
        pct = (batch_start + len(batch)) / len(all_tickers_yf) * 100
        print(f"    Batch {batch_start//BATCH_SIZE + 1}: {len(batch)} tickers ({pct:.0f}%)...", end=" ")

        try:
            data = yf.download(batch_str, start=START_DATE, end=END_DATE,
                               group_by="ticker", auto_adjust=True,
                               threads=True, progress=False)

            if data.empty:
                failed_downloads.extend(batch)
                print("EMPTY")
                continue

            for ticker in batch:
                try:
                    if len(batch) == 1:
                        tk_data = data.copy()
                    else:
                        if ticker not in data.columns.get_level_values(0):
                            failed_downloads.append(ticker)
                            continue
                        tk_data = data[ticker].copy()

                    tk_data = tk_data.dropna(how="all")
                    if tk_data.empty or len(tk_data) < 50:
                        failed_downloads.append(ticker)
                        continue

                    tk_data["ticker"] = ticker
                    tk_data.index.name = "date"
                    all_ohlcv.append(tk_data.reset_index())
                except Exception:
                    failed_downloads.append(ticker)

            print("OK")
        except Exception as e:
            failed_downloads.extend(batch)
            print(f"ERROR: {e}")

    # ── 1F: Combine and save ──
    if all_ohlcv:
        ohlcv = pd.concat(all_ohlcv, ignore_index=True)

        # Standardize columns
        col_map = {c: c.capitalize() for c in ohlcv.columns if c.lower() in ["open","high","low","close","volume"]}
        ohlcv = ohlcv.rename(columns=col_map)
        required_cols = ["date", "ticker", "Open", "High", "Low", "Close", "Volume"]
        ohlcv = ohlcv[[c for c in required_cols if c in ohlcv.columns]]

        # Sort and set index
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.sort_values(["ticker", "date"]).reset_index(drop=True)

        # ── 1G: Check for delisted stocks (no data after a certain date) ──
        last_dates = ohlcv.groupby("ticker")["date"].max()
        latest_market_date = ohlcv["date"].max()
        # If last data is >60 trading days before latest date, likely delisted
        delisted_threshold = latest_market_date - pd.Timedelta(days=90)
        delisted = last_dates[last_dates < delisted_threshold]
        active = last_dates[last_dates >= delisted_threshold]
        print(f"\\n  Active tickers (data up to recent): {len(active)}")
        print(f"  Likely delisted (data ends >90 days ago): {len(delisted)}")
        if len(delisted) > 0:
            print(f"    Examples: {list(delisted.head(10).index)}")
            print(f"    (keeping them — they provide pre-delist training data)")

        # Set MultiIndex for downstream compatibility
        ohlcv = ohlcv.set_index(["date", "ticker"])

        # ── 1H: Add approximate VWAP ──
        # True VWAP requires intraday data; approximate with typical price
        ohlcv["VWAP"] = (ohlcv["High"] + ohlcv["Low"] + ohlcv["Close"]) / 3

        ohlcv.to_parquet(DATA_DIR / "ohlcv" / "sp500_ohlcv.parquet")

        # Save universe metadata
        universe_meta = pd.DataFrame({
            "ticker": sorted(ohlcv.index.get_level_values("ticker").unique()),
        })
        universe_meta["is_current_sp500"] = universe_meta["ticker"].isin(
            [t.replace(".", "-") for t in current_tickers])
        universe_meta["is_delisted"] = universe_meta["ticker"].isin(delisted.index)
        universe_meta.to_parquet(DATA_DIR / "universe" / "sp500_full_universe.parquet", index=False)

        TICKERS = sorted(ohlcv.index.get_level_values("ticker").unique().tolist())

        print(f"\\n  OHLCV saved: {ohlcv.shape}")
        print(f"  Date range: {ohlcv.index.get_level_values('date').min()} to {ohlcv.index.get_level_values('date').max()}")
        print(f"  Tickers: {len(TICKERS)} (incl. VWAP column)")
        print(f"  Failed downloads: {len(failed_downloads)}")
        if failed_downloads:
            print(f"    Failed: {failed_downloads[:20]}{'...' if len(failed_downloads)>20 else ''}")
    else:
        module1_status = "FAIL"
        module1_errors.append("No OHLCV data downloaded")
        TICKERS = []

except Exception as e:
    module1_status = "FAIL"
    module1_errors.append(str(e))
    import traceback
    traceback.print_exc()
    TICKERS = []

print(f"\\nModule 1 status: {module1_status}")
if module1_errors:
    for err in module1_errors:
        print(f"  ERROR: {err}")
'''

# Convert to notebook source format
lines = new_source.split('\n')
source_lines = [l + '\n' for l in lines[:-1]]
if lines[-1]:
    source_lines.append(lines[-1])

nb['cells'][target_idx]['source'] = source_lines

json.dump(nb, open(nb_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(f"Rewrote Module 1 cell at index {target_idx}")
print("Changes:")
print("  - Historical universe (current + removed S&P 500 members)")
print("  - Start date: 2000-01-03")
print("  - Duplicate share class removal (GOOGL, FOXA, NWSA, BRK.A)")
print("  - VWAP approximation added (typical price)")
print("  - Delisted stock detection (keeps data, flags in metadata)")
print("  - Batch downloading for large ticker lists")
