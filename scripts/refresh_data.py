"""
Data Refresh Pipeline (No Jupyter Required)
============================================
Pulls fresh data and recomputes all features needed for inference.
Does NOT retrain models — uses saved weights from E024B.

What it does:
  1. Pull latest OHLCV from yfinance (appends to existing data)
  2. Pull latest VIX from yfinance (^VIX)
  3. Pull latest FRED macro data
  4. Recompute technicals (pandas_ta)
  5. Recompute cross-sectional factors
  6. Recompute macro stock derivatives (rolling betas)
  7. Combine features using saved E022 feature list (no VSN retraining)
  8. Cross-sectional z-score per date
  9. Save cleaned_features_{h}d.parquet

Usage:
  python scripts/refresh_data.py                  # Full refresh (pull + compute)
  python scripts/refresh_data.py --no-download    # Recompute from existing OHLCV only
  python scripts/refresh_data.py --ticker-file tickers.txt  # Custom ticker list

After running:
  python inference.py --horizon 10
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path
from datetime import datetime, timedelta

# ── Dependency check ──────────────────────────────────────────────────────────
_MISSING = []
try:
    import numpy as np
except ImportError:
    _MISSING.append("numpy")
try:
    import pandas as pd
except ImportError:
    _MISSING.append("pandas")
try:
    import yfinance  # noqa: F401
except ImportError:
    _MISSING.append("yfinance")
try:
    import pandas_ta  # noqa: F401
except ImportError:
    _MISSING.append("pandas_ta")
try:
    import pyarrow  # noqa: F401
except ImportError:
    _MISSING.append("pyarrow")

if _MISSING:
    print("\n[ERROR] Missing required packages:", ", ".join(_MISSING))
    print("        Run:  pip install -r requirements.txt\n")
    sys.exit(1)
# ─────────────────────────────────────────────────────────────────────────────

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FILES_DIR = REPO_ROOT / "files"

FRED_API_KEY = os.environ.get("FRED_API_KEY", "daebadf284b14a3915035328544c25c5")
MACRO_BETA_WINDOW = 60


def step_banner(name):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")


# ══════════════════════════════════════════════════════════════
# STEP 1: Pull OHLCV from yfinance
# ══════════════════════════════════════════════════════════════
def pull_ohlcv(tickers, start_date="2000-01-03"):
    step_banner("STEP 1: Pull OHLCV from yfinance")
    import yfinance as yf

    ohlcv_path = DATA_DIR / "ohlcv" / "sp500_ohlcv.parquet"
    ohlcv_path.parent.mkdir(parents=True, exist_ok=True)

    # Check existing data
    if ohlcv_path.exists():
        existing = pd.read_parquet(ohlcv_path)
        last_date = existing.index.get_level_values('date').max()
        print(f"  Existing data ends: {last_date.date()}")
        # Only pull from last date onwards
        start_date = (last_date - timedelta(days=5)).strftime("%Y-%m-%d")
        print(f"  Pulling from: {start_date}")
    else:
        existing = None
        print(f"  No existing data. Full download from {start_date}")

    # Download
    print(f"  Downloading {len(tickers)} tickers...")
    raw = yf.download(tickers, start=start_date, group_by='ticker', threads=True)

    # Reshape to long format
    records = []
    for ticker in tickers:
        try:
            if len(tickers) > 1:
                df = raw[ticker].dropna(how='all')
            else:
                df = raw.dropna(how='all')
            if len(df) == 0:
                continue
            df = df.copy()
            df.columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'] if len(df.columns) == 6 else list(df.columns)
            # Keep standard columns
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            df['ticker'] = ticker
            df.index.name = 'date'
            records.append(df.reset_index())
        except Exception:
            pass

    if not records:
        print("  ERROR: No data downloaded!")
        return None

    new_data = pd.concat(records)
    new_data['date'] = pd.to_datetime(new_data['date'])
    new_data = new_data.set_index(['date', 'ticker']).sort_index()

    # Merge with existing
    if existing is not None:
        # Ensure same columns
        common_cols = [c for c in new_data.columns if c in existing.columns]
        combined = pd.concat([existing[common_cols], new_data[common_cols]])
        combined = combined[~combined.index.duplicated(keep='last')]
        combined = combined.sort_index()
    else:
        combined = new_data

    combined.to_parquet(ohlcv_path)
    n_tickers = combined.index.get_level_values('ticker').nunique()
    date_range = combined.index.get_level_values('date')
    print(f"  Saved: {combined.shape} ({n_tickers} tickers, {date_range.min().date()} to {date_range.max().date()})")
    return combined


# ══════════════════════════════════════════════════════════════
# STEP 2: Pull VIX + Benchmarks
# ══════════════════════════════════════════════════════════════
def pull_vix_and_benchmarks():
    step_banner("STEP 2: Pull VIX + Benchmarks")
    import yfinance as yf

    # VIX
    vix_path = DATA_DIR / "vix" / "vix_term_structure.parquet"
    vix_path.parent.mkdir(parents=True, exist_ok=True)

    print("  Downloading VIX...")
    vix_tickers = {"^VIX": "VIX_spot", "^VIX9D": "VIX_9d", "^VIX3M": "VIX_3m", "^VIX6M": "VIX_6m"}
    vix_frames = {}
    for yticker, name in vix_tickers.items():
        try:
            data = yf.download(yticker, start="2000-01-01", progress=False)
            if len(data) > 0:
                close = data['Close']
                if hasattr(close, 'squeeze'):
                    close = close.squeeze()
                vix_frames[name] = close
        except Exception:
            pass

    if vix_frames:
        vix_df = pd.DataFrame(vix_frames)
        vix_df.index.name = 'date'
        if 'VIX_spot' in vix_df.columns and 'VIX_3m' in vix_df.columns:
            vix_df['vix_term_slope'] = vix_df['VIX_3m'] - vix_df['VIX_spot']
        vix_df['vix_regime'] = 0
        if 'VIX_spot' in vix_df.columns:
            vix_df.loc[vix_df['VIX_spot'] > 20, 'vix_regime'] = 1
            vix_df.loc[vix_df['VIX_spot'] > 30, 'vix_regime'] = 2
        vix_df.to_parquet(vix_path)
        print(f"  VIX saved: {vix_df.shape}, {vix_df.index.min().date()} to {vix_df.index.max().date()}")

    # Benchmarks
    bench_path = DATA_DIR / "ohlcv" / "benchmarks_ohlcv.parquet"
    bench_map = {"SPY": "SP500_ETF", "XLK": "Tech", "XLF": "Financials", "XLE": "Energy",
                 "XLV": "Healthcare", "XLI": "Industrials", "XLY": "ConsDisc",
                 "XLP": "ConsStaples", "XLU": "Utilities", "XLRE": "RealEstate",
                 "XLB": "Materials", "XLC": "CommSvcs", "GLD": "Gold", "TLT": "LongTreasury", "UUP": "USDollar"}

    print("  Downloading benchmarks...")
    bench_records = []
    for yticker, name in bench_map.items():
        try:
            data = yf.download(yticker, start="2000-01-01", progress=False)
            if len(data) > 0:
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                data = data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
                data['ticker'] = name
                data.index.name = 'date'
                bench_records.append(data.reset_index())
        except Exception:
            pass

    if bench_records:
        bench = pd.concat(bench_records).set_index(['date', 'ticker']).sort_index()
        bench.to_parquet(bench_path)
        print(f"  Benchmarks saved: {bench.shape}")


# ══════════════════════════════════════════════════════════════
# STEP 3: Pull FRED Macro
# ══════════════════════════════════════════════════════════════
def pull_fred_macro():
    step_banner("STEP 3: Pull FRED Macro")
    try:
        from fredapi import Fred
    except ImportError:
        print("  fredapi not installed. Skipping macro pull. pip install fredapi")
        return

    fred = Fred(api_key=FRED_API_KEY)
    series_map = {
        "DGS10": "treasury_10y", "DGS2": "treasury_2y", "FEDFUNDS": "fed_funds",
        "BAMLH0A0HYM2": "hy_oas_spread", "UNRATE": "unemployment",
    }

    macro_path = DATA_DIR / "features" / "macro_features.parquet"
    macro_frames = {}
    for fred_id, name in series_map.items():
        try:
            s = fred.get_series(fred_id, observation_start="2000-01-01")
            macro_frames[name] = s
            print(f"  {name}: {len(s)} obs")
        except Exception as e:
            print(f"  {name}: FAILED ({e})")

    if macro_frames:
        macro = pd.DataFrame(macro_frames)
        macro.index.name = 'date'
        macro['yield_curve'] = macro.get('treasury_10y', 0) - macro.get('treasury_2y', 0)
        macro = macro.ffill()
        macro.to_parquet(macro_path)
        print(f"  Saved: {macro.shape}")


# ══════════════════════════════════════════════════════════════
# STEP 4: Compute Technical Indicators
# ══════════════════════════════════════════════════════════════
def compute_technicals(ohlcv):
    step_banner("STEP 4: Technical Indicators (13 features)")
    import pandas_ta as ta

    tech_path = DATA_DIR / "features" / "technical_indicators.parquet"
    records = []
    tickers = ohlcv.index.get_level_values('ticker').unique()
    print(f"  Computing for {len(tickers)} tickers...")

    for i, ticker in enumerate(tickers):
        try:
            df = ohlcv.xs(ticker, level='ticker').sort_index()
            if len(df) < 50:
                continue

            t = pd.DataFrame(index=df.index)
            macd = df.ta.macd(close='Close', fast=12, slow=26, signal=9)
            if macd is not None:
                t = t.join(macd)
            t['ADX_14'] = df.ta.adx(high='High', low='Low', close='Close', length=14)['ADX_14'] if len(df) > 14 else np.nan
            t['RSI_14'] = df.ta.rsi(close='Close', length=14)
            t['ROC_12'] = df.ta.roc(close='Close', length=12)
            bbands = df.ta.bbands(close='Close', length=20, std=2)
            if bbands is not None:
                bb_col = [c for c in bbands.columns if 'BBP' in c]
                if bb_col:
                    t['BBP_20_2'] = bbands[bb_col[0]]
            t['ATR_14'] = df.ta.atr(high='High', low='Low', close='Close', length=14)
            t['CMF_20'] = df.ta.cmf(high='High', low='Low', close='Close', volume='Volume', length=20)
            obv = df.ta.obv(close='Close', volume='Volume')
            if obv is not None:
                t['OBV_slope'] = obv.rolling(20).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0], raw=True)
            t['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
            t['return_5d'] = df['Close'].pct_change(5)
            psar = df.ta.psar(high='High', low='Low', close='Close')
            if psar is not None:
                psar_long = [c for c in psar.columns if 'PSARl' in c]
                t['psar_direction'] = 1.0
                if psar_long:
                    t.loc[psar[psar_long[0]].isna(), 'psar_direction'] = -1.0

            t['ticker'] = ticker
            records.append(t.reset_index())
        except Exception:
            pass
        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{len(tickers)}")

    tech = pd.concat(records).set_index(['date', 'ticker']).sort_index()
    tech.to_parquet(tech_path)
    print(f"  Saved: {tech.shape}")
    return tech


# ══════════════════════════════════════════════════════════════
# STEP 5: Cross-Sectional Factors
# ══════════════════════════════════════════════════════════════
def compute_cross_sectional(ohlcv):
    step_banner("STEP 5: Cross-Sectional Factors (9 features)")
    cs_path = DATA_DIR / "features" / "cross_sectional_factors.parquet"

    close = ohlcv.reset_index().pivot(index='date', columns='ticker', values='Close').sort_index()
    volume = ohlcv.reset_index().pivot(index='date', columns='ticker', values='Volume').sort_index()

    factors = {}
    factors['momentum_3m'] = close.pct_change(63)
    factors['momentum_6m'] = close.pct_change(126)
    factors['momentum_12_1'] = close.pct_change(252) - close.pct_change(21)
    factors['return_21d'] = close.pct_change(21)
    ema50 = close.ewm(span=50).mean()
    ema200 = close.ewm(span=200).mean()
    factors['ema_spread_50_200'] = (ema50 - ema200) / ema200
    vol20 = close.pct_change().rolling(20).std()
    vol60 = close.pct_change().rolling(60).std()
    factors['vol_ratio'] = vol20 / vol60
    vol_avg = volume.rolling(20).mean()
    factors['abnormal_volume'] = volume / vol_avg

    # return_vs_sector: each stock's daily return minus its sector mean return
    constituents_path = DATA_DIR / "universe" / "sp500_constituents.parquet"
    if constituents_path.exists():
        print("  Computing return_vs_sector...")
        constituents = pd.read_parquet(constituents_path)
        sector_map = dict(zip(constituents["Symbol"], constituents["GICS_Sector"]))
        daily_ret = close.pct_change()
        # Map tickers to sectors
        ticker_sectors = pd.Series({t: sector_map.get(t, "Unknown") for t in daily_ret.columns})
        # Compute sector mean return per day
        ret_vs_sector = daily_ret.copy()
        for sector in ticker_sectors.unique():
            sector_tickers = ticker_sectors[ticker_sectors == sector].index.tolist()
            cols_in_data = [t for t in sector_tickers if t in daily_ret.columns]
            if cols_in_data:
                sector_mean = daily_ret[cols_in_data].mean(axis=1)
                ret_vs_sector[cols_in_data] = daily_ret[cols_in_data].sub(sector_mean, axis=0)
        factors['return_vs_sector'] = ret_vs_sector
    else:
        print("  WARNING: sp500_constituents.parquet not found, skipping return_vs_sector")

    cs = pd.concat([s.stack().rename(n) for n, s in factors.items()], axis=1)
    cs.index.names = ['date', 'ticker']
    cs.to_parquet(cs_path)
    print(f"  Saved: {cs.shape}")
    return cs


# ══════════════════════════════════════════════════════════════
# STEP 5B: Refresh Fundamentals (yfinance)
# ══════════════════════════════════════════════════════════════
def refresh_fundamentals(tickers):
    step_banner("STEP 5B: Refresh Fundamentals (5 features)")
    import yfinance as yf

    fund_path = DATA_DIR / "features" / "fundamentals.parquet"
    fund_path.parent.mkdir(parents=True, exist_ok=True)
    NEEDED_COLS = ['trailingPE', 'priceToBook', 'revenueGrowth', 'beta', 'log_marketCap']

    # Check if existing quarterly fundamentals can be reused
    quarterly_path = DATA_DIR / "fundamentals" / "quarterly_fundamentals.parquet"
    if quarterly_path.exists():
        existing = pd.read_parquet(quarterly_path)
        last_date = existing.index.get_level_values('date').max()
        days_stale = (pd.Timestamp.now() - last_date).days
        print(f"  Existing fundamentals end: {last_date.date()} ({days_stale} days ago)")

        if days_stale <= 7:
            # Recent enough — just extract needed columns
            fund = existing[['trailingPE', 'priceToBook', 'revenueGrowth', 'beta', 'marketCap']].copy()
            fund['log_marketCap'] = np.log(fund['marketCap'].clip(lower=1))
            fund = fund[NEEDED_COLS]
            fund.to_parquet(fund_path)
            print(f"  Reused existing data: {fund.shape}")
            return fund

    # Pull fresh from yfinance (slow — ~1s per ticker)
    print(f"  Pulling fundamentals for {len(tickers)} tickers (this takes a few minutes)...")
    records = []
    today = pd.Timestamp.now().normalize()

    for i, ticker in enumerate(tickers):
        try:
            info = yf.Ticker(ticker).info
            row = {
                'date': today,
                'ticker': ticker,
                'trailingPE': info.get('trailingPE', np.nan),
                'priceToBook': info.get('priceToBook', np.nan),
                'revenueGrowth': info.get('revenueGrowth', np.nan),
                'beta': info.get('beta', np.nan),
                'marketCap': info.get('marketCap', np.nan),
            }
            records.append(row)
        except Exception:
            pass
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(tickers)}")
            time.sleep(1)  # Rate limit

    if not records:
        print("  ERROR: No fundamentals pulled!")
        return None

    fresh = pd.DataFrame(records)
    fresh['log_marketCap'] = np.log(fresh['marketCap'].clip(lower=1))
    fresh['date'] = pd.to_datetime(fresh['date'])
    fresh = fresh.set_index(['date', 'ticker'])
    fresh = fresh[NEEDED_COLS]

    # If we have historical data, append fresh on top
    if quarterly_path.exists():
        existing = pd.read_parquet(quarterly_path)
        hist = existing[['trailingPE', 'priceToBook', 'revenueGrowth', 'beta', 'marketCap']].copy()
        hist['log_marketCap'] = np.log(hist['marketCap'].clip(lower=1))
        hist = hist[NEEDED_COLS]
        # Forward-fill historical to all dates, then append fresh
        combined = pd.concat([hist, fresh])
        combined = combined[~combined.index.duplicated(keep='last')]
    else:
        combined = fresh

    combined.to_parquet(fund_path)
    print(f"  Saved: {combined.shape}")
    return combined


# ══════════════════════════════════════════════════════════════
# STEP 6: Macro Stock Derivatives (Module 6B)
# ══════════════════════════════════════════════════════════════
def compute_macro_derivatives(ohlcv):
    step_banner("STEP 6: Macro Stock Derivatives (5 features)")
    derivs_path = DATA_DIR / "features" / "macro_stock_derivatives.parquet"

    # Load macro data
    vix_path = DATA_DIR / "vix" / "vix_term_structure.parquet"
    macro_path = DATA_DIR / "features" / "macro_features.parquet"

    if not vix_path.exists():
        print("  VIX data not found. Skipping.")
        return None

    vix_df = pd.read_parquet(vix_path)
    vix_pct = vix_df['VIX_spot'].pct_change()

    # Stock returns
    close = ohlcv.reset_index().pivot(index='date', columns='ticker', values='Close').sort_index()
    stock_ret = close.pct_change()

    W = MACRO_BETA_WINDOW

    def rolling_beta(returns, factor, window):
        common = returns.index.intersection(factor.dropna().index)
        r = returns.loc[common]
        f = factor.loc[common]
        rf_mean = (r.mul(f, axis=0)).rolling(window, min_periods=window//2).mean()
        r_mean = r.rolling(window, min_periods=window//2).mean()
        f_mean = f.rolling(window, min_periods=window//2).mean()
        cov = rf_mean - r_mean.mul(f_mean, axis=0)
        f_var = (f**2).rolling(window, min_periods=window//2).mean() - f_mean**2
        f_var = f_var.replace(0, np.nan)
        return cov.div(f_var, axis=0)

    def rolling_corr(returns, factor, window):
        common = returns.index.intersection(factor.dropna().index)
        r = returns.loc[common]
        f = factor.loc[common]
        return r.rolling(window, min_periods=window//2).corr(f)

    # 1. vix_beta
    print("  Computing vix_beta...")
    vix_beta = rolling_beta(stock_ret, vix_pct, W)

    # 2. vix_corr
    print("  Computing vix_corr...")
    vix_corr = stock_ret.apply(lambda col: col.rolling(W, min_periods=W//2).corr(
        vix_pct.reindex(col.index)))

    # 3. rate_sensitivity + credit_beta
    if macro_path.exists():
        macro = pd.read_parquet(macro_path)
        if 'yield_curve' in macro.columns:
            print("  Computing rate_sensitivity...")
            yc_change = macro['yield_curve'].diff()
            rate_sens = rolling_beta(stock_ret, yc_change, W)
        else:
            rate_sens = pd.DataFrame(0, index=stock_ret.index, columns=stock_ret.columns)

        if 'hy_oas_spread' in macro.columns:
            print("  Computing credit_beta...")
            credit_change = macro['hy_oas_spread'].diff()
            credit_beta = rolling_beta(stock_ret, credit_change, W)
        else:
            credit_beta = pd.DataFrame(0, index=stock_ret.index, columns=stock_ret.columns)
    else:
        print("  Macro data not found. Using zeros for rate/credit.")
        rate_sens = pd.DataFrame(0, index=stock_ret.index, columns=stock_ret.columns)
        credit_beta = pd.DataFrame(0, index=stock_ret.index, columns=stock_ret.columns)

    # 4. momentum_x_vix_beta
    print("  Computing momentum_x_vix_beta...")
    mom_3m = close.pct_change(63)
    momentum_x_vix = mom_3m * vix_beta

    # Stack and winsorize
    derivs = {}
    for name, df in [('vix_beta', vix_beta), ('rate_sensitivity', rate_sens),
                     ('credit_beta', credit_beta), ('vix_corr', vix_corr),
                     ('momentum_x_vix_beta', momentum_x_vix)]:
        stacked = df.stack().rename(name)
        derivs[name] = stacked

    result = pd.concat(derivs.values(), axis=1)
    result.index.names = ['date', 'ticker']

    # Winsorize per date at 1st/99th
    for col in result.columns:
        groups = result.groupby(level='date')[col]
        lo = groups.transform(lambda x: x.quantile(0.01))
        hi = groups.transform(lambda x: x.quantile(0.99))
        result[col] = result[col].clip(lower=lo, upper=hi)

    result = result.fillna(0)
    result.to_parquet(derivs_path)
    print(f"  Saved: {result.shape}")
    return result


# ══════════════════════════════════════════════════════════════
# STEP 7: Combine Features + Z-Score (E022 logic, no VSN)
# ══════════════════════════════════════════════════════════════
def combine_and_zscore(horizons=[5, 10]):
    step_banner("STEP 7: Combine Features + Z-Score")

    # Load all feature sources
    sources = {}
    for name, path in [
        ("technicals", DATA_DIR / "features" / "technical_indicators.parquet"),
        ("cross_sectional", DATA_DIR / "features" / "cross_sectional_factors.parquet"),
        ("fundamentals", DATA_DIR / "features" / "fundamentals.parquet"),
        ("macro_derivs", DATA_DIR / "features" / "macro_stock_derivatives.parquet"),
        ("ae_residuals", FILES_DIR / "features" / "ae_residuals.parquet"),
    ]:
        if path.exists():
            sources[name] = pd.read_parquet(path)
            print(f"  Loaded {name}: {sources[name].shape}")
        else:
            print(f"  SKIP {name}: not found")

    for horizon in horizons:
        print(f"\n  --- {horizon}D ---")
        # Get target feature list from E022 output
        ref_path = FILES_DIR / f"features/cleaned_features_{horizon}d.parquet"
        if not ref_path.exists():
            print(f"  ERROR: {ref_path} not found. Run E022 first.")
            continue

        ref = pd.read_parquet(ref_path)
        target_cols = list(ref.columns)
        print(f"  Target features ({len(target_cols)}): {target_cols}")

        # Combine all sources
        combined = pd.concat(list(sources.values()), axis=1)

        # Keep only columns that E022 selected
        available = [c for c in target_cols if c in combined.columns]
        missing = [c for c in target_cols if c not in combined.columns]
        if missing:
            print(f"  WARNING: Missing {len(missing)} features: {missing}")
            # Fill missing with zeros
            for col in missing:
                combined[col] = 0.0

        combined = combined[target_cols]

        # Drop rows with too many NaN
        combined = combined.dropna(thresh=len(target_cols) // 2)

        # Z-score per date
        def zscore_group(g):
            std = g.std()
            return (g - g.mean()) / std if std != 0 else g * np.nan

        combined = combined.groupby(level='date').transform(zscore_group).fillna(0)

        # Save
        out_path = FILES_DIR / f"features/cleaned_features_{horizon}d.parquet"
        combined.to_parquet(out_path)
        print(f"  Saved: {combined.shape}")

        # Sanity
        first_date = combined.index.get_level_values('date').unique()[-1]
        sample = combined.loc[first_date]
        print(f"  Last date ({first_date.date()}): mean={sample.mean().mean():.4f}, std={sample.std().mean():.4f}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Refresh data for inference")
    parser.add_argument("--no-download", action="store_true", help="Skip yfinance/FRED download, recompute from existing data")
    parser.add_argument("--ticker-file", type=str, help="File with ticker list (one per line)")
    args = parser.parse_args()

    start = time.time()

    # Load ticker list
    ohlcv_path = DATA_DIR / "ohlcv" / "sp500_ohlcv.parquet"
    if args.ticker_file:
        tickers = [t.strip() for t in open(args.ticker_file).readlines() if t.strip()]
    elif ohlcv_path.exists():
        existing = pd.read_parquet(ohlcv_path)
        tickers = list(existing.index.get_level_values('ticker').unique())
    else:
        print("ERROR: No ticker list. Provide --ticker-file or run Module 1 first.")
        sys.exit(1)

    print(f"Tickers: {len(tickers)}")

    # Step 1-3: Pull data
    if not args.no_download:
        ohlcv = pull_ohlcv(tickers)
        pull_vix_and_benchmarks()
        pull_fred_macro()
    else:
        print("\n  Skipping downloads (--no-download)")
        ohlcv = pd.read_parquet(ohlcv_path)

    # Steps 4-6: Compute features
    compute_technicals(ohlcv)
    compute_cross_sectional(ohlcv)
    refresh_fundamentals(tickers)
    compute_macro_derivatives(ohlcv)

    # Step 7: Combine + z-score
    combine_and_zscore()

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"  Data refresh complete in {elapsed:.0f}s")
    print(f"{'='*60}")
    print(f"\nNext: python inference.py --horizon 10")


if __name__ == "__main__":
    main()
