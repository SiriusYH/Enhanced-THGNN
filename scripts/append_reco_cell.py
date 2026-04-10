import json, sys
sys.stdout.reconfigure(encoding='utf-8')

with open('Portfolio_Backtest_v2.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": ["## Actionable Picks: Latest Rebalance Recommendations\n",
               "\n",
               "Uses the best strategy (ST-Window decay, 5d model, 2W hold) to show exactly which stocks to buy/short on the next Monday rebalance."]
}

code_source = """# =============================================================================
# ACTIONABLE PICKS: What to buy/short on next Monday
# Uses best strategy: ST-Window (5d model, 2W hold)
# FinalScore = 0.60 * model_score + 0.40 * (0.55*mom_5d + 0.35*mom_10d + 0.10*mom_21d)
# =============================================================================

import pandas as pd
import numpy as np
from collections import defaultdict

model = MODELS[0]
TOP_K = 40
BOT_K = 40
ST_WINDOW = {5: 0.55, 10: 0.35, 21: 0.10, 63: 0.0, 126: 0.0}

# Use 5d model predictions (best performer with ST-Window)
test_preds = predictions[model][5].get("test", pd.DataFrame())
pred_dates = sorted(test_preds.index.get_level_values("date").unique())
monday_dates = [d for d in pred_dates if d.weekday() == 0]

# Last Monday rebalance date
last_monday = monday_dates[-1] if monday_dates else pred_dates[-1]
latest_date = pred_dates[-1]

print("=" * 90)
print("ACTIONABLE PORTFOLIO RECOMMENDATIONS")
print("=" * 90)
print(f"  Model:           thgnn_extra (5d)")
print(f"  Strategy:        ST-Window decay (Sharpe ~3.8 in backtest)")
print(f"  Blend:           60% model + 40% momentum (55% 5d + 35% 10d + 10% 21d)")
print(f"  Basket:          Top {TOP_K} long / Bottom {BOT_K} short")
print(f"  Hold:            2 weeks (close on 3rd Monday)")
print(f"  Latest data:     {latest_date.strftime('%Y-%m-%d (%A)')}")
print(f"  Last rebalance:  {last_monday.strftime('%Y-%m-%d (%A)')}")

# Get predictions for last Monday
day_preds = test_preds.loc[last_monday].copy()
if isinstance(day_preds, pd.Series):
    day_preds = pd.DataFrame([day_preds]).T

# Apply ST-Window momentum overlay
for t in day_preds.index:
    mom_score = 0.0
    for window, w in ST_WINDOW.items():
        if w == 0:
            continue
        mom_df = mom_windows[window]
        if last_monday in mom_df.index and t in mom_df.columns:
            m = mom_df.loc[last_monday, t]
            if not pd.isna(m):
                mom_score += w * m
    original = day_preds.loc[t, "pred_score"]
    day_preds.loc[t, "pred_score"] = (1 - BLEND) * original + BLEND * mom_score

sorted_preds = day_preds.sort_values("pred_score", ascending=False)
long_tickers = sorted_preds.head(TOP_K).index.tolist()
short_tickers = sorted_preds.tail(BOT_K).index.tolist()

# Get sectors
sector_map_local = {}
try:
    constituents = pd.read_parquet(DATA_DIR / "universe" / "sp500_constituents.parquet")
    sector_map_local = dict(zip(constituents["Symbol"], constituents["GICS_Sector"]))
except:
    pass

# Get latest prices
last_prices = {}
if last_monday in price_matrix.index:
    for t in long_tickers + short_tickers:
        if t in price_matrix.columns:
            p = price_matrix.loc[last_monday, t]
            if not pd.isna(p):
                last_prices[t] = p

# Get 5d momentum
mom5 = {}
if last_monday in mom_windows[5].index:
    for t in long_tickers + short_tickers:
        if t in mom_windows[5].columns:
            m = mom_windows[5].loc[last_monday, t]
            if not pd.isna(m):
                mom5[t] = m

capital = 100000
long_alloc = capital * 0.5 / TOP_K
short_alloc = capital * 0.5 / BOT_K

# === LONG PICKS ===
print(f"\\n{'=' * 90}")
print(f"  LONG {TOP_K} STOCKS (buy at Monday close)")
print(f"{'=' * 90}")
print(f"  {'#':<4} {'Ticker':<7} {'Sector':<28} {'Price':>8} {'Score':>8} {'Mom5d':>7} {'$Alloc':>9}")
print(f"  {'-' * 85}")

sector_long = defaultdict(int)
for rank, t in enumerate(long_tickers, 1):
    sector = sector_map_local.get(t, "Unknown")
    sector_long[sector] += 1
    price = last_prices.get(t, float('nan'))
    score = sorted_preds.loc[t, "pred_score"]
    m5 = mom5.get(t, 0)
    price_str = f"${price:>7.2f}" if not pd.isna(price) else "    N/A"
    print(f"  {rank:<4} {t:<7} {sector:<28} {price_str} {score:>8.4f} {m5:>+7.3f} ${long_alloc:>8,.0f}")

# === SHORT PICKS ===
print(f"\\n{'=' * 90}")
print(f"  SHORT {BOT_K} STOCKS (short at Monday close)")
print(f"{'=' * 90}")
print(f"  {'#':<4} {'Ticker':<7} {'Sector':<28} {'Price':>8} {'Score':>8} {'Mom5d':>7} {'$Alloc':>9}")
print(f"  {'-' * 85}")

sector_short = defaultdict(int)
for rank, t in enumerate(short_tickers, 1):
    sector = sector_map_local.get(t, "Unknown")
    sector_short[sector] += 1
    price = last_prices.get(t, float('nan'))
    score = sorted_preds.loc[t, "pred_score"]
    m5 = mom5.get(t, 0)
    price_str = f"${price:>7.2f}" if not pd.isna(price) else "    N/A"
    print(f"  {rank:<4} {t:<7} {sector:<28} {price_str} {score:>8.4f} {m5:>+7.3f} ${short_alloc:>8,.0f}")

# === SECTOR EXPOSURE ===
print(f"\\n{'=' * 60}")
print(f"  SECTOR EXPOSURE (net = long - short)")
print(f"{'=' * 60}")
all_sectors = sorted(set(list(sector_long.keys()) + list(sector_short.keys())))
print(f"  {'Sector':<30} {'Long':>5} {'Short':>6} {'Net':>5}")
print(f"  {'-' * 48}")
for sector in all_sectors:
    nl = sector_long.get(sector, 0)
    ns = sector_short.get(sector, 0)
    net = nl - ns
    flag = " <-- concentrated" if abs(net) >= 5 else ""
    print(f"  {sector:<30} {nl:>5} {ns:>6} {net:>+5}{flag}")

# === TIMING ===
hold_end = pd.bdate_range(last_monday, periods=11)[-1]
print(f"\\n{'=' * 90}")
print(f"  EXECUTION INSTRUCTIONS")
print(f"{'=' * 90}")
print(f"  Entry:           {last_monday.strftime('%Y-%m-%d (%A)')} at CLOSE (MOC orders by 3:45 PM)")
print(f"  Hold until:      {hold_end.strftime('%Y-%m-%d (%A)')} at CLOSE")
print(f"  Capital:         $100,000 total ($50K long + $50K short)")
print(f"  Per stock:       ${long_alloc:,.0f} long / ${short_alloc:,.0f} short")
print(f"  Transaction cost: ~10 bps per trade")
print(f"\\n  Strategy: ST-Window momentum decay (best Sharpe in backtest)")
print(f"  Formula:  FinalScore = 0.60 * THGNN_score + 0.40 * (0.55*mom5d + 0.35*mom10d + 0.10*mom21d)")
print(f"\\n  NOTE: These picks use the LAST Monday in the test set.")
print(f"        For live trading with fresh data, run: python inference.py --capital 100000")

# === SAVE CSV ===
picks = []
for t in long_tickers:
    picks.append({"ticker": t, "side": "LONG", "score": sorted_preds.loc[t, "pred_score"],
                  "mom_5d": mom5.get(t, 0), "price": last_prices.get(t, None),
                  "sector": sector_map_local.get(t, "Unknown"), "alloc_usd": long_alloc})
for t in short_tickers:
    picks.append({"ticker": t, "side": "SHORT", "score": sorted_preds.loc[t, "pred_score"],
                  "mom_5d": mom5.get(t, 0), "price": last_prices.get(t, None),
                  "sector": sector_map_local.get(t, "Unknown"), "alloc_usd": short_alloc})

picks_df = pd.DataFrame(picks)
picks_path = FILES_DIR / "backtest" / f"latest_picks_{last_monday.strftime('%Y%m%d')}.csv"
picks_df.to_csv(picks_path, index=False)
print(f"\\n  Saved picks to: {picks_path}")"""

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + '\n' for line in code_source.split('\n')[:-1]] + [code_source.split('\n')[-1]]
}

nb['cells'].append(md_cell)
nb['cells'].append(code_cell)

with open('Portfolio_Backtest_v2.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f'Appended 2 cells. Total: {len(nb["cells"])} cells')
