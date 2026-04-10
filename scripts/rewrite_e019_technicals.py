"""
Rewrite E019 Module 3: Curated technical indicators for weekly trading.
OHLCV + VWAP already in data. This module computes overlay indicators.
Reduced from ~22 to ~13 curated features.
"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = "DIP_E019_Data_Scraper.ipynb"
nb = json.load(open(nb_path, encoding='utf-8'))

# Find Module 3 cell (id eb091ce1)
target_idx = None
for i, cell in enumerate(nb['cells']):
    if cell.get('id') == 'eb091ce1':
        target_idx = i
        break

if target_idx is None:
    print("ERROR: Could not find Module 3 cell (id=eb091ce1)")
    sys.exit(1)

print(f"Found Module 3 code cell at index {target_idx}")

new_source = '''print("=" * 70)
print("MODULE 3: TECHNICAL INDICATORS (CURATED FOR WEEKLY TRADING)")
print("=" * 70)

module3_status = "ok"
failed_tech = []

def compute_technicals(df):
    """
    Compute curated technical indicators for weekly (5D/10D) trading.
    Input: OHLCV+VWAP DataFrame with columns [Open, High, Low, Close, Volume, VWAP]
    Returns: DataFrame with technical indicator columns only.

    Features kept (13 total):
      Trend:     MACD (3 cols), ADX
      Momentum:  RSI_14, ROC_12
      Vol:       BBP_20_2, ATR_14
      Volume:    CMF_20, OBV_slope
      Returns:   log_return, return_5d
      Ref:       psar_direction
    """
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    result = pd.DataFrame(index=df.index)

    # ── Trend: MACD (12, 26, 9) — 3 features ──
    macd = ta.macd(c, fast=12, slow=26, signal=9)
    if macd is not None:
        result["MACD_12_26_9"]  = macd.iloc[:, 0]   # MACD line
        result["MACDh_12_26_9"] = macd.iloc[:, 1]   # histogram
        result["MACDs_12_26_9"] = macd.iloc[:, 2]   # signal line

    # ── Trend: ADX (14) — trend strength ──
    adx = ta.adx(h, l, c, length=14)
    if adx is not None:
        result["ADX_14"] = adx.iloc[:, 0]

    # ── Momentum: RSI (14) ──
    result["RSI_14"] = ta.rsi(c, length=14)

    # ── Momentum: ROC (12) — rate of change ──
    result["ROC_12"] = ta.roc(c, length=12)

    # ── Volatility: Bollinger Band %B (20, 2) ──
    bbands = ta.bbands(c, length=20, std=2.0)
    if bbands is not None:
        bbl_col = [col for col in bbands.columns if "BBL" in col]
        bbu_col = [col for col in bbands.columns if "BBU" in col]
        bbp_col = [col for col in bbands.columns if "BBP" in col or "BBB" in col]
        if bbp_col:
            result["BBP_20_2"] = bbands[bbp_col[0]]
        elif bbl_col and bbu_col:
            bbl = bbands[bbl_col[0]]
            bbu = bbands[bbu_col[0]]
            result["BBP_20_2"] = (c - bbl) / (bbu - bbl).replace(0, np.nan)

    # ── Volatility: ATR (14) — normalized by close ──
    atr = ta.atr(h, l, c, length=14)
    if atr is not None:
        result["ATR_14"] = atr / c  # normalize to make cross-sectionally comparable

    # ── Volume: Chaikin Money Flow (20) ──
    cmf = ta.cmf(h, l, c, v, length=20)
    if cmf is not None:
        result["CMF_20"] = cmf

    # ── Volume: OBV slope (normalized) ──
    obv = ta.obv(c, v)
    if obv is not None:
        # OBV slope over 14 days, normalized by volume to make cross-sectionally comparable
        obv_ma = obv.rolling(14).mean()
        obv_slope = obv_ma.pct_change(5)  # 5-day rate of change of smoothed OBV
        result["OBV_slope"] = obv_slope

    # ── Returns ──
    result["log_return"] = np.log(c / c.shift(1))
    result["return_5d"]  = c.pct_change(5)

    # ── Trend reference: Parabolic SAR direction ──
    psar = ta.psar(h, l, c)
    if psar is not None:
        psar_long_col  = [col for col in psar.columns if "PSARl" in col]
        psar_short_col = [col for col in psar.columns if "PSARs" in col]
        if psar_long_col and psar_short_col:
            result["psar_direction"] = np.where(
                psar[psar_long_col[0]].notna(), 1, -1
            ).astype(float)

    return result

# ── Compute for all tickers ──
tech_list = []
n_tickers = len(TICKERS)

for i, ticker in enumerate(TICKERS):
    try:
        tk = ohlcv.xs(ticker, level="ticker").copy()
        if len(tk) < 30:
            failed_tech.append((ticker, "too few rows"))
            continue
        indicators = compute_technicals(tk)
        indicators["ticker"] = ticker
        tech_list.append(indicators)
        if (i + 1) % 100 == 0 or i == n_tickers - 1:
            print(f"  {i+1}/{n_tickers} tickers processed")
    except Exception as e:
        failed_tech.append((ticker, str(e)))

if tech_list:
    tech = pd.concat(tech_list)
    tech = tech.reset_index()
    tech["date"] = pd.to_datetime(tech["date"])
    tech = tech.set_index(["date", "ticker"]).sort_index()

    tech.to_parquet(DATA_DIR / "features" / "technical_indicators.parquet")
    print(f"\\n  Technical indicators saved: {tech.shape}")
    print(f"  Features: {list(tech.columns)}")
    print(f"  Failed: {len(failed_tech)} tickers")
else:
    module3_status = "FAIL"
    module3_errors.append("No technical indicators computed")

print(f"\\nModule 3 status: {module3_status}")
'''

lines = new_source.split('\n')
source_lines = [l + '\n' for l in lines[:-1]]
if lines[-1]:
    source_lines.append(lines[-1])

nb['cells'][target_idx]['source'] = source_lines

json.dump(nb, open(nb_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(f"Rewrote Module 3 cell at index {target_idx}")
print("Curated features (13):")
print("  Trend:     MACD (3), ADX_14")
print("  Momentum:  RSI_14, ROC_12")
print("  Volatility: BBP_20_2, ATR_14 (normalized)")
print("  Volume:    CMF_20, OBV_slope")
print("  Returns:   log_return, return_5d")
print("  Reference: psar_direction")
print("REMOVED: EMA_50, EMA_200, supertrend, Stochastic, ema_spread, price_vs_ema,")
print("         return_21d, return_63d, return_126d, return_252d, realised_vol_20")
