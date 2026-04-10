# THGNN Stock Ranking Pipeline -- Specification

**Objective:** Rank S&P 500 stocks by risk-adjusted forward returns using a Temporal Heterogeneous Graph Neural Network, then construct a long/short portfolio with momentum overlay.

**Base paper:** Xiang, Cheng, Shang, Zhang & Liang, "Temporal and Heterogeneous Graph Neural Network for Financial Time Series Prediction", CIKM 2022.

**Data period:** 2000--present (~25 years). Universe: all historical S&P 500 constituents.

**Run order (first time):** Data Scraper → Label Construction → Autoencoder Residuals (optional) → Feature Selection → THGNN Training → `inference.py`

**Run order (weekly, after training):** `scripts/refresh_data.py` → `inference.py`

---

## Quick Start

### First-time setup

```bash
# 1. Install all dependencies
pip install -r requirements.txt

# 2. Run full pipeline notebooks in Jupyter (one-time, takes several hours)
#    Data_Scraper → Label_Construction → Autoencoder_Residuals (optional) → TFT_VSN_Feature_Selection → Enhanced_THGNN
#    Enhanced_THGNN saves model weights to files/models/

# 3. Launch the dashboard
python -m streamlit run app.py
```

### Weekly refresh (after first-time setup)

```bash
# Step 1 — Pull latest data + recompute features (~5–15 min)
python scripts/refresh_data.py

# Step 2 — Run inference with latest data (~1 min)
python inference.py --horizon 10

# Step 3 — Open dashboard (or hit "Refresh Rankings" if already open)
python -m streamlit run app.py
```

> **No model weights yet?** Check `files/models/` — if empty, run `Enhanced_THGNN.ipynb` in Jupyter first.
> Missing packages? Both scripts will tell you exactly what to run.

---

## Pipeline Flow

```
Data Scraper               Label Construction       Autoencoder Residuals (optional)
 - OHLCV + VWAP             - forward log returns     - Input: daily log returns
 - Technical indicators      - realised volatility     - Bottleneck: 8 latent factors
 - Fundamentals              - risk-adjusted label     - Output: residuals (actual - reconstructed)
 - Macro/VIX derivatives     - walk-forward splits     - 1 scalar per stock per day
 - Correlation graphs
   (pos/neg, sparse .npz)
        |                         |                          |
        +-------------------------+--------- ----------------+
                                  v
                    Feature Selection
                     - Drop broadcast features (~31)
                     - Hard-clip + winsorize outliers
                     - Correlation pruning (|r| > 0.80)
                     - VSN importance ranking (TFT-faithful)
                     - Cross-sectional z-score per date
                                  |
                                  v
                    Enhanced THGNN (core model)
                     - Transformer temporal encoder (2L, 8H, d=128)
                     - AE residual concatenation
                     - 3-path heterogeneous GAT (pos/neg/self)
                     - Semantic attention (learned path weights)
                     - ListNet ranking loss
                     - 5-fold walk-forward training
                                  |
                                  v
                    Portfolio_Backtest_v2.ipynb
                     - Holding period x model horizon grid
                     - Strategy variants (momentum, regime, decay)
                     - Steady growth overlays (vol target, ensemble)
                     - Final comparison + actionable picks
                                  |
                                  v
                    inference.py (live trading)
                     - Loads trained weights (no retraining)
                     - Market regime assessment
                     - ST-Window momentum overlay
                     - Outputs buy/short list with allocations
```

---

## Stage 1: Data Scraper -- Data & Graph Construction

**Universe:** All historical S&P 500 constituents (~750-850 tickers). Start 2000-01-03. Stocks kept until delisted.

**Features collected:**
- OHLCV + VWAP (6)
- Technical indicators (13): MACD (3), ADX_14, RSI_14, ROC_12, BBP_20_2, ATR_14, CMF_20, OBV_slope, log_return, return_5d, psar_direction
- Cross-sectional factors (~9): momentum_3m, momentum_12_1, vol_ratio, return_vs_market, return_vs_sector, etc.
- Fundamentals (~15): PE, PB, ROE, margins, etc.
- Stock-specific macro derivatives (~5): vix_beta, rate_sensitivity, credit_beta, vix_corr, momentum_x_vix_beta (computed but pruned in Feature Selection)
- AE residual (1, from Autoencoder Residuals)

**Horizons:** 5D and 10D only. 21D removed (weekly trading focus).

**Stale ticker filter:** `DROP_TICKERS = ["AMCR", "SW"]` -- removed due to backfilled flat prices.

**Correlation graph methodology:**
1. Daily log returns: `r(t) = ln(Close(t) / Close(t-1))`
2. 252-day trailing Pearson correlation matrix (~474 stocks)
3. Optional Marchenko-Pastur denoising (`DENOISE_CORR=True`)
4. Split into positive (co-movement) and negative (hedging) graphs
5. Top-K=20 sparsification per stock -> ~8-10% density
6. Symmetrize: `adj = max(adj, adj.T)`
7. Store as scipy sparse .npz, recomputed every `COMPUTE_EVERY` trading days

**Why 252 days:** 1 trading year filters for genuine co-movement across regimes. 60-day alternative captures mostly macro co-movement.

**Why Top-K=20:** Matches sector structure (~11 sectors x ~45 stocks), consistent density across regimes, literature standard.

### Module 6B: Stock-Specific Macro Derivatives

| Feature | Window | Formula |
|---------|--------|---------|
| `vix_beta` | 60d rolling | beta = Cov(r_i, dV/V) / Var(dV/V) |
| `rate_sensitivity` | 60d rolling | beta = Cov(r_i, dY) / Var(dY) |
| `credit_beta` | 60d rolling | beta = Cov(r_i, dS) / Var(dS) |
| `vix_corr` | 60d rolling | rho = Cov(r_i, dV/V) / (sigma_ri x sigma_dV/V) |
| `momentum_x_vix_beta` | N/A | mom3m_i x vix_beta_i |

---

## Stage 2: Label Construction

**Label formula:**
```
label(t, h) = forward_log_return(t, t+h) / realised_vol(t-20, t)
```

Dividing by volatility penalises lucky volatile stocks and rewards consistent performers.

**Walk-forward expanding window (5 folds, test 2026+):**

| Fold | Train | Val | Val regime |
|------|-------|-----|------------|
| 1 | 2000-2005 | 2006-2007 | Pre-GFC bull |
| 2 | 2000-2011 | 2012-2013 | Post-GFC recovery |
| 3 | 2000-2016 | 2017-2018 | Low-vol bull |
| 4 | 2000-2020 | 2021-2022 | Post-COVID / rate hikes |
| 5 | 2000-2024 | 2025 | Current |

Test dates: 2026-01-02 onward. Folds spaced ~5 years apart for regime diversity.

**Label date limitation:** Labels for date T require close price at T+h. The last valid 5d label date = last OHLCV date minus 5 trading days. For inference on dates beyond this, use `inference.py` (doesn't require labels).

---

## Stage 3: Autoencoder Residuals (Optional)

**Reference:** Gu, Kelly & Xiu (2021), "Autoencoder Asset Pricing Models."

**Architecture:** `474 -> [256->BN->ReLU->Drop] -> [64->BN->ReLU->Drop] -> 8 (linear) -> [64->BN->ReLU] -> [256->BN->ReLU] -> 474`

Input = one day's log returns for all stocks. Output = residual (actual - reconstructed) per stock. Captures what 8 latent market factors can't explain.

---

## Stage 4: Feature Selection

### Feature Quality Controls (64 → 21 features)

**Step 1 -- Drop NaN columns:** 1 feature with >50% missing values removed (64 → 63).

**Step 2 -- Hard-clip & winsorise:** Domain-specific clipping (e.g., BBP to [0, inf], earningsGrowth to [-1, 10], revenueGrowth to [-1, 5]), then cross-sectional 1st/99th percentile per date.

**Step 3 -- Correlation pruning:** Drop one of any pair with |r| > 0.80 (keep more unique feature) → 8 removed (63 → 55).

**Step 4 -- Drop broadcast + redundant features:** 34 features removed (55 → 21) via manually curated `DROP_FEATURES` list:
- Broadcast features (zeroed by cross-sectional z-scoring): macro (14), VIX (3), AE latent factors (8)
- Redundant/unstable: marketCap, OBV_slope, trailingEps, OBV (4)
- Noisy fundamentals: returnOnEquity, debtToEquity (2)
- Other: vol_ratio, dividendYield, abnormal_volume, earningsGrowth (3 -- note: list has 4 items but 3 slots remaining)

**Step 5 -- Cross-sectional z-score:** per date (mean=0, std=1 across ~474 stocks).

### Variable Selection Network (VSN) -- Diagnostic

**Reference:** Lim et al. (2021), "Temporal Fusion Transformers", ICLR.

VSN was used as a diagnostic tool to confirm the manual feature selection decisions, not as the primary pruning mechanism. The VSN importance analysis at 80% cumulative threshold validated that the 21 manually selected features align with learned importance.

**Final 21 features (both 5D and 10D):**
MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9, ADX_14, RSI_14, ROC_12, BBP_20_2, ATR_14, CMF_20, log_return, return_5d, psar_direction, momentum_3m, momentum_6m, momentum_12_1, return_vs_sector, trailingPE, priceToBook, revenueGrowth, beta, log_marketCap

---

## Stage 5: Enhanced THGNN Model

### Architecture (4 stages)

**Stage A -- Transformer Temporal Encoder:**
```
(N, 20, F) -> Linear(F, 128) -> + positional encoding
           -> 2-layer TransformerEncoder(d=128, 8 heads, ff=512, drop=0.2)
           -> take last timestep -> (N, 128)
```

**Stage B -- AE Residual Integration:**
```
concat([h(N,128), ae_res(N,1)]) -> Linear(129, 128) -> ReLU -> (N, 128)
```

**Stage C -- 3-Path Heterogeneous GAT:**

| Path | Adjacency | Learns |
|------|-----------|--------|
| Positive | pos_adj (co-movement) | Momentum/herding from peers |
| Negative | neg_adj (inverse) | Contrarian/regime signals |
| Self | Identity | Stock's own features only |

GAT: 8 heads x 16 dims, concatenation-based attention, Xavier init.

**Stage D -- Semantic Attention + Ranking Head:**
```
z_stack = stack([z_pos, z_neg, z_self])         # (3, N, 128)
w = softmax(Sequential(Linear->Tanh->Linear)(z_stack))  # (3, N, 1)
h_out = sum(w * z_stack, dim=0)                 # (N, 128)
score = Linear(128->64) -> LeakyReLU -> Drop -> Linear(64->1)
```

### Loss Function

```
L = ListNet(scores, labels)
```

ListNet (Cao et al. 2007): `L = -sum(softmax(labels/tau) * log_softmax(scores/tau))`. Directly optimizes the probability distribution of the full cross-sectional ranking.

### Training

Per horizon x per fold: fresh model, Adam(lr=2e-4), ReduceLROnPlateau, early stopping on val IC (patience=10). Mini-batches of 8 dates. Weighted fold ensemble (weights proportional to val IC).

### Our Enhanced THGNN vs Original THGNN

| Aspect | Original (Xiang 2022) | Our Enhanced THGNN |
|--------|----------------------|-----------|
| Temporal encoder | GRU (1 layer) | Transformer (2 layers, 8 heads) |
| Hidden dim | 128 | 128 |
| Features | 6 raw OHLCV | ~21 stock-specific (pruned) |
| Graph | 20-day corr, \|corr\|>0.1 | 252-day corr, top-K=20 |
| Loss | MSE | ListNet |
| AE integration | None | Residual concatenation |
| Validation | Simple split | 5-fold walk-forward |
| Ensemble | N/A | Weighted by fold val IC |

---

## Stage 6: Portfolio Backtest (Portfolio_Backtest_v2.ipynb)

### Structure

| Section | What it does |
|---------|-------------|
| A | Holding period x model horizon grid (5d/10d model x 1W/2W/3W/4W hold + blended) |
| B | Strategy variants per horizon (baseline, momentum, regime, Kelly, flip, sector neutral) |
| C | Momentum decay profiles (Exponential, Linear, ST-Window, Ultra-Short) |
| D | Steady growth overlays (vol targeting, ensemble blending, drawdown control) |
| E | Final comparison table — ALL strategies (including Steady overlays) |
| **E2** | **Realistic strategies only** — excludes Steady/ensemble overlays, adds Hold period column |
| F | Actionable picks: buy/short list for latest rebalance date |

### Key Strategies

**Baseline L/S:** Top 40 long / Bottom 40 short, equal weight, Monday rebalance, 2W hold with overlapping cohorts. Note: L/S strategies perform poorly — the model identifies winners well but shorts are unreliable.

**Long-Only (recommended):** Top 20 long, no shorts. Pure stock-picking. Dramatically better risk-adjusted returns than L/S because the short leg adds noise.

**Regime-Gated:** Scales position size by regime score (VIX 20MA + SPY vs 50MA). Scale ranges from 0.3 (panic) to 1.0 (calm bull). Reduces exposure in bearish regimes — lower return but smaller drawdowns and higher Sharpe.

**ST-Window Momentum Decay:**
```
MomentumScore = 0.55 * mom_5d + 0.35 * mom_10d + 0.10 * mom_21d
FinalScore = 0.60 * model_score + 0.40 * MomentumScore
```
Helps 5d model (Sharpe 2.16 → 2.20) but hurts 10d model (Sharpe 3.17 → 1.96). Use with caution.

**Steady Growth Overlays (Section D — NOT recommended for live trading):**
- Vol Target, Ensemble, Drawdown Control — these look great in backtest (Sharpe 4.6+) but rely on hindsight-optimized parameters. Section E2 excludes them for honest comparison.

### Rebalance Methods

**Overlapping (OL):** Enter a new cohort every Monday. Multiple cohorts run simultaneously. Daily portfolio return = average across all active cohorts. For 2W hold, 2 cohorts overlap; for 3W hold, 3 cohorts overlap.

**Non-Overlapping (NO):** Enter a new cohort only after the previous one exits. Full capital allocated to one batch at a time. Simpler to execute — this is how paper trading actually works.

### Backtest Results (Jan--Mar 2026) — Overlapping (Original)

| Strategy | Hold | Sharpe | AnnRet | AnnVol | MaxDD |
|----------|------|--------|--------|--------|-------|
| 10d LO + Regime K=20 | 2W | 3.23 | 24.1% | 7.5% | -4.2% |
| 10d LO Baseline K=20 | 2W | 3.17 | 39.2% | 12.4% | -7.0% |
| 5d LO + Regime K=20 | 2W | 2.47 | 19.5% | 7.9% | -5.2% |
| 5d ST-Window | 2W | 2.20 | 24.4% | 11.1% | -3.6% |
| 5d LO Baseline K=20 | 2W | 2.16 | 28.0% | 12.9% | -8.8% |
| SP500 (benchmark) | — | -1.18 | -16.9% | 14.3% | -8.9% |

### Backtest Results (Jan--Mar 2026) — Non-Overlapping (Matches Paper Trading)

| Strategy | Hold | Sharpe | AnnRet |
|----------|------|--------|--------|
| **10d LO K=20 NO** | **3W** | **4.66** | **64.48%** |
| **10d LO K=20 NO** | **2W** | **3.73** | **60.60%** |
| 10d ST-Window NO (L/S) | 2W | 2.84 | 33.04% |
| 10d LO K=20 NO | 4W | 2.11 | 26.16% |
| 10d LO K=20 (overlapping) | 2W | 2.88 | 39.42% |
| 10d LO K=20 (overlapping) | 1W | 1.94 | 30.66% |

**Key findings:**
1. **10d Long-Only dominates.** Shorts add no value — use bot_k=0.
2. **Non-overlapping outperforms overlapping** for LO strategies (Sharpe 3.73-4.66 vs 2.88-3.41).
3. **3W hold is optimal** for non-overlapping (Sharpe 4.66). But 2W hold is also strong (3.73).
4. Regime filter trades ~15% return for ~40% less volatility.

**Caution:** 3-month test period. Start with small capital.

### Rebalance Timing (Non-Overlapping, Recommended)

```
Entry:  Monday close (Week 1)     -- MOC orders by 3:45 PM
Hold:   15 trading days (3W)      -- Mon W1 through Fri W3
Exit:   Monday close (Week 4)     -- same time as next entry
```

Full capital in one batch. Run inference every 3 weeks. No overlapping cohorts.

### Rebalance Timing (Overlapping, Alternative)

```
Entry:  Monday close (every week)  -- MOC orders by 3:45 PM
Hold:   10 trading days (2W)       -- Mon W1 through Fri W2
Exit:   Monday close (Week 3)      -- same time as next entry
```

Capital split across 2 live cohorts ($50K each for $100K total). Daily return = average of all active cohorts.

---

## Stage 7: inference.py -- Live Trading

### What it does

1. Loads trained model weights from `files/models/` (no retraining)
2. Assesses market regime (VIX, SPY trend, breadth)
3. Runs THGNN inference on latest features
4. Applies ST-Window momentum overlay
5. Outputs ranked buy/short list with dollar allocations
6. Saves to `files/inference/latest_picks.csv`

### Usage

```bash
python inference.py --capital 100000                    # default (recommended)
python inference.py --capital 100000 --horizon 10       # 10d model
python inference.py --capital 50000 --top_k 20 --bot_k 0   # long-only, concentrated
python inference.py --capital 100000 --no_momentum      # pure model (recommended for 10d)
python inference.py --capital 100000 --momentum_blend 0.4   # ST-Window blend (better for 5d)
python inference.py --capital 100000 --date 2026-03-09  # specific date
```

### Key Parameters

| Parameter | Default | What it does |
|-----------|---------|-------------|
| `--horizon` | **10** | Model horizon (5d or 10d). **10d recommended** (Sharpe 3.17-3.23 vs 2.16-2.47 for 5d). |
| `--top_k` | 20 | Number of long positions. K=20 is optimal from backtest. |
| `--bot_k` | 0 | Number of short positions. **0 recommended** — shorts add no value. |
| `--capital` | 100000 | Total capital. With bot_k=0, all capital goes to longs. |
| `--momentum_blend` | 0.0 | How much momentum influences ranking. **0 recommended for 10d** (momentum hurts 10d: Sharpe 3.17→1.96). Set to 0.4 only for 5d model. |
| `--no_momentum` | off | Disables momentum overlay (sets blend to 0) |
| `--date` | latest | Run on a specific date for verification |

### Market Regime Assessment

Printed before stock picks. Uses same signals and formula as backtest regime scoring (consistent between backtest and inference). Uses VIX_spot only (no VIX derivatives):

| Signal | Source | Bullish | Bearish |
|--------|--------|---------|---------|
| VIX 20MA | `data/vix/` (VIX_spot) | < 18 | > 30 |
| SPY vs 50MA | `data/ohlcv/benchmarks` | Above | Below |
| SPY vs 200MA | same | Above | Below |
| Breadth | % stocks above 20d MA | > 60% | < 40% |

Overall score range **[-1, +1]** (bear to bull). Use to adjust position sizing:

| Score | Label | Exposure |
|-------|-------|----------|
| 0.3 to 1.0 | BULLISH / NEUTRAL-BULLISH | Full size |
| 0.0 to 0.3 | NEUTRAL | Normal |
| -0.3 to 0.0 | NEUTRAL / BEARISH | Reduce by ~25% |
| < -0.3 | BEARISH | Half size or sit out |

### Trading Schedule (Non-Overlapping, 3W Hold)

| When | Action |
|------|--------|
| Weekend before entry | Run `refresh_data.py` + `inference.py --horizon 10` |
| Monday ~3:45 PM | Place MOC orders for top 20 longs |
| Monday 4 PM | Trades execute at close = **entry price** |
| Next 3 weeks | Hold. Do nothing. |
| 4th Monday ~3:45 PM | Place MOC sell orders + new buy orders |
| 4th Monday 4 PM | Old batch exits, new batch enters = **exit price** |

Repeat every 3 weeks. Full capital ($100K) in one batch of 20 stocks ($5K each).

### Data Timing (No Look-Ahead)

```
Features:     Computed from OHLCV up to Friday close
Momentum:     5d/10d/21d trailing returns up to Friday close
Correlation:  Nearest pre-computed graph (<= Friday)
Model run:    Saturday/Sunday (uses Friday's data)
Trade:        Monday close (1 day gap = more conservative than backtest)
```

---

## Stage 8: Paper Trading P&L Tracker (scripts/track_performance.py)

### Overview

Tracks live paper trading performance by reading inference record files, looking up actual prices from local OHLCV data, and computing returns.

### Data Flow

```
Inference run (app.py / inference.py)
  -> Saves markdown record: files/inference/records/YYYY-MM-DD_{h}d.md
     Contains: ticker, sector, entry_price (close on inference date), predicted_score

Track Performance (scripts/track_performance.py)
  -> Parses all .md records
  -> Looks up exit prices from local OHLCV parquet
  -> Computes actual_return per trade
  -> Saves: files/inference/pnl_tracker.csv
```

### Trade Lifecycle

| Field | Source | Description |
|-------|--------|-------------|
| `entry_price` | Record .md file | Close price on the inference date (from OHLCV at time of inference) |
| `exit_date` | Computed | `record_date + horizon business days` (e.g. +10 bdays for 10d) |
| `exit_price` | Local OHLCV | Close price on exit_date (nearest available if exact date missing) |
| `current_price` | Local OHLCV | Latest available close price (for open trades) |
| `status` | Computed | `OPEN` if exit_date > today, `CLOSED` if exit_date <= today |

### Return Calculation

**Per-trade return:**
```
LONG:  actual_return = (exit_price - entry_price) / entry_price
SHORT: actual_return = -(exit_price - entry_price) / entry_price
```

Short returns are sign-flipped: stock dropping = positive return for shorts.

**Per-batch portfolio return (per inference date):**
```
long_ret  = mean(all LONG actual_returns in this batch)
short_ret = mean(all SHORT actual_returns in this batch)

If Long-Only (bot_k=0):  portfolio_ret = long_ret
If L/S:                   portfolio_ret = (long_ret + short_ret) / 2
```

**Cumulative return across all batches:**
```
cumulative = product(1 + portfolio_ret_i) - 1   for each batch i
```

### Current Return (for open trades)

While a trade is still open (hold period not elapsed), the tracker also computes:
```
current_return = (current_price - entry_price) / entry_price   (LONG)
current_return = -(current_price - entry_price) / entry_price  (SHORT)
```

This shows unrealized P&L based on the latest available price.

### Price Sources (Priority Order)

1. **Local OHLCV parquet** (`data/ohlcv/sp500_ohlcv.parquet`) — primary source, reliable for all dates in dataset
2. **yfinance** — fallback for missing tickers only. Known to return stale/wrong data for recent dates.

### Transaction Costs

- Backtest applies **10 bps** per leg on entry day (1 leg for LO, 2 legs for L/S)
- Paper trading tracker does **not** deduct transaction costs (tracks gross returns)

### Live Paper Trading Results (Jan--Apr 2026)

**10d Long-Only K=20 (non-overlapping, ~3W spacing):**
- 5 inference periods, 4 closed batches
- Cumulative long return: **+3.00%** (gross)
- Live IC (Spearman): **0.23**
- Backtest benchmark (NO, 3W): Sharpe 4.66, 64.48% annualized

### Usage

```bash
# Update tracker (evaluates new + re-evaluates open trades)
python scripts/track_performance.py

# Force re-evaluate everything from scratch
python scripts/track_performance.py --force
```

### Record File Format

Each inference run saves a markdown file to `files/inference/records/`:

```
Filename: 2026-01-05_10d.md

Content:
# Stock Rankings — 2026-01-05 (10D Horizon)
**Settings:** top_k=20, bot_k=0, momentum=0.00

## Market Regime
...regime assessment...

## Long Positions
| # | Ticker | Sector | Price | Score | Momentum | ... |
|---|--------|--------|-------|-------|----------|-----|
| 1 | **AAPL** | Technology | $198.50 | 0.87 | 0.02 | ... |
...
```

---

## File Reference

| File | Producer | Description |
|------|----------|-------------|
| `data/graph/daily_correlations/*.npz` | Data Scraper | Sparse pos/neg correlation graphs |
| `files/labels/label_{h}d.parquet` | Label Construction | Risk-adjusted labels per horizon |
| `files/labels/walkforward_splits.pkl` | Label Construction | 5-fold expanding window splits + test dates |
| `files/features/ae_residuals.parquet` | Autoencoder Residuals | AE residuals (1 per stock per day) |
| `files/features/cleaned_features_{h}d.parquet` | Feature Selection | Final feature matrix (manually pruned, z-scored) |
| `files/models/thgnn_extra_{h}d_fold{k}.pt` | Enhanced THGNN | Trained model checkpoints |
| `files/predictions/thgnn_extra_{h}d_predictions.csv` | Enhanced THGNN | Per-date, per-stock prediction scores |
| `files/inference/latest_picks.csv` | inference.py | Latest portfolio recommendations (overwritten each run) |
| `files/inference/full_rankings.csv` | inference.py | All ~400 stocks ranked (overwritten each run) |
| `files/inference/records/YYYY-MM-DD_{h}d.md` | inference.py | Dated markdown report — regime + picks + sector exposure per run |
| `files/inference/pnl_tracker.csv` | track_performance.py | Running P&L log — entry/exit prices, returns, status per trade |

### Script & Config Reference

| File | Purpose |
|------|---------|
| `requirements.txt` | All Python dependencies — run `pip install -r requirements.txt` once |
| `scripts/refresh_data.py` | Weekly data refresh: pull OHLCV/VIX/FRED, recompute features, z-score |
| `inference.py` | Live inference: load weights, assess regime, output buy/short list |
| `scripts/track_performance.py` | Paper trading P&L tracker — reads records, computes returns from OHLCV |
| `scripts/run_backtest.py` | Regenerate backtest charts — overlapping + non-overlapping, L/S + LO |
| `app.py` | Streamlit dashboard — run with `python -m streamlit run app.py` |

### Streamlit Dashboard (app.py)

Launch: `python -m streamlit run app.py`

**Sidebar Controls:**

| Control | Default | What it does |
|---------|---------|-------------|
| Prediction Horizon | **10d** | Which model to use. 10d recommended. |
| Momentum Blend | **0.0** | ST-Window momentum weight. 0 = pure model score. |
| Regime Filter | **ON** | Scales position $ by market regime (VIX + SPY trend). Toggle off for max return. |
| Capital | $100,000 | Total portfolio size. |
| Long positions | **20** | Top K stocks to buy. |
| Short positions | **0** | Bottom K stocks to short. 0 = long-only (recommended). |
| Inference Date | Today | Pick a past date to re-run model for that day. |

**Top 5 Recommended Setups (from backtest):**

| # | Setup | Horizon | Blend | Regime | Long | Short | Backtest Sharpe |
|---|-------|---------|-------|--------|------|-------|-----------------|
| 1 | **Best risk-adjusted** | 10d | 0.0 | ON | 20 | 0 | 3.23 |
| 2 | **Max return** | 10d | 0.0 | OFF | 20 | 0 | 3.17 (39% ann.) |
| 3 | **Conservative** | 5d | 0.0 | ON | 20 | 0 | 2.47 |
| 4 | **Momentum blend** | 5d | 0.4 | OFF | 20 | 0 | 2.20 |
| 5 | **Diversified** | 10d | 0.0 | ON | 40 | 0 | ~3.0 |

Setup #1 is the default. To switch: just change the sidebar controls.

**What the Regime Filter does:** Under the hood it reads VIX 20-day MA and SPY vs 50-day MA, then scales your dollar allocation between 30% (panic) and 100% (calm). The regime score and position scale are shown under the Market Regime gauge. When regime is OFF, you always invest 100%.

**Important notes:**
- Rankings show only stocks the model was trained on (~365 S&P 500 tickers)
- The model scores 365 stocks; the rest of S&P 500 (historical members that left the index) are excluded
- "Run Inference" re-runs the model live — takes ~30-60 seconds
- Historical dates actually re-run the model for that date (not cached)
- Backtest charts can be regenerated via "Regenerate Backtest Charts" button

### Notebook Reference

| Notebook | Purpose |
|----------|---------|
| `Data_Scraper.ipynb` | Data collection + graph construction |
| `Label_Construction.ipynb` | Forward return labels + walk-forward splits |
| `Autoencoder_Residuals.ipynb` | Autoencoder for idiosyncratic residuals |
| `TFT_VSN_Feature_Selection.ipynb` | Feature cleaning, manual pruning + VSN diagnostic, z-scoring |
| `Enhanced_THGNN.ipynb` | THGNN model training + prediction export |
| `Portfolio_Backtest_v2.ipynb` | Clean backtest: all strategies, both horizons, actionable picks |

---

## Known Issues

| Priority | Issue | Status |
|----------|-------|--------|
| FIXED | Broadcast features (macro, VIX, AE latents) zeroed by z-score | Dropped in Feature Selection |
| FIXED | VSN architecture wrong (simplified GLU) | Rewritten to match TFT paper |
| FIXED | MSE loss wrong for ranking | Replaced with ListNet |
| FIXED | Benchmark metrics computed on full history not test period | Trimmed in Backtest v2 |
| FIXED | Batch cache held GPU tensors | Caches numpy on CPU |
| FIXED | Demo fallback silently saved fake rankings (639 stocks) | Inference now only scores 365 real stocks |
| FIXED | App defaults didn't match best backtest strategy | Defaults: 10d, LO K=20, no momentum, regime ON |
| OPEN | GAT is dense O(N^2) despite sparse graph | Use sparse attention for N>500 |
| NOTE | Steady strategies (Section D) are not tradeable live | Use Section E2 for honest comparison |
| NOTE | L/S strategies near zero — short signal unreliable | Use Long-Only (bot_k=0) |
| NOTE | Momentum blend hurts 10d model (Sharpe 3.17→1.96) | Set blend=0 for 10d |
| NOTE | 3-month test period is too short for robust conclusions | Extend data and retrain |
