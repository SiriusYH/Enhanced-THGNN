# THGNN Stock Ranking -- Weekly Inference Instructions

## Quick Start

```bash
# 1. Update data (Saturday or Sunday)
jupyter nbconvert --execute Data_Scraper.ipynb              # Modules 2A, 2B, 3, 4, 5, 8B
jupyter nbconvert --execute Label_Construction.ipynb
jupyter nbconvert --execute TFT_VSN_Feature_Selection.ipynb

# 2. Run inference
python inference.py --capital 100000

# 3. Check output
cat files/inference/latest_picks.csv
```

---

## Rebalance Cycle (Every 2 Weeks)

```
WEEK 0 (prep weekend):
  Sat/Sun     Run Data_Scraper + Label_Construction + Feature_Selection + inference.py
              Review output: files/inference/latest_picks.csv

WEEK 1 (entry):
  Monday      Place MOC orders before 3:45 PM
              - Buy 40 long stocks (50% of capital, equal weight)
              - Short 40 short stocks (50% of capital, equal weight)
  Mon 4PM     Trades execute at close price. Positions are LIVE.
  Tue-Fri     Hold. Do nothing.

WEEK 2 (hold):
  Mon-Fri     Hold. Do nothing.

WEEK 3 (rebalance):
  Sat/Sun     Run Data_Scraper + Label_Construction + Feature_Selection + inference.py again
  Monday      Compare new picks vs current holdings
              - Close positions NOT in new picks
              - Open positions that ARE new
              - Keep positions that appear in both old and new
              All trades as MOC orders before 3:45 PM
  Mon 4PM     New cycle starts. Repeat.
```

**Why Monday, not Friday?** The backtest holds for exactly 10 trading days.
Entry = Monday close, exit = 3rd Monday close. The last captured return is
Friday(Week 2) -> Monday(Week 3), so you're exposed through the 2nd weekend.
Closing on Friday would miss this last return and mismatch the backtest.

---

## Step-by-Step

### Step 1: Update Data

Run Data_Scraper notebook. You only need these modules:
- **Module 2A** -- OHLCV prices (Yahoo Finance). Gets new daily bars.
- **Module 2B** -- Benchmark (SPY). Gets new SPY prices.
- **Module 3** -- Technical indicators. Recomputes RSI, SMA, etc. with new data.
- **Module 4** -- Cross-sectional features. Recomputes z-scores.
- **Module 5** -- VIX term structure. Updates VIX data.
- **Module 8B** -- Correlation graphs. Builds new daily correlation matrices.

Skip Module 1 (universe) and Module 7 (fundamentals) -- these change quarterly.

Then run Label_Construction and TFT_VSN_Feature_Selection.

### Step 2: Run Inference

```bash
python inference.py
```

Options:
```
--horizon 10           Use 10-day model (default, recommended)
--horizon 5            Use 5-day model
--top_k 40             Number of long positions (default 40)
--bot_k 40             Number of short positions (default 40)
--capital 100000       Total capital for dollar allocations
--momentum_blend 0.4   Momentum weight (0=pure model, 1=pure momentum, default 0.4)
--no_momentum          Pure model signal (no ST-Window momentum overlay)
--date 2026-03-20      Run on a specific date (default: latest available)
```

**Common configurations:**
```bash
# Default (recommended) -- 10d model, ST-Window momentum, $100K
python inference.py --capital 100000

# Pure model signal, no momentum overlay
python inference.py --capital 100000 --no_momentum

# 5d model (weaker IC, but faster signal)
python inference.py --capital 100000 --horizon 5

# Smaller basket (more concentrated, higher conviction)
python inference.py --capital 50000 --top_k 20 --bot_k 20

# Aggressive momentum (80% momentum, 20% model)
python inference.py --capital 100000 --momentum_blend 0.8

# Run on a specific past date (for verification/comparison)
python inference.py --capital 100000 --date 2026-03-09

# Long-only style (no shorts, just buy top picks)
python inference.py --capital 100000 --bot_k 0 --top_k 40
```

**Which horizon to use?**

| Setting | Test IC | NDCG@10 | Best for |
|---|---|---|---|
| `--horizon 10` (default) | 0.0508 | 0.607 | Stronger signal, recommended |
| `--horizon 5` | 0.0289 | 0.583 | Faster signal, weaker predictive power |

The 10d model is recommended because it has higher test IC (0.0508 vs 0.0289) and
better NDCG@10 (0.607 vs 0.583). The 5d model responds faster to regime changes
but its weaker signal means noisier picks.

Default applies the ST-Window momentum overlay (best strategy from backtest):
```
FinalScore = 0.60 * model_score + 0.40 * (0.55 * mom_5d + 0.35 * mom_10d + 0.10 * mom_21d)
```

**What does `--momentum_blend` (BLEND) do?**

BLEND controls how much short-term price momentum influences **which 40 stocks get picked**
(the ranking), NOT how much money goes into each stock (that's always equal weight).

- `BLEND=0.0` -- pure THGNN model prediction. Ignores recent price action entirely.
- `BLEND=0.4` -- 60% model + 40% momentum. A stock needs both a good model score
  AND recent positive momentum to rank in the top 40. This is what got Sharpe ~3.8.
- `BLEND=1.0` -- pure momentum. Ignores the model entirely (not recommended).

The momentum component uses ST-Window weights: 55% on 5-day, 35% on 10-day, 10% on 21-day
cumulative returns. This emphasizes what happened in the last 1-2 weeks over longer trends.

### Step 3: Read Output

The script outputs several sections:

**1. Market Regime Assessment** (printed first)
```
MARKET REGIME ASSESSMENT
  Overall: NEUTRAL-BULLISH (score: 0.65)  [#############.......]

  VIX:         19.3 (MA20: 20.1) -- ELEVATED
               Signal: 0.90

  SPY:         $542.30  (+1.2% vs 50MA)
               50MA: $535.80 -- ABOVE
               200MA: $510.20 -- ABOVE (+6.3%)
               52W high: $560.10  (drawdown: -3.2%)
               5d return: -1.52%   21d return: +2.30%

  Breadth:     245/450 stocks above 20d MA (54%) -- MIXED

  Regime impact on strategy:
    -> Normal exposure. Strategy should work as backtested.
```

The regime score (0.3 to 1.0) tells you how favorable conditions are:
- **0.8-1.0 (BULLISH):** Full exposure. VIX low, SPY above MAs, strong breadth.
- **0.6-0.8 (NEUTRAL-BULLISH):** Normal exposure. Strategy works as backtested.
- **0.4-0.6 (NEUTRAL):** Consider reducing position sizes proportionally.
- **< 0.4 (BEARISH):** High VIX, SPY below MAs. Consider sitting out or half-sizing.

This uses the same signals as the backtest's regime-gated variant (VIX 20MA + SPY vs 50MA).

**2. Stock Picks**
```
LONG 40 STOCKS (buy these)
  #    Ticker  Sector                    Price    Score   Mom5d      $Alloc
  1    AAPL    Information Technology   $182.50   0.9234  +0.032     $1,250
  ...

SHORT 40 STOCKS (short these)
  ...

SECTOR EXPOSURE
  Sector                          Long  Short    Net
  Information Technology             8      3     +5  <-- concentrated
  ...
```

Watch for sector concentration flags. If one sector has net > +5 or < -5, you're making
a large sector bet. The backtest didn't use sector caps, but in live trading you may want
to limit to 5-7 stocks per sector.

Files saved:
- `files/inference/latest_picks.csv` -- portfolio with side, score, weight, dollars
- `files/inference/full_rankings.csv` -- all ~400 stocks ranked

### Step 4: Execute Trades

**Timing:** Place all orders as MOC (Market-On-Close) before 3:45 PM Monday.

**Long positions** (50% of capital):
- Buy each stock in the LONG list
- Equal weight: $capital / 2 / top_k per stock
- Example: $100K capital, 40 longs = $1,250 per stock

**Short positions** (50% of capital):
- Short each stock in the SHORT list
- Equal weight: $capital / 2 / bot_k per stock

**Transaction costs:** Budget ~10 bps one-way (built into backtest).

**Using the regime to adjust exposure:**

The regime score is informational -- the default output always shows full-size allocations.
If you want to act on the regime:

| Regime Score | Action | Example ($100K capital) |
|---|---|---|
| 0.8 - 1.0 | Full size | $50K long + $50K short |
| 0.6 - 0.8 | Full size (normal) | $50K long + $50K short |
| 0.4 - 0.6 | Reduce by (1 - score) | $30K long + $30K short, $40K cash |
| < 0.4 | Half size or sit out | $25K long + $25K short, $50K cash |

This matches the backtest's "regime-gated" variant, which scaled exposure by the regime score.
In the backtest, regime-gating reduced returns but also reduced drawdowns.

### Step 5: Hold for 2 Weeks, Rebalance on 3rd Monday

Do nothing for 10 trading days (Mon Week 1 through Fri Week 2).

On the **weekend before Week 3**: re-run Steps 1-2 to get new picks.

On **Monday of Week 3**:
1. Compare new picks vs current holdings
2. Close positions NOT in new picks (MOC sell/cover)
3. Open new positions NOT in old picks (MOC buy/short)
4. Positions in BOTH old and new picks: keep, no trade needed

This minimizes turnover and transaction costs. Typically 30-50% of stocks carry over.

---

## What Data Does the Model Use?

When you run inference on Saturday, the model uses:
- **Features:** Technical indicators computed from OHLCV up to **Friday close**
- **Momentum:** 5d/10d/21d cumulative returns up to **Friday close**
- **Correlation graphs:** Nearest available pre-computed graph (up to **Friday**)
- **AE residuals:** Autoencoder mean-reversion signal (from Autoencoder_Residuals, updated periodically)

The model does NOT see Monday's data. This is slightly more conservative than the backtest (which used same-day features), but the difference is negligible.

---

## Do I Need to Retrain?

**No.** inference.py loads saved weights from `files/models/thgnn_extra_*d_fold*.pt`.

Retrain (Enhanced_THGNN) only when:
- You have 3+ months of new data since last training
- Model performance degrades noticeably (IC drops below 0.03)
- You change the feature set (TFT_VSN_Feature_Selection)

---

## Backtest Performance (Jan--Mar 2026)

Best strategy: **10d model + ST-Window momentum + 2W hold**

| Metric | Value |
|--------|-------|
| Sharpe | 4.04 |
| Annual Return | 39.6% |
| Annual Vol | 9.8% |
| Max Drawdown | -2.1% |
| Sortino | 9.80 |
| Calmar | 18.70 |

With vol targeting (8%): Sharpe 4.37, Vol 9.9%, MaxDD -1.7%

**Caution:** 3-month backtest. Out-of-sample performance will likely be lower. Start with small capital.

---

## Strategy Parameter Tuning Guide

The backtest (Portfolio_Backtest_v2.ipynb) tests multiple strategies. Below are the top 5
with their tunable parameters, defaults, and the effect of changing them.

### Strategy 1: Long-Only Equal Weight

The simplest strategy. Buy the top-ranked stocks, equal weight, hold for the rebalance period.

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `TOP_K` | 40 | 10 - 80 | Increasing TOP_K from 20 to 50 diversifies but dilutes alpha. Below 15 is very concentrated and volatile. Above 60 converges toward the index. |
| `rebalance_freq` | 10d (2 weeks) | 5d - 21d | Shorter rebalance captures faster signals but increases turnover and transaction costs. Longer rebalance reduces costs but the signal decays. 10d matches the recommended 10d horizon. |

**When to use:** You cannot or do not want to short. Simplest to execute.

### Strategy 2: Blind Long-Short (Equal Weight)

Go long top-ranked stocks, short bottom-ranked stocks, equal weight both sides.

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `LS_TOP_K` | 40 | 10 - 60 | Number of long positions. Smaller = more concentrated alpha but higher stock-specific risk. |
| `LS_BOT_K` | 40 | 10 - 60 | Number of short positions. Symmetric with TOP_K is standard. Reducing BOT_K below TOP_K creates net-long bias. |
| `rebalance_freq` | 10d | 5d - 21d | Same tradeoff as Strategy 1. |

**When to use:** You have margin and want market-neutral exposure. Pairs well with the 10d horizon.

### Strategy 3: Regime-Aware Long/Short

Scales position sizes based on the market regime score (VIX + SPY trend + breadth).
In bearish regimes, reduces exposure or shifts to a defensive short-heavy posture.

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `RA_TOP_K` | 40 | 10 - 60 | Long basket size in normal/bullish regimes. |
| `RA_BOT_K` | 40 | 10 - 60 | Short basket size in normal/bullish regimes. |
| `RA_CORE_SHORT_K` | 20 | 5 - 40 | Number of shorts kept even in bullish regimes as a hedge. Increasing this makes the strategy more defensive at all times. Decreasing it gives more net-long exposure in bull markets. |
| Regime threshold (bullish) | 0.7 | 0.6 - 0.8 | Score above this = full long exposure. Raising it makes the strategy harder to trigger into full-bull mode. |
| Regime threshold (bearish) | 0.4 | 0.3 - 0.5 | Score below this = reduced longs, heavy shorts. Lowering it means you only go defensive in extreme selloffs. |

**When to use:** You want drawdown protection and are willing to give up some upside in exchange
for smaller losses in bear markets. Backtest showed lower returns but better max-drawdown.

### Strategy 4: Momentum-Weighted Long/Short

Blends the THGNN model score with short-term price momentum to rank stocks.
The ST-Window formula weights recent momentum more heavily.

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `momentum_blend` | 0.4 | 0.0 - 0.8 | Weight on momentum vs model. 0.0 = pure model, 1.0 = pure momentum. 0.3-0.5 is the sweet spot in backtests. Above 0.6 the model signal gets drowned out. |
| `mom_5d` weight | 0.55 | 0.3 - 0.7 | Weight on 5-day momentum within the momentum component. Higher = more responsive to very recent moves, but noisier. |
| `mom_10d` weight | 0.35 | 0.2 - 0.5 | Weight on 10-day momentum. Balances recency with stability. |
| `mom_21d` weight | 0.10 | 0.0 - 0.2 | Weight on 21-day momentum. Acts as a longer-term trend filter. Setting to 0 makes momentum purely short-term. |

**Note:** The three momentum weights must sum to 1.0.

**When to use:** Default recommendation. The momentum overlay improved Sharpe in backtests
by filtering out stocks with good model scores but deteriorating price action.

### Strategy 5: Score-Weighted Long-Only

Instead of equal-weighting all TOP_K stocks, allocates more capital to higher-scored stocks.
Uses a softmax with temperature to convert scores to weights.

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `TOP_K` | 40 | 10 - 60 | Number of stocks in the portfolio. |
| `score_temperature` | 1.0 | 0.3 - 3.0 | Controls weight concentration. Lower temperature (0.3-0.5) concentrates heavily on top-scoring stocks -- the #1 pick might get 5-10x the weight of #40. Higher temperature (2.0-3.0) flattens weights toward equal weight. At temperature=1.0, weights are moderately differentiated. |

**When to use:** You believe the model's score magnitudes are meaningful (not just the ranking).
More aggressive than equal weight. Works best when model IC is high and you want to
lean harder into the top picks.

---

## Troubleshooting

**"No model weights found"**
- Run Enhanced_THGNN.ipynb first, or check that `files/models/thgnn_extra_5d_fold0.pt` exists.

**"Could not build batch for this date"**
- Features don't exist for the requested date. Run Data_Scraper + TFT_VSN_Feature_Selection first.

**Stale predictions**
- Check `files/inference/latest_picks.csv` timestamp.
- Re-run Data_Scraper to scrape latest data, then re-run inference.py.

**Want to verify backtest picks?**
- Run Portfolio_Backtest_v2.ipynb -- Section B shows which strategies were tested.
- The rebalance audit in the original Portfolio_Backtest.ipynb (Cells 32-33) logs every trade.
