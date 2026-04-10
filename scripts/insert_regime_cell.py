"""Insert regime-aware strategy cells into E025 notebook."""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = "DIP_E025_Portfolio_Backtest.ipynb"
nb = json.load(open(nb_path, encoding='utf-8'))

md_source = """## Regime-Aware Long-Short Strategy

Improves on the blind L/S strategy by scaling long and short exposure based on market regime.

**Core idea:**
- Bullish regime → heavier long exposure, reduce shorts
- Bearish regime → heavier short exposure (bottom-K losers keep losing), reduce longs
- Neutral → balanced, smaller positions

**Regime detection (all using t-1 data, no look-ahead):**
1. **VIX signal:** 20-day MA of VIX spot. Low VIX = bullish, high = bearish.
2. **SPY trend:** SPY close vs 200-day MA. Above = bullish, below = bearish.
3. **Market breadth:** % of S&P 500 stocks with positive 50-day return.

Composite `regime_score` ∈ [-1, +1] controls position sizing continuously.
Recomputed fresh on each rebalance date using yesterday's data.

**Why not binary?** Binary regime flipping causes whipsaw — one day late on every transition.
Continuous scoring with smoothed (20-day MA) inputs avoids overreacting to 1-day spikes.
"""

code_source = '''import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════
# REGIME-AWARE LONG-SHORT STRATEGY
# ══════════════════════════════════════════════════════════════════════

RA_TOP_K = 20    # Max stocks in long leg
RA_BOT_K = 20    # Max stocks in short leg
RA_CORE_SHORT_K = 5  # Always-on core short (persistent losers)

# ── Load regime data ──
vix_df = pd.read_parquet(DATA_DIR / "vix" / "vix_term_structure.parquet")
vix_spot = vix_df["VIX_spot"].sort_index()

bench_regime = pd.read_parquet(DATA_DIR / "ohlcv" / "benchmarks_ohlcv.parquet")
spy_close = bench_regime.xs("SP500_ETF", level="ticker")["Close"].sort_index()

print("=" * 80)
print(f"REGIME-AWARE L/S: Top {RA_TOP_K} / Bottom {RA_BOT_K} (core short: {RA_CORE_SHORT_K})")
print("=" * 80)

# ── Precompute smoothed regime signals (all backward-looking) ──
vix_ma20 = vix_spot.rolling(20, min_periods=10).mean()
spy_ma200 = spy_close.rolling(200, min_periods=100).mean()

# Market breadth: % of stocks with positive 50-day return
ret_50d = returns_matrix.rolling(50).sum()  # approx 50-day cumulative return
breadth = (ret_50d > 0).mean(axis=1)  # fraction of stocks with positive 50d return

def compute_regime_score(date):
    """
    Compute regime score in [-1, +1] using data up to date (inclusive).
    +1 = very bullish, -1 = very bearish, 0 = neutral.
    All signals use smoothed (MA) values to avoid whipsaw.
    """
    scores = []

    # Signal 1: VIX level (20-day MA)
    # VIX_ma < 15 -> +1 (very calm), VIX_ma = 25 -> 0, VIX_ma > 35 -> -1 (panic)
    if date in vix_ma20.index:
        v = vix_ma20.loc[:date].iloc[-1]
        if not pd.isna(v):
            vix_signal = np.clip((25 - v) / 10, -1, 1)
            scores.append(vix_signal)

    # Signal 2: SPY trend (price vs 200-day MA)
    # SPY 10% above 200MA -> +1, at 200MA -> 0, 10% below -> -1
    if date in spy_ma200.index:
        spy_p = spy_close.loc[:date].iloc[-1]
        spy_ma = spy_ma200.loc[:date].iloc[-1]
        if spy_ma > 0 and not pd.isna(spy_ma):
            trend_signal = np.clip((spy_p / spy_ma - 1) * 10, -1, 1)
            scores.append(trend_signal)

    # Signal 3: Market breadth (% stocks with positive 50-day return)
    # >75% -> +1, 50% -> 0, <25% -> -1
    if date in breadth.index:
        b = breadth.loc[:date].iloc[-1]
        if not pd.isna(b):
            breadth_signal = np.clip((b - 0.5) * 4, -1, 1)
            scores.append(breadth_signal)

    if len(scores) == 0:
        return 0.0  # no data, neutral
    return np.mean(scores)

# ── Run regime-aware backtest ──
ra_results = {}
regime_history = {}

for model in MODELS:
    for horizon in HORIZONS:
        test_preds = predictions.get(model, {}).get(horizon, {}).get("test", pd.DataFrame())
        if test_preds.empty:
            continue

        pred_dates = sorted(test_preds.index.get_level_values("date").unique())
        rebal_dates = pred_dates[::horizon]

        daily_returns = []
        current_long_weights = {}
        current_short_weights = {}
        regime_log = []

        for date in pred_dates:
            if date in rebal_dates:
                # Compute fresh regime score using data up to yesterday
                prev_dates = [d for d in vix_ma20.index if d < date]
                regime_date = prev_dates[-1] if prev_dates else date
                regime_score = compute_regime_score(regime_date)
                regime_log.append({"date": date, "regime_score": regime_score})

                try:
                    day_preds = test_preds.loc[date]
                    if isinstance(day_preds, pd.Series):
                        day_preds = pd.DataFrame([day_preds]).T
                    if "pred_score" not in day_preds.columns:
                        continue

                    sorted_preds = day_preds.sort_values("pred_score", ascending=False)
                    long_candidates = sorted_preds.head(RA_TOP_K).index.tolist()
                    short_candidates = sorted_preds.tail(RA_BOT_K).index.tolist()

                    # ── Position sizing based on regime ──
                    # regime_score > 0: bullish -> scale up longs, scale down shorts
                    # regime_score < 0: bearish -> scale down longs, scale up shorts
                    long_scale = np.clip(0.5 + 0.5 * regime_score, 0.1, 1.0)
                    short_scale = np.clip(0.5 - 0.5 * regime_score, 0.1, 1.0)

                    # Core short: always-on bottom 5 (persistent losers, regime-independent)
                    core_short_tickers = sorted_preds.tail(RA_CORE_SHORT_K).index.tolist()
                    tactical_short_tickers = [t for t in short_candidates if t not in core_short_tickers]

                    # Build weights
                    # Long leg: scale by long_scale
                    n_long = len(long_candidates)
                    if n_long > 0:
                        w_long = long_scale / n_long
                        current_long_weights = {t: w_long for t in long_candidates}
                    else:
                        current_long_weights = {}

                    # Short leg: core shorts always on + tactical shorts scaled
                    current_short_weights = {}
                    n_core = len(core_short_tickers)
                    if n_core > 0:
                        w_core = 0.1 / n_core  # 10% allocation to core shorts always
                        for t in core_short_tickers:
                            current_short_weights[t] = w_core
                    n_tactical = len(tactical_short_tickers)
                    if n_tactical > 0:
                        tactical_budget = max(0, short_scale - 0.1)
                        w_tactical = tactical_budget / n_tactical
                        if w_tactical > 0:
                            for t in tactical_short_tickers:
                                current_short_weights[t] = w_tactical

                    # Print first rebalance
                    if len(daily_returns) == 0:
                        print(f"\\n{model} {horizon}D - First rebalance ({date.strftime('%Y-%m-%d')}):")
                        print(f"  Regime score: {regime_score:+.3f} (long_scale={long_scale:.2f}, short_scale={short_scale:.2f})")
                        print(f"  Longs: {n_long} stocks, total weight: {sum(current_long_weights.values()):.2f}")
                        print(f"  Shorts: {len(current_short_weights)} stocks (core={n_core}, tactical={n_tactical}), total weight: {sum(current_short_weights.values()):.2f}")

                except Exception as e:
                    print(f"  Rebalance error on {date}: {e}")
                    continue

            # ── Compute daily return ──
            if date not in returns_matrix.index:
                continue
            date_idx = returns_matrix.index.get_loc(date)
            if date_idx + 1 >= len(returns_matrix):
                continue
            next_date = returns_matrix.index[date_idx + 1]

            # Long leg
            long_ret = 0.0
            long_total_w = 0.0
            for t, w in current_long_weights.items():
                if t in returns_matrix.columns:
                    r = returns_matrix.loc[next_date, t]
                    if not pd.isna(r):
                        long_ret += w * r
                        long_total_w += w

            # Short leg (profit when stock goes DOWN)
            short_ret = 0.0
            short_total_w = 0.0
            for t, w in current_short_weights.items():
                if t in returns_matrix.columns:
                    r = returns_matrix.loc[next_date, t]
                    if not pd.isna(r):
                        short_ret += w * (-r)
                        short_total_w += w

            # Total portfolio return (NOT normalized to 50/50 -- regime controls allocation)
            port_ret = 0.0
            if long_total_w > 0:
                port_ret += long_ret
            if short_total_w > 0:
                port_ret += short_ret

            # Transaction costs on rebalance
            if date in rebal_dates:
                port_ret -= 2 * TRANSACTION_COST

            daily_returns.append({"date": next_date, "return": port_ret,
                                  "long_ret": long_ret, "short_ret": short_ret})

        if daily_returns:
            ret_df = pd.DataFrame(daily_returns).set_index("date")
            key = f"{model}_{horizon}d_RA"

            bench_ret = benchmark_returns["SP500"] if benchmark_returns is not None else None
            metrics = compute_performance_metrics(ret_df["return"], benchmark_returns=bench_ret)

            ra_results[key] = {
                "model": model, "horizon": horizon,
                "metrics": metrics,
                "returns": ret_df["return"],
                "long_returns": ret_df["long_ret"],
                "short_returns": ret_df["short_ret"],
            }
            regime_history[key] = pd.DataFrame(regime_log).set_index("date")

# ══════════════════════════════════════════════════════════════════════
# RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════
print("\\n" + "=" * 90)
print("REGIME-AWARE vs BLIND L/S COMPARISON")
print("=" * 90)
print(f"{'Config':<28} {'Sharpe':>8} {'AnnRet':>10} {'AnnVol':>10} {'MaxDD':>10} {'TotRet':>10}")
print("-" * 90)

for key in sorted(ra_results.keys()):
    m = ra_results[key]["metrics"]
    print(f"{key:<28} {m.get('sharpe',0):>8.2f} {m.get('annual_return',0):>9.2%} "
          f"{m.get('annual_vol',0):>9.2%} {m.get('max_drawdown',0):>9.2%} {m.get('total_return',0):>9.2%}")

print(f"\\n--- Blind L/S (for comparison) ---")
for key in sorted(ls_results.keys()):
    m = ls_results[key]["metrics"]
    print(f"{key:<28} {m.get('sharpe',0):>8.2f} {m.get('annual_return',0):>9.2%} "
          f"{m.get('annual_vol',0):>9.2%} {m.get('max_drawdown',0):>9.2%} {m.get('total_return',0):>9.2%}")

if benchmark_metrics:
    print(f"\\n{'SP500 ETF':<28} {benchmark_metrics.get('sharpe',0):>8.2f} "
          f"{benchmark_metrics.get('annual_return',0):>9.2%} "
          f"{benchmark_metrics.get('annual_vol',0):>9.2%} "
          f"{benchmark_metrics.get('max_drawdown',0):>9.2%} "
          f"{benchmark_metrics.get('total_return',0):>9.2%}")

# ══════════════════════════════════════════════════════════════════════
# PLOT: Regime-Aware vs Blind L/S Equity Curves
# ══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for h_idx, horizon in enumerate(HORIZONS):
    ax = axes[h_idx]
    for model in MODELS:
        label_name = "paper" if model == "thgnn" else "simple"

        # Regime-aware
        ra_key = f"{model}_{horizon}d_RA"
        if ra_key in ra_results:
            cum = (1 + ra_results[ra_key]["returns"]).cumprod()
            ax.plot(cum.index, cum.values, label=f"{label_name} Regime-Aware", linewidth=2)

        # Blind L/S
        ls_key = f"{model}_{horizon}d_LS"
        if ls_key in ls_results:
            cum = (1 + ls_results[ls_key]["returns"]).cumprod()
            ax.plot(cum.index, cum.values, label=f"{label_name} Blind L/S",
                    linewidth=1.5, linestyle="--", alpha=0.6)

    # Benchmark
    if benchmark_returns is not None:
        bench = benchmark_returns["SP500"]
        ra_any = [k for k in ra_results if f"_{horizon}d_" in k]
        if ra_any:
            test_start = ra_results[ra_any[0]]["returns"].index.min()
            bench_trim = bench[bench.index >= test_start]
            cum_bench = (1 + bench_trim).cumprod()
            ax.plot(cum_bench.index, cum_bench.values, label="SP500",
                    color="black", linewidth=2, linestyle=":", alpha=0.7)

    ax.axhline(y=1.0, color="gray", linestyle="-", linewidth=0.5)
    ax.set_title(f"{horizon}D Horizon", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.3)

plt.suptitle("Regime-Aware L/S vs Blind L/S vs SP500", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(plots_dir / "regime_aware_equity.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: regime_aware_equity.png")

# ══════════════════════════════════════════════════════════════════════
# PLOT: Regime Score Over Time
# ══════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 4))
for key in sorted(regime_history.keys()):
    if "5d" in key and MODELS[0] in key:  # just show one for clarity
        rh = regime_history[key]
        colors = ["green" if s > 0.2 else "red" if s < -0.2 else "gray"
                  for s in rh["regime_score"]]
        ax.bar(rh.index, rh["regime_score"], color=colors, alpha=0.7, width=3)
        ax.set_ylabel("Regime Score")
        ax.set_title("Regime Score at Rebalance Dates (5D horizon)", fontsize=12)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axhline(0.2, color="green", linewidth=0.5, linestyle="--", alpha=0.5)
        ax.axhline(-0.2, color="red", linewidth=0.5, linestyle="--", alpha=0.5)
        ax.grid(True, alpha=0.3)
        break

plt.tight_layout()
plt.savefig(plots_dir / "regime_score_history.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: regime_score_history.png")

# Store in backtest_results
for key, res in ra_results.items():
    backtest_results[key] = {
        "model": res["model"], "horizon": res["horizon"],
        "weight": "regime_aware", "metrics": res["metrics"],
        "returns": res["returns"],
    }
print(f"\\nRegime-aware results added ({len(ra_results)} configs)")
'''

def source_to_lines(text):
    """Convert text to notebook source line format."""
    lines = text.split('\n')
    result = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            result.append(line + '\n')
        else:
            if line:  # don't add empty trailing line
                result.append(line)
    return result

md_cell = {
    'cell_type': 'markdown',
    'id': 'regime_aware_md',
    'metadata': {},
    'source': source_to_lines(md_source)
}

code_cell = {
    'cell_type': 'code',
    'id': 'regime_aware_code',
    'metadata': {},
    'execution_count': None,
    'outputs': [],
    'source': source_to_lines(code_source)
}

# Insert after cell 11 (the blind L/S cell)
nb['cells'].insert(12, md_cell)
nb['cells'].insert(13, code_cell)

json.dump(nb, open(nb_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(f'Inserted 2 cells (12=markdown, 13=code) into {nb_path}')
print(f'Total cells now: {len(nb["cells"])}')
