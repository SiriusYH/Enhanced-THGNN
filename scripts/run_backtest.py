"""
Regenerate Backtest Charts
==========================
Standalone script that re-runs the portfolio backtest and generates
all chart PNGs to files/reports/plots_v2/.

Usage:
  python scripts/run_backtest.py              # Full regeneration
  python scripts/run_backtest.py --horizon 10 # Single horizon

Requires:
  - files/predictions/thgnn_extra_{h}d_predictions.csv
  - data/ohlcv/sp500_ohlcv.parquet
  - data/ohlcv/benchmarks_ohlcv.parquet
"""

import argparse
import pickle
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
matplotlib.rcParams["figure.figsize"] = (14, 7)
matplotlib.rcParams["font.size"] = 10
np.random.seed(42)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FILES_DIR = REPO_ROOT / "files"
PLOTS_DIR = FILES_DIR / "reports" / "plots_v2"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10]
TOP_K = 40
BOT_K = 40
MODEL = "thgnn_extra"
HOLD_PERIODS = {"1W": 5, "2W": 10, "3W": 15, "4W": 20}
TRANSACTION_COST_BPS = 10
TRANSACTION_COST = TRANSACTION_COST_BPS / 10000


# ═══════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════
def compute_performance_metrics(returns_series, benchmark_returns=None, risk_free_rate=0.0):
    if returns_series.empty or len(returns_series) < 2:
        return {}
    returns_series = returns_series.dropna()
    if len(returns_series) < 2:
        return {}
    cumulative = (1 + returns_series).cumprod()
    total_return = cumulative.iloc[-1] - 1
    n_years = max(len(returns_series) / 252, 0.01)
    annual_return = (1 + total_return) ** (1 / n_years) - 1
    annual_vol = returns_series.std() * np.sqrt(252)
    sharpe = (annual_return - risk_free_rate) / max(annual_vol, 1e-8)
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    downside = returns_series[returns_series < 0].std() * np.sqrt(252)
    sortino = (annual_return - risk_free_rate) / max(downside, 1e-8)
    calmar = annual_return / max(abs(max_drawdown), 1e-8)
    ir = np.nan
    if benchmark_returns is not None:
        common = returns_series.index.intersection(benchmark_returns.index)
        if len(common) > 10:
            excess = returns_series.loc[common] - benchmark_returns.loc[common].values.flatten()[:len(common)]
            te = excess.std() * np.sqrt(252)
            ir = excess.mean() * 252 / max(te, 1e-8)
    return {
        "total_return": float(total_return), "annual_return": float(annual_return),
        "annual_vol": float(annual_vol), "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown), "sortino": float(sortino),
        "calmar": float(calmar), "ir": float(ir),
    }


# ═══════════════════════════════════════════════════════════════
# BACKTEST ENGINE — Monday-Cohort Method (matches notebook)
# ═══════════════════════════════════════════════════════════════
def run_cohort_backtest(day_predictions, returns_matrix, hold_days, top_k=TOP_K, bot_k=BOT_K,
                        score_modifier=None, benchmark_returns=None, rebal_day=0,
                        overlap=True):
    """
    Cohort-based L/S backtest — matches Portfolio_Backtest_v2.ipynb exactly.

    rebal_day: 0=Monday (default), 1=Tuesday, etc. Only rebalances on this weekday.
    overlap=True:  Enter every rebal_day (overlapping cohorts averaged) — original method.
    overlap=False: Enter every hold_days apart (non-overlapping, full capital per cohort).
    """
    sorted_dates = sorted(day_predictions.keys())
    if not sorted_dates:
        return pd.Series(dtype=float), {}

    # Filter to rebalance days only (Monday by default)
    rebal_dates = [d for d in sorted_dates if d.weekday() == rebal_day]
    if not rebal_dates:
        rebal_dates = sorted_dates  # fallback if no Mondays

    # Non-overlapping: skip rebal dates so cohorts don't overlap
    if not overlap:
        spaced = [rebal_dates[0]]
        for d in rebal_dates[1:]:
            gap = np.busday_count(spaced[-1].date(), d.date())
            if gap >= hold_days:
                spaced.append(d)
        rebal_dates = spaced

    cohort_returns = {}
    for date in rebal_dates:
        preds = day_predictions[date]
        if score_modifier:
            preds = score_modifier(preds, date)
        sorted_preds = sorted(preds.items(), key=lambda x: x[1], reverse=True)
        longs = [t for t, _ in sorted_preds[:top_k]]
        shorts = [t for t, _ in sorted_preds[-bot_k:]]

        date_loc = returns_matrix.index.get_loc(date) if date in returns_matrix.index else None
        if date_loc is None:
            continue

        for d in range(1, hold_days + 1):
            if date_loc + d >= len(returns_matrix):
                break
            ret_date = returns_matrix.index[date_loc + d]
            long_rets = returns_matrix.loc[ret_date, longs].dropna()
            short_rets = returns_matrix.loc[ret_date, shorts].dropna()
            long_ret = long_rets.mean() if len(long_rets) > 0 else 0
            short_ret = -short_rets.mean() if len(short_rets) > 0 else 0
            if bot_k == 0:
                portfolio_ret = long_ret          # long-only: full capital long
            elif top_k == 0:
                portfolio_ret = short_ret         # short-only
            else:
                portfolio_ret = (long_ret + short_ret) / 2  # L/S
            # Transaction cost on first day of cohort
            if d == 1:
                n_legs = (1 if top_k > 0 else 0) + (1 if bot_k > 0 else 0)
                portfolio_ret -= TRANSACTION_COST * n_legs
            if ret_date not in cohort_returns:
                cohort_returns[ret_date] = [portfolio_ret]
            else:
                cohort_returns[ret_date].append(portfolio_ret)

    # Average overlapping cohorts for each day
    daily_returns = pd.Series({d: np.mean(r) for d, r in cohort_returns.items()}).sort_index()
    metrics = compute_performance_metrics(daily_returns, benchmark_returns)
    return daily_returns, metrics


# ═══════════════════════════════════════════════════════════════
# PLOT FUNCTIONS
# ═══════════════════════════════════════════════════════════════
def plot_equity_curves(results_dict, title, filename, benchmark_returns=None, benchmark=True):
    fig, ax = plt.subplots(figsize=(16, 8))
    cmap = plt.cm.tab20
    sorted_items = sorted(results_dict.items(),
                          key=lambda x: x[1]["metrics"].get("sharpe", -99), reverse=True)
    for i, (name, data) in enumerate(sorted_items):
        cum = (1 + data["returns"]).cumprod()
        first_date = cum.index[0] - pd.offsets.BDay(1)
        cum = pd.concat([pd.Series([1.0], index=[first_date]), cum])
        s = data["metrics"].get("sharpe", 0)
        lw = 2.5 if i < 3 else 1.2
        al = 1.0 if i < 3 else 0.6
        ax.plot(cum.index, cum.values, label=f"{name} (S={s:.2f})",
                linewidth=lw, alpha=al, color=cmap(i / max(len(results_dict), 1)))
    if benchmark and benchmark_returns is not None:
        bench = benchmark_returns["SP500"]
        first_ret = sorted_items[0][1]["returns"] if sorted_items else None
        if first_ret is not None:
            bench_aligned = bench.reindex(first_ret.index).dropna()
            if len(bench_aligned) > 0:
                bench_cum = (1 + bench_aligned).cumprod()
                first_date = bench_cum.index[0] - pd.offsets.BDay(1)
                bench_cum = pd.concat([pd.Series([1.0], index=[first_date]), bench_cum])
                ax.plot(bench_cum.index, bench_cum.values, "k-.", label="SP500",
                        linewidth=2, alpha=0.7)
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Cumulative Return (starts at 1.0)")
    ax.set_xlabel("Date")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def plot_strategy_comparison(results_dict, title, filename, benchmark_returns=None):
    """Create strategy comparison table as CSV + bar chart image per horizon."""
    rows = []
    for name, data in results_dict.items():
        m = data["metrics"]
        rows.append({
            "Strategy": name, "Sharpe": m.get("sharpe", np.nan),
            "AnnRet": m.get("annual_return", np.nan),
            "AnnVol": m.get("annual_vol", np.nan),
            "MaxDD": m.get("max_drawdown", np.nan),
            "TotRet": m.get("total_return", np.nan),
            "Sortino": m.get("sortino", np.nan),
            "Calmar": m.get("calmar", np.nan),
        })
    df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False)
    df.to_csv(FILES_DIR / "reports" / "strategy_comparison.csv", index=False)
    print(f"  Saved: strategy_comparison.csv ({len(df)} strategies)")

    # Generate per-horizon strategy bar charts
    for h in [5, 10]:
        h_rows = df[df["Strategy"].str.startswith(f"{h}d")]
        if h_rows.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for ax, col, label in zip(axes, ["Sharpe", "AnnRet", "MaxDD"],
                                        ["Sharpe Ratio", "Annual Return", "Max Drawdown"]):
            colors = ["#00e676" if v > 0 else "#ff3b5b" for v in h_rows[col]]
            ax.barh(h_rows["Strategy"], h_rows[col], color=colors, alpha=0.8)
            ax.set_xlabel(label)
            ax.grid(True, alpha=0.3, axis="x")
        fig.suptitle(f"{h}D Strategies — Performance Comparison", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"section_b_{h}d_strategies.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: section_b_{h}d_strategies.png")


def plot_longonly_vs_ls(grid_results, returns_matrix, benchmark_returns):
    """Long-only vs Long-Short comparison for best strategies."""
    # Find the best L/S strategy
    best_key = max(grid_results, key=lambda k: grid_results[k]["metrics"].get("sharpe", -99))
    best_returns = grid_results[best_key]["returns"]

    fig, ax = plt.subplots(figsize=(16, 8))

    # L/S equity
    cum_ls = (1 + best_returns).cumprod()
    first_date = cum_ls.index[0] - pd.offsets.BDay(1)
    cum_ls = pd.concat([pd.Series([1.0], index=[first_date]), cum_ls])
    s_ls = grid_results[best_key]["metrics"].get("sharpe", 0)
    ax.plot(cum_ls.index, cum_ls.values, label=f"Long-Short: {best_key} (S={s_ls:.2f})",
            linewidth=2.5, color="#00e676")

    # SP500 benchmark
    if benchmark_returns is not None:
        bench = benchmark_returns["SP500"].reindex(best_returns.index).dropna()
        if len(bench) > 0:
            cum_bench = (1 + bench).cumprod()
            first_date = cum_bench.index[0] - pd.offsets.BDay(1)
            cum_bench = pd.concat([pd.Series([1.0], index=[first_date]), cum_bench])
            ax.plot(cum_bench.index, cum_bench.values, "k-.", label="SP500", linewidth=2, alpha=0.7)

    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    ax.set_title("Long-Only (SP500) vs Long-Short Strategy", fontsize=14, fontweight="bold")
    ax.set_ylabel("Cumulative Return")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "section_a2_longonly_vs_short.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: section_a2_longonly_vs_short.png")


def plot_ic_decay(predictions, returns_matrix, horizons):
    """IC decay analysis — how signal alpha decays over forward days."""
    for horizon in horizons:
        if horizon not in predictions:
            continue
        pred_df = predictions[horizon]
        score_col = [c for c in pred_df.columns if "score" in c.lower() or "pred" in c.lower()]
        score_col = score_col[0] if score_col else pred_df.columns[0]

        decay_days = list(range(1, 21))
        ics = []
        for fwd in decay_days:
            day_ics = []
            for date in pred_df.index.get_level_values("date").unique():
                day_data = pred_df.loc[date]
                if isinstance(day_data, pd.Series):
                    continue
                tickers = day_data.index.get_level_values("ticker") if isinstance(day_data.index, pd.MultiIndex) else day_data.index
                scores = day_data[score_col].values

                date_loc = returns_matrix.index.get_loc(date) if date in returns_matrix.index else None
                if date_loc is None or date_loc + fwd >= len(returns_matrix):
                    continue
                fwd_rets = returns_matrix.iloc[date_loc + 1:date_loc + 1 + fwd].sum()
                common = [t for t in tickers if t in fwd_rets.index]
                if len(common) < 20:
                    continue
                ticker_scores = dict(zip(tickers, scores))
                s = [ticker_scores[t] for t in common]
                r = [fwd_rets[t] for t in common]
                ic, _ = spearmanr(s, r)
                if not np.isnan(ic):
                    day_ics.append(ic)
            ics.append(np.mean(day_ics) if day_ics else 0)

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["#00e676" if ic > 0 else "#ff3b5b" for ic in ics]
        ax.bar(decay_days, ics, color=colors, alpha=0.8)
        ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"{horizon}D Model — IC Decay over Forward Days", fontsize=14, fontweight="bold")
        ax.set_xlabel("Forward Days")
        ax.set_ylabel("Mean Spearman IC")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"section_c_decay_{horizon}d.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: section_c_decay_{horizon}d.png")


def plot_scatter_and_growth(predictions, returns_matrix, grid_results, horizons):
    """Return scatter plot and steady growth periods."""
    # Scatter: predicted score vs actual forward return
    all_scores, all_rets = [], []
    for horizon in horizons:
        if horizon not in predictions:
            continue
        pred_df = predictions[horizon]
        score_col = [c for c in pred_df.columns if "score" in c.lower() or "pred" in c.lower()]
        score_col = score_col[0] if score_col else pred_df.columns[0]
        for date in pred_df.index.get_level_values("date").unique():
            day_data = pred_df.loc[date]
            if isinstance(day_data, pd.Series):
                continue
            tickers = day_data.index.get_level_values("ticker") if isinstance(day_data.index, pd.MultiIndex) else day_data.index
            date_loc = returns_matrix.index.get_loc(date) if date in returns_matrix.index else None
            if date_loc is None or date_loc + horizon >= len(returns_matrix):
                continue
            fwd_rets = returns_matrix.iloc[date_loc + 1:date_loc + 1 + horizon].sum()
            for t, s in zip(tickers, day_data[score_col].values):
                if t in fwd_rets.index and not np.isnan(fwd_rets[t]):
                    all_scores.append(s)
                    all_rets.append(fwd_rets[t])

    if all_scores:
        fig, ax = plt.subplots(figsize=(10, 8))
        # Subsample for readability
        n = len(all_scores)
        idx = np.random.choice(n, min(5000, n), replace=False)
        ax.scatter([all_scores[i] for i in idx], [all_rets[i] for i in idx],
                   alpha=0.1, s=5, color="#4db8ff")
        ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
        ax.axvline(np.median(all_scores), color="#ffc107", linestyle="--", alpha=0.5, label="Median score")
        ax.set_xlabel("Predicted Score")
        ax.set_ylabel("Actual Forward Return")
        ax.set_title("Predicted Score vs Actual Return", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "section_d_scatter.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: section_d_scatter.png")

    # Steady growth: rolling 20-day return of best strategy
    best_key = max(grid_results, key=lambda k: grid_results[k]["metrics"].get("sharpe", -99))
    best_returns = grid_results[best_key]["returns"]
    if len(best_returns) > 20:
        fig, ax = plt.subplots(figsize=(14, 5))
        rolling_ret = best_returns.rolling(20).sum()
        colors = ["#00e676" if v > 0 else "#ff3b5b" for v in rolling_ret.dropna()]
        ax.bar(rolling_ret.dropna().index, rolling_ret.dropna().values, color=colors, alpha=0.6, width=2)
        ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"Rolling 20-Day Return — {best_key}", fontsize=14, fontweight="bold")
        ax.set_ylabel("20-Day Return")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "section_d_steady_growth.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: section_d_steady_growth.png")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Regenerate backtest charts")
    parser.add_argument("--horizon", type=int, help="Single horizon (5 or 10)")
    args = parser.parse_args()

    horizons = [args.horizon] if args.horizon else HORIZONS
    print(f"Running backtest for horizons: {horizons}")

    # Load data
    print("\nLoading data...")
    ohlcv = pd.read_parquet(DATA_DIR / "ohlcv" / "sp500_ohlcv.parquet").reset_index()
    ohlcv.columns = [c.lower() for c in ohlcv.columns]
    ohlcv = ohlcv.sort_values(["ticker", "date"])
    ohlcv["ret"] = ohlcv.groupby("ticker")["close"].pct_change()
    returns_matrix = ohlcv.pivot(index="date", columns="ticker", values="ret").sort_index()
    print(f"  Returns: {returns_matrix.shape}")

    bench_df = pd.read_parquet(DATA_DIR / "ohlcv" / "benchmarks_ohlcv.parquet").reset_index()
    bench_df.columns = [c.lower() for c in bench_df.columns]
    spy = bench_df[bench_df["ticker"] == "SP500_ETF"].sort_values("date").copy()
    spy["ret"] = spy["close"].pct_change()
    spy = spy.set_index("date")
    benchmark_returns = spy[["ret"]].rename(columns={"ret": "SP500"}).dropna()

    mom_5d = returns_matrix.rolling(5, min_periods=3).sum()
    mom_10d = returns_matrix.rolling(10, min_periods=5).sum()
    mom_21d = returns_matrix.rolling(21, min_periods=10).sum()

    # ST-Window momentum modifier (default strategy)
    def make_st_momentum(day_preds, date):
        """ST-Window: 0.55*mom_5d + 0.35*mom_10d + 0.10*mom_21d, 40% blend."""
        modified = {}
        for ticker, score in day_preds.items():
            m5 = mom_5d.loc[date, ticker] if (date in mom_5d.index and ticker in mom_5d.columns) else 0
            m10 = mom_10d.loc[date, ticker] if (date in mom_10d.index and ticker in mom_10d.columns) else 0
            m21 = mom_21d.loc[date, ticker] if (date in mom_21d.index and ticker in mom_21d.columns) else 0
            if pd.isna(m5): m5 = 0
            if pd.isna(m10): m10 = 0
            if pd.isna(m21): m21 = 0
            mom = 0.55 * m5 + 0.35 * m10 + 0.10 * m21
            modified[ticker] = 0.6 * score + 0.4 * mom
        return modified

    # Load predictions
    predictions = {}
    splits_path = FILES_DIR / "labels" / "walkforward_splits.pkl"
    wf_splits = None
    if splits_path.exists():
        with open(splits_path, "rb") as f:
            wf_splits = pickle.load(f)

    for horizon in horizons:
        pred_path = FILES_DIR / "predictions" / f"{MODEL}_{horizon}d_predictions.csv"
        if not pred_path.exists():
            print(f"  ERROR: {pred_path} not found")
            continue
        df = pd.read_csv(pred_path, parse_dates=["date"])
        if not isinstance(df.index, pd.MultiIndex):
            df = df.set_index(["date", "ticker"])
        if wf_splits:
            test_dates = set(wf_splits.get("test_dates", []))
            test_mask = df.index.get_level_values("date").isin(test_dates)
            predictions[horizon] = df[test_mask]
        else:
            predictions[horizon] = df
        print(f"  {horizon}d predictions: {len(predictions[horizon])}")

    # Build day_predictions dict per horizon
    grid_results = {}
    for horizon in horizons:
        if horizon not in predictions:
            continue
        pred_df = predictions[horizon]
        score_col = [c for c in pred_df.columns if "score" in c.lower() or "pred" in c.lower()]
        score_col = score_col[0] if score_col else pred_df.columns[0]

        day_predictions = {}
        for date in pred_df.index.get_level_values("date").unique():
            day_data = pred_df.loc[date]
            if isinstance(day_data, pd.Series):
                continue
            day_predictions[date] = dict(zip(
                day_data.index.get_level_values("ticker") if isinstance(day_data.index, pd.MultiIndex) else day_data.index,
                day_data[score_col].values
            ))

        # ── Primary: ST-Window + Monday cohort (matches notebook) ──
        for hold_name, hold_days in HOLD_PERIODS.items():
            key = f"{horizon}d ST-Window, {hold_name} hold"
            print(f"  Running: {key}...")
            returns, metrics = run_cohort_backtest(
                day_predictions, returns_matrix, hold_days,
                score_modifier=make_st_momentum,
                benchmark_returns=benchmark_returns
            )
            grid_results[key] = {"returns": returns, "metrics": metrics}
            s = metrics.get("sharpe", 0)
            ar = metrics.get("annual_return", 0)
            print(f"    Sharpe={s:.2f}, AnnRet={ar:.2%}")

        # ── Baseline: Raw model (no momentum) for comparison ──
        for hold_name, hold_days in [("2W", 10)]:
            key = f"{horizon}d raw model, {hold_name} hold"
            print(f"  Running: {key}...")
            returns, metrics = run_cohort_backtest(
                day_predictions, returns_matrix, hold_days,
                benchmark_returns=benchmark_returns
            )
            grid_results[key] = {"returns": returns, "metrics": metrics}
            s = metrics.get("sharpe", 0)
            print(f"    Sharpe={s:.2f}")

        # ── Non-Overlapping: enter every hold_days, no overlap ──
        for hold_name, hold_days in HOLD_PERIODS.items():
            # L/S non-overlapping
            key = f"{horizon}d ST-Window NO, {hold_name} hold"
            print(f"  Running: {key}...")
            returns, metrics = run_cohort_backtest(
                day_predictions, returns_matrix, hold_days,
                score_modifier=make_st_momentum,
                benchmark_returns=benchmark_returns,
                overlap=False,
            )
            grid_results[key] = {"returns": returns, "metrics": metrics}
            s = metrics.get("sharpe", 0)
            ar = metrics.get("annual_return", 0)
            print(f"    Sharpe={s:.2f}, AnnRet={ar:.2%}")

        # ── Long-Only K=20: overlapping + non-overlapping ──
        LO_K = 20
        for hold_name, hold_days in HOLD_PERIODS.items():
            # Long-only overlapping (weekly Monday entry)
            key = f"{horizon}d LO K={LO_K}, {hold_name} hold"
            print(f"  Running: {key}...")
            returns, metrics = run_cohort_backtest(
                day_predictions, returns_matrix, hold_days,
                top_k=LO_K, bot_k=0,
                score_modifier=make_st_momentum,
                benchmark_returns=benchmark_returns,
                overlap=True,
            )
            grid_results[key] = {"returns": returns, "metrics": metrics}
            s = metrics.get("sharpe", 0)
            ar = metrics.get("annual_return", 0)
            print(f"    Sharpe={s:.2f}, AnnRet={ar:.2%}")

            # Long-only non-overlapping (enter every hold_days)
            key = f"{horizon}d LO K={LO_K} NO, {hold_name} hold"
            print(f"  Running: {key}...")
            returns, metrics = run_cohort_backtest(
                day_predictions, returns_matrix, hold_days,
                top_k=LO_K, bot_k=0,
                score_modifier=make_st_momentum,
                benchmark_returns=benchmark_returns,
                overlap=False,
            )
            grid_results[key] = {"returns": returns, "metrics": metrics}
            s = metrics.get("sharpe", 0)
            ar = metrics.get("annual_return", 0)
            print(f"    Sharpe={s:.2f}, AnnRet={ar:.2%}")

    if not grid_results:
        print("ERROR: No results to plot")
        return

    # Generate plots
    print("\nGenerating charts...")

    # Per-horizon hold period plots
    for horizon in horizons:
        h_results = {k: v for k, v in grid_results.items() if k.startswith(f"{horizon}d")}
        if h_results:
            plot_equity_curves(h_results,
                f"{horizon}D Model -- All Strategies",
                f"section_a_{horizon}d_holds.png",
                benchmark_returns=benchmark_returns)

    # Best holds head-to-head
    best_per_horizon = {}
    for horizon in horizons:
        h_results = {k: v for k, v in grid_results.items() if k.startswith(f"{horizon}d")}
        if h_results:
            best_key = max(h_results, key=lambda k: h_results[k]["metrics"].get("sharpe", -99))
            best_per_horizon[best_key] = h_results[best_key]

    if best_per_horizon:
        plot_equity_curves(best_per_horizon,
            "Best Strategy per Horizon -- Head to Head",
            "section_a_best_holds.png",
            benchmark_returns=benchmark_returns)

    # Strategy comparison table + per-horizon bar charts
    plot_strategy_comparison(grid_results, "All Strategies", "strategy_comparison.csv",
                            benchmark_returns=benchmark_returns)

    # Long-only vs Long-Short
    plot_longonly_vs_ls(grid_results, returns_matrix, benchmark_returns)

    # Drawdown chart
    fig, ax = plt.subplots(figsize=(16, 5))
    top_strategies = sorted(grid_results.items(),
                            key=lambda x: x[1]["metrics"].get("sharpe", -99), reverse=True)[:5]
    for name, result in top_strategies:
        cum = (1 + result["returns"]).cumprod()
        running_max = cum.cummax()
        drawdown = (cum - running_max) / running_max
        sharpe = result["metrics"].get("sharpe", 0)
        ax.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, label=f"{name} (S={sharpe:.2f})")
    ax.set_title("Drawdown -- Top 5 Strategies by Sharpe", fontsize=14, fontweight="bold")
    ax.set_ylabel("Drawdown")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "drawdown_top_strategies.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: drawdown_top_strategies.png")

    # IC Decay charts
    plot_ic_decay(predictions, returns_matrix, horizons)

    # Scatter + steady growth
    plot_scatter_and_growth(predictions, returns_matrix, grid_results, horizons)

    print(f"\nAll charts saved to: {PLOTS_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
