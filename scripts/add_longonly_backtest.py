"""
Add Long-Only and Pure-Short with multiple K sizes + Drawdown curves
to Portfolio_Backtest_v2.
"""
import json
import sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = "Portfolio_Backtest_v2.ipynb"
nb = json.load(open(nb_path, encoding='utf-8'))

# Remove old Section A2 if it exists (from previous run)
cells_to_remove = []
for i, cell in enumerate(nb['cells']):
    cid = cell.get('id', '')
    if cid in ('section_a2_md', 'section_a2_code'):
        cells_to_remove.append(i)
for idx in sorted(cells_to_remove, reverse=True):
    del nb['cells'][idx]
    print(f"Removed old Section A2 cell at index {idx}")

md_source = """## Section A2: Long-Only vs Pure-Short vs L/S (Multiple K Sizes)

Tests each leg independently across K = 20, 40, 50 to find where alpha comes from:
- **Long-Only:** Buy top-K, equal weight, no shorts. Pure stock-picking.
- **Pure-Short:** Short bottom-K, equal weight, no longs. Profit from losers.
- **L/S (from Section A):** Both legs, 50/50 capital split.

Also plots **drawdown curves** for top strategies.
"""

code_source = '''print("=" * 120)
print("SECTION A2: LONG-ONLY vs PURE-SHORT (K = 20, 40, 50)")
print("=" * 120)

model = MODELS[0]
K_SIZES = [20, 40, 50]
all_a2 = {}

for horizon in HORIZONS:
    test_preds = predictions[model][horizon].get("test", pd.DataFrame())
    if test_preds.empty:
        continue

    for top_k in K_SIZES:
        for hold_label, hold_days in HOLD_PERIODS.items():
            pred_dates = sorted(test_preds.index.get_level_values("date").unique())
            monday_dates = [d for d in pred_dates if d.weekday() == 0]
            if not monday_dates:
                monday_dates = pred_dates[::5]

            for mode in ["long_only", "short_only"]:
                daily_returns_list = {}

                for rebal_date in monday_dates:
                    try:
                        day_preds = test_preds.loc[rebal_date].copy()
                        if isinstance(day_preds, pd.Series):
                            day_preds = pd.DataFrame([day_preds]).T
                        if "pred_score" not in day_preds.columns:
                            continue
                    except KeyError:
                        continue

                    sorted_preds = day_preds.sort_values("pred_score", ascending=False)
                    long_tickers = sorted_preds.head(top_k).index.tolist()
                    short_tickers = sorted_preds.tail(top_k).index.tolist()

                    try:
                        start_idx = trading_dates.index(rebal_date)
                    except ValueError:
                        continue

                    end_idx = min(start_idx + hold_days, len(trading_dates) - 1)
                    cohort_dates = trading_dates[start_idx:end_idx + 1]

                    w = 1.0 / top_k

                    for i, date in enumerate(cohort_dates[:-1]):
                        next_date = cohort_dates[i + 1]

                        if mode == "long_only":
                            ret, valid = 0.0, 0.0
                            for t in long_tickers:
                                if t in returns_matrix.columns:
                                    r = returns_matrix.loc[next_date, t]
                                    if not pd.isna(r):
                                        ret += w * r
                                        valid += w
                            if valid < 0.01:
                                continue
                            cohort_ret = ret / valid
                        else:  # short_only
                            ret, valid = 0.0, 0.0
                            for t in short_tickers:
                                if t in returns_matrix.columns:
                                    r = returns_matrix.loc[next_date, t]
                                    if not pd.isna(r):
                                        ret += w * r
                                        valid += w
                            if valid < 0.01:
                                continue
                            cohort_ret = -(ret / valid)  # profit when shorts drop

                        if i == 0:
                            cohort_ret -= TRANSACTION_COST * 0.25  # one-leg only

                        if next_date not in daily_returns_list:
                            daily_returns_list[next_date] = []
                        daily_returns_list[next_date].append(cohort_ret)

                ret_series = pd.Series(
                    {d: np.mean(rets) for d, rets in daily_returns_list.items()}
                ).sort_index()

                if len(ret_series) < 5:
                    continue

                metrics = compute_performance_metrics(
                    ret_series,
                    benchmark_returns=benchmark_returns["SP500"].loc[
                        ret_series.index[0]:ret_series.index[-1]
                    ]
                )

                mode_name = "Long-Only" if mode == "long_only" else "Pure-Short"
                key = f"{horizon}d | {mode_name} K={top_k} | {hold_label}"
                all_a2[key] = {"returns": ret_series, "metrics": metrics}

                m = metrics
                print(f"  {key}: Sharpe={m.get('sharpe',0):.2f}, "
                      f"AnnRet={m.get('annual_return',0):.2%}, "
                      f"MaxDD={m.get('max_drawdown',0):.2%}, "
                      f"TotRet={m.get('total_return',0):.2%}")

# ── Summary Table ──
print("\\n" + "=" * 120)
print("LONG-ONLY vs PURE-SHORT COMPARISON (sorted by Sharpe)")
print("=" * 120)
print(f"{'Strategy':<45} {'Sharpe':>8} {'AnnRet':>10} {'AnnVol':>10} {'MaxDD':>8} {'TotRet':>10} {'Sortino':>8}")
print("-" * 120)

for key in sorted(all_a2.keys(), key=lambda k: all_a2[k]["metrics"].get("sharpe", -99), reverse=True):
    m = all_a2[key]["metrics"]
    print(f"{key:<45} {m.get('sharpe',0):>8.2f} {m.get('annual_return',0):>9.2%} "
          f"{m.get('annual_vol',0):>9.2%} {m.get('max_drawdown',0):>7.2%} "
          f"{m.get('total_return',0):>9.2%} {m.get('sortino',0):>8.2f}")

# Add L/S from Section A for reference
print(f"\\n--- L/S from Section A (for comparison) ---")
for key in sorted(grid_results.keys(), key=lambda k: grid_results[k]["metrics"].get("sharpe", -99), reverse=True)[:4]:
    m = grid_results[key]["metrics"]
    print(f"{key:<45} {m.get('sharpe',0):>8.2f} {m.get('annual_return',0):>9.2%} "
          f"{m.get('annual_vol',0):>9.2%} {m.get('max_drawdown',0):>7.2%} "
          f"{m.get('total_return',0):>9.2%} {m.get('sortino',0):>8.2f}")

bench_m = compute_performance_metrics(
    benchmark_returns["SP500"].loc[list(all_a2.values())[0]["returns"].index[0]:],
)
print(f"{'SP500 (benchmark)':<45} {bench_m.get('sharpe',0):>8.2f} {bench_m.get('annual_return',0):>9.2%} "
      f"{bench_m.get('annual_vol',0):>9.2%} {bench_m.get('max_drawdown',0):>7.2%} "
      f"{bench_m.get('total_return',0):>9.2%} {bench_m.get('sortino',0):>8.2f}")

# ── Equity Curves: Best hold (2W) for each mode × K ──
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for h_idx, horizon in enumerate(HORIZONS):
    ax = axes[h_idx]
    for mode, ls in [("Long-Only", "-"), ("Pure-Short", "--")]:
        for k in K_SIZES:
            key = f"{horizon}d | {mode} K={k} | 2W"
            if key in all_a2:
                cum = (1 + all_a2[key]["returns"]).cumprod()
                cum = pd.concat([pd.Series([1.0], index=[cum.index[0] - pd.Timedelta(days=1)]), cum])
                ax.plot(cum.index, cum.values, linestyle=ls,
                        label=f"{mode} K={k}", linewidth=1.5 if k == 40 else 1.0,
                        alpha=1.0 if k == 40 else 0.5)

    # L/S from Section A
    ls_key = f"{horizon}d model, 2W hold"
    if ls_key in grid_results:
        cum = (1 + grid_results[ls_key]["returns"]).cumprod()
        cum = pd.concat([pd.Series([1.0], index=[cum.index[0] - pd.Timedelta(days=1)]), cum])
        ax.plot(cum.index, cum.values, linestyle="-.", color="green",
                label="L/S K=40", linewidth=2)

    # SPY
    bench = benchmark_returns["SP500"]
    first = list(all_a2.values())[0]["returns"].index[0]
    b = bench.loc[first:]
    cum_b = (1 + b).cumprod()
    cum_b = pd.concat([pd.Series([1.0], index=[cum_b.index[0] - pd.Timedelta(days=1)]), cum_b])
    ax.plot(cum_b.index, cum_b.values, label="SP500", color="black", linewidth=2, linestyle=":", alpha=0.7)

    ax.axhline(y=1.0, color="gray", linewidth=0.5)
    ax.set_title(f"{horizon}D Model — 2W Hold", fontsize=13, fontweight="bold")
    ax.set_ylabel("Cumulative Return")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)

plt.suptitle("Long-Only vs Pure-Short vs L/S (2W Hold, Multiple K Sizes)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(plots_dir / "section_a2_longonly_vs_short.png", dpi=150, bbox_inches="tight")
plt.show()

# ── Drawdown Curves: Top 8 by Sharpe across A + A2 ──
all_for_dd = {}
all_for_dd.update(all_a2)
all_for_dd.update(grid_results)

top_n = sorted(all_for_dd.items(), key=lambda x: x[1]["metrics"].get("sharpe", -99), reverse=True)[:8]

fig, ax = plt.subplots(figsize=(16, 5))
for key, result in top_n:
    cum = (1 + result["returns"]).cumprod()
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    sharpe = result["metrics"].get("sharpe", 0)
    ax.plot(drawdown.index, drawdown.values * 100,
            label=f"{key} (S={sharpe:.2f})", linewidth=1.5)

ax.set_ylabel("Drawdown (%)")
ax.set_title("Drawdown Curves — Top 8 Strategies by Sharpe", fontsize=13, fontweight="bold")
ax.legend(fontsize=7, loc="lower left")
ax.grid(True, alpha=0.3)
ax.axhline(0, color="black", linewidth=0.5)
plt.tight_layout()
plt.savefig(plots_dir / "drawdown_top_strategies.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"\\nSaved: section_a2_longonly_vs_short.png, drawdown_top_strategies.png")

# Store for later sections
all_strategy_results.update(all_a2)
'''

def source_to_lines(text):
    lines = text.split('\\n')
    result = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            result.append(line + '\\n')
        else:
            if line:
                result.append(line)
    return result

md_cell = {
    'cell_type': 'markdown',
    'id': 'section_a2_md',
    'metadata': {},
    'source': source_to_lines(md_source)
}

code_cell = {
    'cell_type': 'code',
    'id': 'section_a2_code',
    'metadata': {},
    'execution_count': None,
    'outputs': [],
    'source': source_to_lines(code_source)
}

# Find Section A code cell (cell 7 originally, but might have shifted)
insert_idx = None
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell['source'])
    if 'SECTION A: HOLDING PERIOD' in src and cell['cell_type'] == 'code':
        insert_idx = i + 1
        break

if insert_idx is None:
    insert_idx = 8  # fallback

nb['cells'].insert(insert_idx, md_cell)
nb['cells'].insert(insert_idx + 1, code_cell)

json.dump(nb, open(nb_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(f'Inserted Section A2 at index {insert_idx}-{insert_idx+1}')
print(f'Total cells now: {len(nb["cells"])}')
