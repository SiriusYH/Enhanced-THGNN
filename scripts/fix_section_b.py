"""Fix Section B: add long-only variants, fix hold period to 2W, ensure all metrics match."""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = "Portfolio_Backtest_v2.ipynb"
nb = json.load(open(nb_path, encoding='utf-8'))
src = ''.join(nb['cells'][12]['source'])

# Replace the strategy section
old = """    # Get best hold for this horizon from Section A
    hold_days = best_hold_days_5d if horizon == 5 else best_hold_days_10d
    hold_label = [k for k, v in HOLD_PERIODS.items() if v == hold_days][0]
    h_label = f"{horizon}d"

    print(f"\\n{'='*80}")
    print(f"  {h_label} MODEL -- {hold_label} Hold -- All Strategy Variants")
    print(f"{'='*80}")

    strategies = {}

    # 1. Baseline
    r = run_cohort_backtest(test_preds, hold_days)
    strategies[f"Baseline L/S"] = r

    # 2. ST Momentum
    r = run_cohort_backtest(test_preds, hold_days, score_fn=st_score)
    strategies[f"ST Momentum (5d+21d)"] = r

    # 3. LT Momentum
    r = run_cohort_backtest(test_preds, hold_days, score_fn=lt_score)
    strategies[f"LT Momentum (63d+126d)"] = r

    # 4. Full Momentum Pyramid
    r = run_cohort_backtest(test_preds, hold_days, score_fn=full_mom_score)
    strategies[f"Full Momentum Pyramid"] = r

    # 5. Regime-Gated
    r = run_cohort_backtest(test_preds, hold_days, size_fn=get_regime_scale)
    strategies[f"Regime-Gated"] = r

    # 6. ST Mom + Regime
    r = run_cohort_backtest(test_preds, hold_days, score_fn=st_score, size_fn=get_regime_scale)
    strategies[f"ST Mom + Regime"] = r

    # 7. Full Mom + Regime
    r = run_cohort_backtest(test_preds, hold_days, score_fn=full_mom_score, size_fn=get_regime_scale)
    strategies[f"Full Mom + Regime"] = r

    # 8. Half-Kelly
    baseline_ret = strategies["Baseline L/S"]["returns"]
    kelly_cache = [(d, r) for d, r in zip(baseline_ret.index, baseline_ret.values)]
    kelly_fn = make_half_kelly(kelly_cache)
    r = run_cohort_backtest(test_preds, hold_days, size_fn=kelly_fn)
    strategies[f"Half-Kelly"] = r"""

new = """    # Use 2W hold for both horizons (best from Section A/A2 analysis)
    hold_days = 10  # 2W = 10 trading days
    hold_label = "2W"
    h_label = f"{horizon}d"

    print(f"\\n{'='*80}")
    print(f"  {h_label} MODEL -- {hold_label} Hold -- All Strategy Variants")
    print(f"{'='*80}")

    strategies = {}

    # ═══ L/S STRATEGIES (Top 40 long / Bottom 40 short) ═══
    print(f"\\n  --- L/S (Top {TOP_K} / Bottom {BOT_K}) ---")

    r = run_cohort_backtest(test_preds, hold_days)
    strategies["L/S Baseline"] = r

    r = run_cohort_backtest(test_preds, hold_days, score_fn=st_score)
    strategies["L/S + ST Mom"] = r

    r = run_cohort_backtest(test_preds, hold_days, score_fn=lt_score)
    strategies["L/S + LT Mom"] = r

    r = run_cohort_backtest(test_preds, hold_days, score_fn=full_mom_score)
    strategies["L/S + Full Mom Pyramid"] = r

    r = run_cohort_backtest(test_preds, hold_days, size_fn=get_regime_scale)
    strategies["L/S + Regime"] = r

    r = run_cohort_backtest(test_preds, hold_days, score_fn=st_score, size_fn=get_regime_scale)
    strategies["L/S + ST Mom + Regime"] = r

    r = run_cohort_backtest(test_preds, hold_days, score_fn=full_mom_score, size_fn=get_regime_scale)
    strategies["L/S + Full Mom + Regime"] = r

    baseline_ret = strategies["L/S Baseline"]["returns"]
    kelly_cache = [(d, r) for d, r in zip(baseline_ret.index, baseline_ret.values)]
    kelly_fn = make_half_kelly(kelly_cache)
    r = run_cohort_backtest(test_preds, hold_days, size_fn=kelly_fn)
    strategies["L/S + Half-Kelly"] = r

    # ═══ LONG-ONLY STRATEGIES (Top 20, no shorts) ═══
    LO_K = 20
    print(f"\\n  --- Long-Only (Top {LO_K}, no shorts) ---")

    r = run_cohort_backtest(test_preds, hold_days, top_k=LO_K, bot_k=0)
    strategies[f"LO Baseline K={LO_K}"] = r

    r = run_cohort_backtest(test_preds, hold_days, score_fn=st_score, top_k=LO_K, bot_k=0)
    strategies[f"LO + ST Mom K={LO_K}"] = r

    r = run_cohort_backtest(test_preds, hold_days, score_fn=full_mom_score, top_k=LO_K, bot_k=0)
    strategies[f"LO + Full Mom K={LO_K}"] = r

    r = run_cohort_backtest(test_preds, hold_days, size_fn=get_regime_scale, top_k=LO_K, bot_k=0)
    strategies[f"LO + Regime K={LO_K}"] = r

    r = run_cohort_backtest(test_preds, hold_days, score_fn=st_score, size_fn=get_regime_scale, top_k=LO_K, bot_k=0)
    strategies[f"LO + ST Mom + Regime K={LO_K}"] = r"""

if old in src:
    src = src.replace(old, new)
    lines = src.split('\n')
    nb['cells'][12]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    json.dump(nb, open(nb_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('Updated Section B: 2W hold for both, added 5 long-only variants')
else:
    print('ERROR: old string not found')
    # Debug
    idx = src.find('Get best hold for this horizon')
    if idx >= 0:
        print(f'Found at idx {idx}')
        print(repr(src[idx:idx+200]))
    else:
        print('Pattern not found at all')
