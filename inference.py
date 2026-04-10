"""
THGNN Stock Ranking -- Weekly Inference Script
==============================================

PURPOSE:
  Run this on Monday before market close (or over the weekend).
  It loads your trained model weights, runs inference on the latest data,
  and outputs the recommended Top-K long / Bottom-K short portfolio
  with position sizing.

TIMING:
  - Run model:     Monday (using data up through Friday close)
  - Execute trades: Monday close (MOC order or post-market)
  - Hold period:    2 weeks (until 2nd Monday's close)

  The backtest assumes: see signal -> buy at Monday close -> first return is Mon->Tue.
  No look-ahead bias because predictions use Friday's closing features.

PREREQUISITES:
  Before running, ensure data is up to date:
    1. Run E019 (Modules 2A, 2B, 3, 4, 5, 8B) to scrape latest OHLCV + graphs
    2. Run E020 to create labels for new dates
    3. Run E022 to create cleaned features for new dates

  Model weights are loaded from files/models/ -- no retraining needed.

USAGE:
  python inference.py                    # default: top 40 long, bottom 40 short
  python inference.py --top_k 30         # custom basket size
  python inference.py --capital 100000   # show dollar allocations
  python inference.py --horizon 10       # use 10d model instead of 5d

OUTPUT:
  Prints a table of recommended stocks with allocations.
  Saves to files/inference/latest_picks.csv
"""

import argparse
import sys
import warnings
from pathlib import Path
from datetime import datetime
import math
import json
import pickle
from bisect import bisect_right
from collections import defaultdict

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
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    _MISSING.append("torch")
try:
    from scipy import sparse
except ImportError:
    _MISSING.append("scipy")
try:
    import pyarrow  # noqa: F401
except ImportError:
    _MISSING.append("pyarrow")

if _MISSING:
    print("\n[ERROR] Missing required packages:", ", ".join(_MISSING))
    print("        Run:  pip install -r requirements.txt")
    if "torch" in _MISSING:
        print("        Note: For GPU support install PyTorch with CUDA:")
        print("              https://pytorch.org/get-started/locally/")
    print()
    sys.exit(1)
# ─────────────────────────────────────────────────────────────────────────────

warnings.filterwarnings("ignore")


# ==============================================================================
# CONFIGURATION
# ==============================================================================

DATA_DIR = Path("C:/Users/wongy/Projects/Stock Ranking/data")
FILES_DIR = Path("C:/Users/wongy/Projects/Stock Ranking/files")
OUTPUT_DIR = FILES_DIR / "inference"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model architecture (must match training)
LOOKBACK = 20
D_MODEL = 128
N_HEADS = 8
N_ENCODER_LAYERS = 2
DROPOUT = 0.2

HORIZONS = [5, 10]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# MODEL DEFINITION (copied from E024B -- must match exactly)
# ==============================================================================

class GraphAttnMultiHead(nn.Module):
    def __init__(self, in_features, out_features, n_heads=4, dropout=0.2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = out_features // n_heads
        self.W = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.a = nn.Parameter(torch.FloatTensor(2 * self.head_dim, 1))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a)

    def forward(self, h, adj):
        N = h.size(0)
        Wh = torch.mm(h, self.W)
        Wh_heads = Wh.view(N, self.n_heads, self.head_dim)
        outputs = []
        for head in range(self.n_heads):
            wh = Wh_heads[:, head, :]
            a_input = torch.cat([
                wh.repeat_interleave(N, dim=0),
                wh.repeat(N, 1)
            ], dim=1).view(N, N, 2 * self.head_dim)
            e = self.leaky_relu(torch.matmul(a_input, self.a)).squeeze(-1)
            zero_mask = (adj == 0)
            e = e.masked_fill(zero_mask, float('-inf'))
            has_neighbors = (~zero_mask).any(dim=1)
            alpha = torch.zeros_like(e)
            if has_neighbors.any():
                alpha[has_neighbors] = F.softmax(e[has_neighbors], dim=1)
            alpha = self.dropout(alpha)
            out = torch.mm(alpha, wh)
            no_neighbors = ~has_neighbors
            if no_neighbors.any():
                out[no_neighbors] = wh[no_neighbors]
            outputs.append(out)
        return torch.cat(outputs, dim=1)


class HeterogeneousSemanticAttention(nn.Module):
    def __init__(self, in_features, hidden_dim=32):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False)
        )

    def forward(self, z_list):
        z_stack = torch.stack(z_list, dim=0)  # (3, N, D)
        w = self.project(z_stack)              # (3, N, 1)
        w = torch.softmax(w, dim=0)
        out = (w * z_stack).sum(dim=0)         # (N, D)
        return out


class THGNN_Ranking(nn.Module):
    def __init__(self, num_features, d_model=64, n_heads=4, n_layers=2,
                 dropout=0.2, ae_dim=1, max_seq_len=200):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_encoding = nn.Parameter(
            torch.randn(1, max_seq_len, d_model) * (2.0 / math.sqrt(d_model))
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation='relu'
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ae_proj = nn.Linear(d_model + ae_dim, d_model)
        self.gat_pos = GraphAttnMultiHead(d_model, d_model, n_heads, dropout)
        self.gat_neg = GraphAttnMultiHead(d_model, d_model, n_heads, dropout)
        self.self_proj = nn.Linear(d_model, d_model)
        self.sem_attn = HeterogeneousSemanticAttention(d_model, hidden_dim=d_model)
        self.ranking_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, x_seq, ae_res, pos_adj, neg_adj, pad_mask=None):
        N, T, _F = x_seq.shape
        dev = x_seq.device
        h = self.input_proj(x_seq)
        h = h + self.pos_encoding[:, :T, :].to(dev)
        h = self.temporal_encoder(h, src_key_padding_mask=pad_mask)
        h = h[:, -1, :]
        h = torch.cat([h, ae_res], dim=-1)
        h = torch.relu(self.ae_proj(h))
        pos_adj = pos_adj.to(dev).float()
        neg_adj = neg_adj.to(dev).float()
        z_pos = F.leaky_relu(self.gat_pos(h, pos_adj), 0.2)
        z_neg = F.leaky_relu(self.gat_neg(h, neg_adj), 0.2)
        z_self = F.leaky_relu(self.self_proj(h), 0.2)
        h_out = self.sem_attn([z_pos, z_neg, z_self])
        scores = self.ranking_head(h_out).squeeze(-1)
        return scores


# ==============================================================================
# DATA LOADING
# ==============================================================================

def load_data(horizon):
    """Load features, AE residuals, and correlation graphs for a horizon."""
    print(f"  Loading {horizon}d features...")
    feat_path = FILES_DIR / f"features/cleaned_features_{horizon}d.parquet"
    features = pd.read_parquet(feat_path)
    print(f"    Shape: {features.shape}")

    print(f"  Loading AE residuals...")
    ae_path = FILES_DIR / "features/ae_residuals.parquet"
    ae_residuals = pd.read_parquet(ae_path) if ae_path.exists() else None

    print(f"  Loading correlation graphs...")
    corr_dir = DATA_DIR / "graph" / "daily_correlations"
    corr_meta_path = corr_dir / "correlation_meta.json"
    corr_meta = {}
    if corr_meta_path.exists():
        with open(corr_meta_path) as f:
            corr_meta = json.load(f)

    corr_files = sorted(corr_dir.glob("????-??-??.npz"))
    corr_dates = [pd.Timestamp(f.stem) for f in corr_files]

    graph_tickers = corr_meta.get("tickers", [])
    graph_ticker_to_idx = {t: i for i, t in enumerate(graph_tickers)}

    # Pre-load graphs
    graph_cache = {}
    for f in corr_files:
        date_str = f.stem
        pos = sparse.load_npz(str(f)).toarray()
        neg_path = corr_dir / f"{date_str}_neg.npz"
        neg = np.abs(sparse.load_npz(str(neg_path)).toarray()) if neg_path.exists() else np.zeros_like(pos)
        graph_cache[date_str] = (pos, neg)
    print(f"    Loaded {len(graph_cache)} graph pairs")

    return features, ae_residuals, graph_cache, corr_dates, graph_tickers, graph_ticker_to_idx


def prepare_batch(date, features, ae_residuals, graph_cache, corr_dates,
                  graph_tickers, graph_ticker_to_idx, lookback=LOOKBACK):
    """Build inference batch for a single date."""
    date = pd.Timestamp(date)

    # Get all tickers with features on this date
    feat_dates = features.index.get_level_values("date").unique().sort_values()
    if date not in feat_dates:
        # Find closest available date <= requested date
        valid_dates = feat_dates[feat_dates <= date]
        if len(valid_dates) == 0:
            print(f"  ERROR: No feature data on or before {date.strftime('%Y-%m-%d')}")
            print(f"  Feature date range: {feat_dates[0].strftime('%Y-%m-%d')} to {feat_dates[-1].strftime('%Y-%m-%d')}")
            return None
        date = valid_dates[-1]
        print(f"  Note: Using closest available date: {date.strftime('%Y-%m-%d')}")

    date_pos = feat_dates.get_loc(date)
    all_tickers = features.index.get_level_values("ticker").unique().sort_values().tolist()
    n_feat = features.shape[1]

    # Build full array
    n_dates = len(feat_dates)
    n_ticks = len(all_tickers)
    full_idx = pd.MultiIndex.from_product([feat_dates, all_tickers], names=["date", "ticker"])
    df_aligned = features.reindex(full_idx)
    valid_today = df_aligned.loc[date].notna().all(axis=1)
    valid_tickers = [t for t in all_tickers if valid_today.get(t, False)]

    if len(valid_tickers) < 10:
        return None

    # Build feature sequences: (N, LOOKBACK, F)
    ticker_to_col = {t: i for i, t in enumerate(all_tickers)}
    arr = df_aligned.values.reshape(n_dates, n_ticks, n_feat)
    arr = np.nan_to_num(arr, nan=0.0).astype(np.float32)

    valid_idx = [ticker_to_col[t] for t in valid_tickers]
    start_pos = max(0, date_pos - lookback + 1)
    x_full = arr[start_pos:date_pos + 1]  # (T, all_tickers, F)
    x_seq = x_full[:, valid_idx, :]       # (T, N, F)

    T_actual = x_seq.shape[0]
    N = len(valid_tickers)
    if T_actual < lookback:
        pad = np.zeros((lookback - T_actual, N, n_feat), dtype=np.float32)
        x_seq = np.concatenate([pad, x_seq], axis=0)

    x_seq = np.transpose(x_seq, (1, 0, 2))  # (N, T, F)

    # Padding mask
    pad_mask = np.zeros((N, x_seq.shape[1]), dtype=bool)
    if T_actual < lookback:
        pad_mask[:, :lookback - T_actual] = True

    # AE residuals
    ae_vals = np.zeros((N, 1), dtype=np.float32)
    if ae_residuals is not None and date in ae_residuals.index.get_level_values("date"):
        ae_day = ae_residuals.loc[date] if date in ae_residuals.index.get_level_values("date").unique() else None
        if ae_day is not None:
            ae_col = "ae_residual" if "ae_residual" in ae_residuals.columns else ae_residuals.columns[0]
            for i, t in enumerate(valid_tickers):
                if t in ae_day.index:
                    val = ae_day.loc[t, ae_col] if isinstance(ae_day.loc[t], pd.DataFrame) else ae_day.loc[t]
                    if isinstance(val, pd.Series):
                        val = val.iloc[0]
                    if not pd.isna(val):
                        ae_vals[i, 0] = val

    # Correlation graphs
    target_ts = pd.Timestamp(date)
    graph_date = None
    idx = bisect_right(corr_dates, target_ts) - 1
    if idx >= 0:
        graph_date = corr_dates[idx]

    pos_adj = np.zeros((N, N), dtype=np.float32)
    neg_adj = np.zeros((N, N), dtype=np.float32)

    if graph_date is not None:
        cached = graph_cache.get(graph_date.strftime("%Y-%m-%d"))
        if cached is not None:
            pos_full, neg_full = cached
            n_full = pos_full.shape[0]
            subset_idx = np.array([graph_ticker_to_idx.get(t, -1) for t in valid_tickers])
            valid_mask = (subset_idx >= 0) & (subset_idx < n_full)
            valid_graph_idx = subset_idx[valid_mask]
            valid_local_idx = np.where(valid_mask)[0]
            if len(valid_graph_idx) >= 2:
                pos_adj[np.ix_(valid_local_idx, valid_local_idx)] = pos_full[np.ix_(valid_graph_idx, valid_graph_idx)]
                neg_adj[np.ix_(valid_local_idx, valid_local_idx)] = neg_full[np.ix_(valid_graph_idx, valid_graph_idx)]

    return {
        "x_seq": torch.from_numpy(x_seq).to(device),
        "ae_res": torch.from_numpy(ae_vals).to(device),
        "pos_adj": torch.from_numpy(pos_adj).to(device),
        "neg_adj": torch.from_numpy(neg_adj).to(device),
        "pad_mask": torch.from_numpy(pad_mask).to(device),
        "tickers": valid_tickers,
    }


# ==============================================================================
# INFERENCE ENGINE
# ==============================================================================

def run_inference(horizon, inference_date=None):
    """
    Run model inference for a given horizon on the latest available date.

    Returns DataFrame with columns: ticker, pred_score, rank
    """
    # Load data
    features, ae_residuals, graph_cache, corr_dates, graph_tickers, graph_ticker_to_idx = load_data(horizon)

    # Find inference date (latest date with features)
    feat_dates = features.index.get_level_values("date").unique().sort_values()
    if inference_date is None:
        inference_date = feat_dates[-1]
    else:
        inference_date = pd.Timestamp(inference_date)
        # Snap to closest available date if exact date not in features
        if inference_date not in feat_dates:
            valid = feat_dates[feat_dates <= inference_date]
            if len(valid) > 0:
                inference_date = valid[-1]
                print(f"  Note: Snapped to closest feature date: {inference_date.strftime('%Y-%m-%d')}")
            else:
                print(f"  ERROR: No features available on or before {inference_date.strftime('%Y-%m-%d')}")
                print(f"  Feature range: {feat_dates[0].strftime('%Y-%m-%d')} to {feat_dates[-1].strftime('%Y-%m-%d')}")
                return None

    print(f"\n  Inference date: {inference_date.strftime('%Y-%m-%d')} ({inference_date.strftime('%A')})")

    # Build batch
    batch = prepare_batch(inference_date, features, ae_residuals,
                          graph_cache, corr_dates, graph_tickers, graph_ticker_to_idx)
    if batch is None:
        print("  ERROR: Could not build batch for this date")
        return None

    print(f"  Stocks in universe: {len(batch['tickers'])}")

    # Load all fold models and ensemble
    models_dir = FILES_DIR / "models"
    model_files = sorted(models_dir.glob(f"thgnn_extra_{horizon}d_fold*.pt"))

    if not model_files:
        print(f"  ERROR: No model weights found at {models_dir}/thgnn_extra_{horizon}d_fold*.pt")
        return None

    print(f"  Loading {len(model_files)} fold models...")

    num_features = features.shape[1]
    all_scores = []

    for model_file in model_files:
        model = THGNN_Ranking(
            num_features=num_features,
            d_model=D_MODEL,
            n_heads=N_HEADS,
            n_layers=N_ENCODER_LAYERS,
            dropout=DROPOUT,
            ae_dim=1,
        ).to(device)

        model.load_state_dict(torch.load(model_file, map_location=device, weights_only=True))
        model.eval()

        with torch.no_grad():
            scores = model(
                batch["x_seq"],
                batch["ae_res"],
                batch["pos_adj"],
                batch["neg_adj"],
                pad_mask=batch["pad_mask"],
            )

        all_scores.append(scores.cpu().numpy())
        del model

    # Ensemble: average across folds
    ensemble_scores = np.mean(all_scores, axis=0)

    # Build results DataFrame
    results = pd.DataFrame({
        "ticker": batch["tickers"],
        "pred_score": ensemble_scores,
    })
    results = results.sort_values("pred_score", ascending=False).reset_index(drop=True)
    results["rank"] = range(1, len(results) + 1)

    return results


# ==============================================================================
# PORTFOLIO CONSTRUCTION
# ==============================================================================

def build_portfolio(results, top_k=40, bot_k=40, capital=100_000, momentum_blend=0.4, inference_date=None):
    """
    Build long/short portfolio from model predictions.

    Applies ST-Window momentum overlay (the best-performing profile from backtest):
      FinalScore = 0.6 * model_score + 0.4 * (0.55 * mom_5d + 0.35 * mom_10d + 0.10 * mom_21d)

    Args:
        results: DataFrame from run_inference() with ticker, pred_score, rank
        top_k: number of stocks to go long
        bot_k: number of stocks to go short
        capital: total capital for position sizing
        momentum_blend: weight of momentum vs model score (default 0.4)
        inference_date: date to use for prices/momentum (None = latest available)

    Returns:
        long_portfolio: DataFrame with ticker, weight, dollars, sector
        short_portfolio: DataFrame with ticker, weight, dollars, sector
        blended_results: DataFrame with all stocks and blended scores
    """
    # Load sector + name mapping
    constituents = pd.read_parquet(DATA_DIR / "universe" / "sp500_constituents.parquet")
    sector_map = dict(zip(constituents["Symbol"], constituents["GICS_Sector"]))
    name_map = dict(zip(constituents["Symbol"], constituents["Security"]))

    # Load price data for momentum calculation
    ohlcv = pd.read_parquet(DATA_DIR / "ohlcv" / "sp500_ohlcv.parquet").reset_index()
    ohlcv.columns = [c.lower() for c in ohlcv.columns]
    ohlcv = ohlcv.sort_values(["ticker", "date"])
    ohlcv["ret"] = ohlcv.groupby("ticker")["close"].pct_change()
    returns_matrix = ohlcv.pivot(index="date", columns="ticker", values="ret").sort_index()
    price_matrix = ohlcv.pivot(index="date", columns="ticker", values="close").sort_index()

    # Compute momentum signals (trailing cumulative returns)
    mom_5d = returns_matrix.rolling(5, min_periods=3).sum()
    mom_10d = returns_matrix.rolling(10, min_periods=5).sum()
    mom_21d = returns_matrix.rolling(21, min_periods=10).sum()

    # Use inference_date for prices if provided, else latest available
    if inference_date is not None:
        _target = pd.Timestamp(inference_date)
        # Find closest date <= inference_date
        valid_dates = price_matrix.index[price_matrix.index <= _target]
        price_date = valid_dates[-1] if len(valid_dates) > 0 else price_matrix.index[-1]
    else:
        price_date = price_matrix.index[-1]
    latest_date = price_date
    print(f"\n  Price date for portfolio: {latest_date.strftime('%Y-%m-%d')}")

    # Blend model score with ST-Window momentum
    blended = results.copy()
    blended["mom_5d"] = 0.0
    blended["mom_10d"] = 0.0
    blended["mom_21d"] = 0.0
    blended["momentum_score"] = 0.0

    for i, row in blended.iterrows():
        t = row["ticker"]
        m5 = mom_5d.loc[latest_date, t] if (t in mom_5d.columns and latest_date in mom_5d.index) else 0
        m10 = mom_10d.loc[latest_date, t] if (t in mom_10d.columns and latest_date in mom_10d.index) else 0
        m21 = mom_21d.loc[latest_date, t] if (t in mom_21d.columns and latest_date in mom_21d.index) else 0
        if pd.isna(m5): m5 = 0
        if pd.isna(m10): m10 = 0
        if pd.isna(m21): m21 = 0
        mom_score = 0.55 * m5 + 0.35 * m10 + 0.10 * m21
        blended.at[i, "mom_5d"] = m5
        blended.at[i, "mom_10d"] = m10
        blended.at[i, "mom_21d"] = m21
        blended.at[i, "momentum_score"] = mom_score

    # Normalize both scores to [0, 1] for fair blending
    ps_min, ps_max = blended["pred_score"].min(), blended["pred_score"].max()
    ms_min, ms_max = blended["momentum_score"].min(), blended["momentum_score"].max()
    blended["norm_pred"] = (blended["pred_score"] - ps_min) / (ps_max - ps_min + 1e-8)
    blended["norm_mom"] = (blended["momentum_score"] - ms_min) / (ms_max - ms_min + 1e-8)
    blended["final_score"] = (1 - momentum_blend) * blended["norm_pred"] + momentum_blend * blended["norm_mom"]

    blended = blended.sort_values("final_score", ascending=False).reset_index(drop=True)
    blended["final_rank"] = range(1, len(blended) + 1)
    blended["sector"] = blended["ticker"].map(sector_map).fillna("Unknown")
    blended["name"] = blended["ticker"].map(name_map).fillna(blended["ticker"])

    # Add latest price
    blended["last_price"] = blended["ticker"].apply(
        lambda t: price_matrix.loc[latest_date, t] if t in price_matrix.columns else np.nan
    )

    # Capital split: 50/50 if both legs, else 100% to one leg
    long_capital = capital * 0.5 if bot_k > 0 else capital
    short_capital = capital * 0.5 if bot_k > 0 else 0

    # Long portfolio: top_k stocks
    long_stocks = blended.head(top_k).copy()
    long_stocks["side"] = "LONG"
    long_stocks["weight"] = 1.0 / max(top_k, 1)
    long_stocks["dollars"] = long_capital / max(top_k, 1)

    # Short portfolio: bottom_k stocks
    if bot_k > 0:
        short_stocks = blended.tail(bot_k).copy()
        short_stocks["side"] = "SHORT"
        short_stocks["weight"] = 1.0 / bot_k
        short_stocks["dollars"] = short_capital / bot_k
    else:
        short_stocks = pd.DataFrame(columns=blended.columns)
        short_stocks["side"] = []
        short_stocks["weight"] = []
        short_stocks["dollars"] = []

    return long_stocks, short_stocks, blended


# ==============================================================================
# MARKET REGIME ASSESSMENT
# ==============================================================================

def assess_regime():
    """
    Compute market regime signals matching the backtest's get_regime_scale().
    Returns dict with individual signals and overall regime score.
    """
    regime = {}

    # --- VIX ---
    vix_path = DATA_DIR / "vix" / "vix_term_structure.parquet"
    if vix_path.exists():
        vix_df = pd.read_parquet(vix_path)
        vix_spot = vix_df["VIX_spot"].sort_index().dropna()
        if len(vix_spot) > 0:
            latest_vix = vix_spot.iloc[-1]
            vix_ma20 = vix_spot.rolling(20, min_periods=10).mean().iloc[-1]
            regime["vix_spot"] = float(latest_vix)
            regime["vix_ma20"] = float(vix_ma20)
            regime["vix_date"] = vix_spot.index[-1].strftime("%Y-%m-%d")
            # Score: matches E025 backtest formula
            # VIX_ma < 15 -> +1 (bullish), VIX_ma = 25 -> 0 (neutral), VIX_ma > 35 -> -1 (bearish)
            regime["vix_signal"] = float(np.clip((25 - vix_ma20) / 10, -1, 1))

    # --- SPY trend (50-day MA) ---
    bench_path = DATA_DIR / "ohlcv" / "benchmarks_ohlcv.parquet"
    if bench_path.exists():
        bench_df = pd.read_parquet(bench_path).reset_index()
        bench_df.columns = [c.lower() for c in bench_df.columns]
        spy = bench_df[bench_df["ticker"] == "SP500_ETF"].sort_values("date").set_index("date")
        if not spy.empty:
            spy_close = spy["close"].sort_index()
            spy_ma50 = spy_close.rolling(50, min_periods=25).mean()
            spy_ma200 = spy_close.rolling(200, min_periods=100).mean()
            latest_spy = spy_close.iloc[-1]
            ma50 = spy_ma50.iloc[-1]
            ma200 = spy_ma200.iloc[-1] if len(spy_ma200.dropna()) > 0 else np.nan

            regime["spy_price"] = float(latest_spy)
            regime["spy_ma50"] = float(ma50)
            regime["spy_date"] = spy_close.index[-1].strftime("%Y-%m-%d")
            # Short-term trend: above/below 50MA
            regime["spy_above_50ma"] = bool(latest_spy > ma50)
            regime["spy_50ma_pct"] = float((latest_spy / ma50 - 1) * 100) if ma50 > 0 else 0
            # Score: matches E025 backtest formula (uses 200MA, not 50MA)
            # SPY 10% above 200MA -> +1, at 200MA -> 0, 10% below -> -1
            if not pd.isna(ma200) and ma200 > 0:
                regime["spy_trend_signal"] = float(np.clip((latest_spy / ma200 - 1) * 10, -1, 1))
            elif ma50 > 0:
                regime["spy_trend_signal"] = float(np.clip((latest_spy / ma50 - 1) * 10, -1, 1))
            else:
                regime["spy_trend_signal"] = 0.0

            if not pd.isna(ma200):
                regime["spy_ma200"] = float(ma200)
                regime["spy_above_200ma"] = bool(latest_spy > ma200)
                regime["spy_200ma_pct"] = float((latest_spy / ma200 - 1) * 100)

            # Recent drawdown from 52-week high
            high_252 = spy_close.rolling(252, min_periods=50).max().iloc[-1]
            regime["spy_52w_high"] = float(high_252)
            regime["spy_dd_from_high"] = float((latest_spy / high_252 - 1) * 100)

            # 5d and 21d SPY returns
            spy_ret = spy_close.pct_change()
            if len(spy_ret) >= 5:
                regime["spy_5d_return"] = float(spy_ret.iloc[-5:].sum() * 100)
            if len(spy_ret) >= 21:
                regime["spy_21d_return"] = float(spy_ret.iloc[-21:].sum() * 100)

    # --- Market breadth (% of stocks above 20d MA) ---
    ohlcv = pd.read_parquet(DATA_DIR / "ohlcv" / "sp500_ohlcv.parquet").reset_index()
    ohlcv.columns = [c.lower() for c in ohlcv.columns]
    price_mat = ohlcv.pivot(index="date", columns="ticker", values="close").sort_index()
    if len(price_mat) > 20:
        ma20 = price_mat.rolling(20, min_periods=10).mean()
        latest = price_mat.iloc[-1]
        latest_ma = ma20.iloc[-1]
        valid = latest.notna() & latest_ma.notna()
        if valid.sum() > 50:
            above = (latest[valid] > latest_ma[valid]).sum()
            total = valid.sum()
            regime["breadth_pct"] = float(above / total * 100)
            regime["breadth_above20ma"] = int(above)
            regime["breadth_total"] = int(total)

    # --- Market breadth signal (matches E025) ---
    if "breadth_pct" in regime:
        b = regime["breadth_pct"] / 100.0  # convert to fraction
        regime["breadth_signal"] = float(np.clip((b - 0.5) * 4, -1, 1))

    # --- Overall regime score (matches E025 backtest exactly) ---
    # Composite of 3 signals: VIX + SPY trend + breadth, range [-1, +1]
    signals = []
    if "vix_signal" in regime:
        signals.append(regime["vix_signal"])
    if "spy_trend_signal" in regime:
        signals.append(regime["spy_trend_signal"])
    if "breadth_signal" in regime:
        signals.append(regime["breadth_signal"])
    regime["overall_score"] = float(np.mean(signals)) if signals else 0.0

    # Classify (range is now [-1, +1])
    s = regime["overall_score"]
    if s >= 0.3:
        regime["regime_label"] = "BULLISH"
    elif s >= 0.0:
        regime["regime_label"] = "NEUTRAL-BULLISH"
    elif s >= -0.3:
        regime["regime_label"] = "NEUTRAL"
    else:
        regime["regime_label"] = "BEARISH"

    return regime


def save_markdown_report(args, regime, long_pf, short_pf, blended,
                         full_long_alloc, regime_long_alloc,
                         full_short_alloc, regime_short_alloc,
                         full_capital, regime_capital, score,
                         sector_counts_long, sector_counts_short):
    """Save inference output as a dated markdown file under files/inference/records/."""
    records_dir = OUTPUT_DIR / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    run_date = datetime.now().strftime("%Y-%m-%d")
    fname = records_dir / f"{run_date}_{args.horizon}d.md"

    lines = []
    lines.append(f"# THGNN Inference — {run_date} ({args.horizon}d)")
    lines.append(f"")
    lines.append(f"**Basket:** Top {args.top_k} long / Bottom {args.bot_k} short  ")
    lines.append(f"**Capital:** ${full_capital:,.0f}  ")
    lines.append(f"**Momentum:** {'OFF' if args.momentum_blend == 0 else f'{args.momentum_blend:.0%} blend'}  ")
    lines.append(f"**Execution:** Monday close (MOC). Hold ~2 weeks.")
    lines.append(f"")

    # Regime
    label = regime.get("regime_label", "UNKNOWN")
    lines.append(f"## Market Regime")
    lines.append(f"")
    lines.append(f"**{label}** (score: {score:.2f})")
    lines.append(f"")
    if "vix" in regime:
        vix = regime["vix"]
        lines.append(f"- VIX: {vix:.1f} (MA20: {regime.get('vix_ma20', 0):.1f})")
    if "spy_price" in regime:
        lines.append(f"- SPY: ${regime['spy_price']:.2f} ({regime.get('spy_50ma_pct', 0):+.1f}% vs 50MA)")
        if "spy_dd_from_high" in regime:
            lines.append(f"- Drawdown from 52W high: {regime['spy_dd_from_high']:.1f}%")
    if "breadth_above20ma" in regime:
        b = regime["breadth_above20ma"] / max(regime.get("breadth_total", 1), 1) * 100
        lines.append(f"- Breadth: {regime['breadth_above20ma']}/{regime.get('breadth_total', '?')} above 20d MA ({b:.0f}%)")
    lines.append(f"")

    # Capital summary
    lines.append(f"## Capital Allocation")
    lines.append(f"")
    lines.append(f"| | Full Size | Regime-Adjusted (score={score:.2f}) |")
    lines.append(f"|---|---|---|")
    lines.append(f"| Total deploy | ${full_capital:,.0f} | ${regime_capital:,.0f} |")
    lines.append(f"| Cash | $0 | ${full_capital - regime_capital:,.0f} |")
    lines.append(f"| Long side | ${full_capital*0.5:,.0f} | ${regime_capital*0.5:,.0f} |")
    if args.bot_k > 0:
        lines.append(f"| Short side | ${full_capital*0.5:,.0f} | ${regime_capital*0.5:,.0f} |")
    lines.append(f"| Per long stock | ${full_long_alloc:,.0f} | ${regime_long_alloc:,.0f} |")
    if args.bot_k > 0:
        lines.append(f"| Per short stock | ${full_short_alloc:,.0f} | ${regime_short_alloc:,.0f} |")
    lines.append(f"")

    # Long picks
    lines.append(f"## Long {args.top_k} Stocks")
    lines.append(f"")
    lines.append(f"| # | Ticker | Sector | Price | Score | Mom5d | $Full | $Regime |")
    lines.append(f"|---|---|---|---|---|---|---|---|")
    for _, row in long_pf.iterrows():
        lines.append(f"| {row['final_rank']} | **{row['ticker']}** | {row['sector']} "
                     f"| ${row['last_price']:.2f} | {row['final_score']:.4f} "
                     f"| {row['mom_5d']:+.3f} | ${full_long_alloc:,.0f} | ${regime_long_alloc:,.0f} |")
    lines.append(f"")

    # Short picks
    if args.bot_k > 0 and len(short_pf) > 0:
        lines.append(f"## Short {args.bot_k} Stocks")
        lines.append(f"")
        lines.append(f"| # | Ticker | Sector | Price | Score | Mom5d | $Full | $Regime |")
        lines.append(f"|---|---|---|---|---|---|---|---|")
        for _, row in short_pf.sort_values("final_rank", ascending=False).iterrows():
            lines.append(f"| {row['final_rank']} | **{row['ticker']}** | {row['sector']} "
                         f"| ${row['last_price']:.2f} | {row['final_score']:.4f} "
                         f"| {row['mom_5d']:+.3f} | ${full_short_alloc:,.0f} | ${regime_short_alloc:,.0f} |")
        lines.append(f"")

    # Sector breakdown
    all_sectors = sorted(set(list(sector_counts_long.keys()) + list(sector_counts_short.keys())))
    lines.append(f"## Sector Exposure")
    lines.append(f"")
    lines.append(f"| Sector | Long | Short | Net |")
    lines.append(f"|---|---|---|---|")
    for sector in all_sectors:
        nl = sector_counts_long.get(sector, 0)
        ns = sector_counts_short.get(sector, 0)
        lines.append(f"| {sector} | {nl} | {ns} | {nl - ns:+d} |")
    lines.append(f"")

    fname.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Report saved: {fname}")


def print_regime(regime):
    """Pretty-print regime assessment."""
    print("\n" + "=" * 70)
    print("MARKET REGIME ASSESSMENT")
    print("=" * 70)

    label = regime.get("regime_label", "UNKNOWN")
    score = regime.get("overall_score", 0)
    bar_len = int((score + 1) / 2 * 20)  # map [-1,+1] -> [0,20]
    bar = "#" * bar_len + "." * (20 - bar_len)
    print(f"\n  Overall: {label} (score: {score:.2f})  [{bar}]")
    print(f"  Scale interpretation: 1.0=strong bull, 0.5=neutral, 0.3=bear/panic")

    # VIX
    if "vix_spot" in regime:
        vix = regime["vix_spot"]
        vix_label = "LOW (bullish)" if vix < 18 else ("ELEVATED" if vix < 25 else "HIGH (risk-off)")
        print(f"\n  VIX:         {vix:.1f} (MA20: {regime.get('vix_ma20', 0):.1f}) -- {vix_label}")
        print(f"               Signal: {regime.get('vix_signal', 0):.2f}  (data: {regime.get('vix_date', '?')})")

    # SPY
    if "spy_price" in regime:
        above50 = "ABOVE" if regime.get("spy_above_50ma") else "BELOW"
        print(f"\n  SPY:         ${regime['spy_price']:.2f}  ({regime.get('spy_50ma_pct', 0):+.1f}% vs 50MA)")
        print(f"               50MA: ${regime.get('spy_ma50', 0):.2f} -- {above50}")
        if "spy_ma200" in regime:
            above200 = "ABOVE" if regime.get("spy_above_200ma") else "BELOW"
            print(f"               200MA: ${regime['spy_ma200']:.2f} -- {above200} ({regime.get('spy_200ma_pct', 0):+.1f}%)")
        print(f"               Signal: {regime.get('spy_trend_signal', 0):.2f}  (data: {regime.get('spy_date', '?')})")
        if "spy_dd_from_high" in regime:
            print(f"               52W high: ${regime['spy_52w_high']:.2f}  (drawdown: {regime['spy_dd_from_high']:.1f}%)")
        if "spy_5d_return" in regime:
            print(f"               5d return: {regime['spy_5d_return']:+.2f}%   21d return: {regime.get('spy_21d_return', 0):+.2f}%")

    # Breadth
    if "breadth_pct" in regime:
        b = regime["breadth_pct"]
        b_label = "STRONG" if b > 60 else ("WEAK" if b < 40 else "MIXED")
        print(f"\n  Breadth:     {regime['breadth_above20ma']}/{regime['breadth_total']} stocks above 20d MA ({b:.0f}%) -- {b_label}")

    # Recommendation — score is on [-1, +1] scale
    # Position scale: clip(0.5 + 0.5 * score, 0.3, 1.0)
    pos_scale = float(np.clip(0.5 + 0.5 * score, 0.3, 1.0))
    deploy_pct = pos_scale * 100
    deploy_k = pos_scale * 100  # per $100K

    print(f"\n  Regime impact on strategy:")
    if score >= 0.3:
        print(f"    -> Full exposure recommended. Position scale: {deploy_pct:.0f}%")
        print(f"    -> Example: $100K capital -> deploy ${deploy_k:.0f}K.")
    elif score >= 0.0:
        print(f"    -> Normal exposure. Strategy working as backtested.")
        print(f"    -> Position scale: {deploy_pct:.0f}%. Example: $100K -> deploy ${deploy_k:.0f}K.")
    elif score >= -0.3:
        print(f"    -> Reduce exposure. Market regime weakening.")
        print(f"    -> Position scale: {deploy_pct:.0f}%. Deploy ${deploy_k:.0f}K, hold ${100-deploy_k:.0f}K cash.")
    else:
        print(f"    -> CAUTION: Bearish regime. Consider sitting out or half size.")
        print(f"    -> Position scale: {deploy_pct:.0f}%. Deploy ${deploy_k:.0f}K, hold ${100-deploy_k:.0f}K cash.")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="THGNN Stock Ranking -- Weekly Inference")
    parser.add_argument("--horizon", type=int, default=10, choices=[5, 10],
                        help="Prediction horizon (5d or 10d model, default: 10 — recommended)")
    parser.add_argument("--top_k", type=int, default=40,
                        help="Number of stocks to go long (default: 40)")
    parser.add_argument("--bot_k", type=int, default=40,
                        help="Number of stocks to go short (default: 40)")
    parser.add_argument("--capital", type=float, default=100_000,
                        help="Total capital for position sizing (default: 100000)")
    parser.add_argument("--date", type=str, default=None,
                        help="Inference date (YYYY-MM-DD), default: latest available")
    parser.add_argument("--momentum_blend", type=float, default=0.4,
                        help="Momentum blend weight (0=pure model, 1=pure momentum, default: 0.4)")
    parser.add_argument("--no_momentum", action="store_true",
                        help="Disable momentum overlay (pure model score)")

    args = parser.parse_args()
    if args.no_momentum:
        args.momentum_blend = 0.0

    print("=" * 70)
    print("THGNN STOCK RANKING -- WEEKLY INFERENCE")
    print("=" * 70)
    print(f"  Horizon:    {args.horizon}d model")
    print(f"  Basket:     Top {args.top_k} long / Bottom {args.bot_k} short")
    print(f"  Capital:    ${args.capital:,.0f}")
    print(f"  Momentum:   {'OFF' if args.momentum_blend == 0 else f'{args.momentum_blend:.0%} blend (ST-Window)'}")
    print(f"  Device:     {device}")
    print(f"  Date:       {args.date or 'latest available'}")

    # Step 0: Market regime
    regime = assess_regime()
    print_regime(regime)

    # Step 1: Run model inference
    print("\n" + "=" * 70)
    print("STEP 1: MODEL INFERENCE")
    print("=" * 70)
    results = run_inference(args.horizon, inference_date=args.date)
    if results is None:
        print("FAILED: No predictions generated")
        sys.exit(1)

    # Step 2: Build portfolio with momentum overlay
    print("\n" + "=" * 70)
    print("STEP 2: PORTFOLIO CONSTRUCTION")
    print("=" * 70)
    long_pf, short_pf, blended = build_portfolio(
        results, top_k=args.top_k, bot_k=args.bot_k,
        capital=args.capital, momentum_blend=args.momentum_blend,
        inference_date=args.date
    )

    # Step 3: Print recommendations
    score = regime.get("overall_score", 0.0)
    full_capital = args.capital
    # Convert [-1,+1] score to [0.1, 1.0] scale for capital allocation
    # Matches E025: long_scale = clip(0.5 + 0.5 * score, 0.1, 1.0)
    regime_scale = float(np.clip(0.5 + 0.5 * score, 0.1, 1.0))
    regime_capital = full_capital * regime_scale
    full_long_alloc = full_capital * 0.5 / max(args.top_k, 1)
    regime_long_alloc = regime_capital * 0.5 / max(args.top_k, 1)
    full_short_alloc = full_capital * 0.5 / max(args.bot_k, 1) if args.bot_k > 0 else 0
    regime_short_alloc = regime_capital * 0.5 / max(args.bot_k, 1) if args.bot_k > 0 else 0

    print("\n" + "=" * 70)
    print("RECOMMENDED PORTFOLIO")
    print("=" * 70)
    print(f"\nExecution: Buy/Sell at MONDAY CLOSE (MOC order or post-market)")
    print(f"Hold period: 2 weeks (until 3rd Monday's close)")
    print(f"\n  {'':30s} {'FULL SIZE':>12s}   {'REGIME-ADJUSTED':>15s}")
    print(f"  {'':30s} {'(ignore regime)':>14s}   {'(score={:.2f})':>15s}".format(score))
    print(f"  {'-' * 65}")
    print(f"  {'Total deploy:':<30s} ${full_capital:>10,.0f}   ${regime_capital:>14,.0f}")
    print(f"  {'Cash (uninvested):':<30s} ${'0':>10s}   ${full_capital - regime_capital:>14,.0f}")
    print(f"  {'Long side:':<30s} ${full_capital*0.5:>10,.0f}   ${regime_capital*0.5:>14,.0f}")
    if args.bot_k > 0:
        print(f"  {'Short side:':<30s} ${full_capital*0.5:>10,.0f}   ${regime_capital*0.5:>14,.0f}")
    print(f"  {'Per long stock:':<30s} ${full_long_alloc:>10,.0f}   ${regime_long_alloc:>14,.0f}")
    if args.bot_k > 0:
        print(f"  {'Per short stock:':<30s} ${full_short_alloc:>10,.0f}   ${regime_short_alloc:>14,.0f}")

    # Long picks
    print(f"\n{'-' * 95}")
    print(f"  LONG {args.top_k} STOCKS (buy these)")
    print(f"{'-' * 95}")
    print(f"  {'#':<4} {'Ticker':<7} {'Sector':<25} {'Price':>8} {'Score':>8} {'Mom5d':>7} {'$Full':>8} {'$Regime':>8}")
    print(f"  {'-' * 90}")

    sector_counts_long = defaultdict(int)
    for _, row in long_pf.iterrows():
        sector_counts_long[row["sector"]] += 1
        print(f"  {row['final_rank']:<4} {row['ticker']:<7} {row['sector']:<25} "
              f"${row['last_price']:>7.2f} {row['final_score']:>8.4f} "
              f"{row['mom_5d']:>+7.3f} ${full_long_alloc:>7,.0f} ${regime_long_alloc:>7,.0f}")

    # Short picks
    if args.bot_k > 0 and len(short_pf) > 0:
        print(f"\n{'-' * 95}")
        print(f"  SHORT {args.bot_k} STOCKS (short these)")
        print(f"{'-' * 95}")
        print(f"  {'#':<4} {'Ticker':<7} {'Sector':<25} {'Price':>8} {'Score':>8} {'Mom5d':>7} {'$Full':>8} {'$Regime':>8}")
        print(f"  {'-' * 90}")

        sector_counts_short = defaultdict(int)
        for _, row in short_pf.sort_values("final_rank", ascending=False).iterrows():
            sector_counts_short[row["sector"]] += 1
            print(f"  {row['final_rank']:<4} {row['ticker']:<7} {row['sector']:<25} "
                  f"${row['last_price']:>7.2f} {row['final_score']:>8.4f} "
                  f"{row['mom_5d']:>+7.3f} ${full_short_alloc:>7,.0f} ${regime_short_alloc:>7,.0f}")
    else:
        sector_counts_short = defaultdict(int)

    # Sector breakdown
    print(f"\n{'-' * 50}")
    print(f"  SECTOR EXPOSURE")
    print(f"{'-' * 50}")
    all_sectors = sorted(set(list(sector_counts_long.keys()) + list(sector_counts_short.keys())))
    print(f"  {'Sector':<30} {'Long':>5} {'Short':>6} {'Net':>5}")
    print(f"  {'-' * 48}")
    for sector in all_sectors:
        nl = sector_counts_long.get(sector, 0)
        ns = sector_counts_short.get(sector, 0)
        print(f"  {sector:<30} {nl:>5} {ns:>6} {nl - ns:>+5}")

    # Save to CSV
    output_path = OUTPUT_DIR / "latest_picks.csv"
    portfolio = pd.concat([long_pf, short_pf])
    save_cols = ["ticker", "side", "final_rank", "final_score", "pred_score",
                 "momentum_score", "mom_5d", "mom_10d", "sector", "last_price",
                 "weight", "dollars"]
    portfolio[save_cols].to_csv(output_path, index=False)
    print(f"\n  Saved to: {output_path}")

    # Also save full rankings
    full_path = OUTPUT_DIR / "full_rankings.csv"
    blended.to_csv(full_path, index=False)
    print(f"  Full rankings: {full_path}")

    save_markdown_report(
        args, regime, long_pf, short_pf, blended,
        full_long_alloc, regime_long_alloc,
        full_short_alloc, regime_short_alloc,
        full_capital, regime_capital, score,
        sector_counts_long, sector_counts_short
    )

    print(f"\n{'=' * 70}")
    print(f"  DONE -- Execute trades at Monday close")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
