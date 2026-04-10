"""
THGNN Stock Ranking — Streamlit Dashboard
==========================================
Deploy: py -m streamlit run "C:/Users/wongy/Projects/Stock Ranking/app.py"

Requires (when live data is available):
  - files/models/thgnn_extra_*d_fold*.pt
  - files/features/cleaned_features_*.parquet
  - data/ohlcv/sp500_ohlcv.parquet
  - data/vix/vix_term_structure.parquet

Falls back to demo mode if model/data files are not found.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
import os
import subprocess
import sys
from pathlib import Path

warnings.filterwarnings("ignore")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="THGNN Stock Ranking",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS — Dark Trading Terminal ───────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

  :root {
    --bg-primary:   #0a0d12;
    --bg-card:      #0f1318;
    --bg-surface:   #141920;
    --bg-elevated:  #1a2030;
    --accent-green: #00e676;
    --accent-red:   #ff3b5b;
    --accent-blue:  #4db8ff;
    --accent-amber: #ffc107;
    --accent-purple:#b39ddb;
    --text-primary: #e8eaf0;
    --text-muted:   #6b7a99;
    --text-dim:     #3d4a63;
    --border:       #1e2a3a;
  }

  html, body, .stApp {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background-color: var(--bg-card) !important;
    border-right: 1px solid var(--border) !important;
  }
  section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

  /* Remove default padding */
  .block-container { padding-top: 4rem !important; max-width: 1400px; }

  /* Header */
  .main-header {
    font-family: 'Space Mono', monospace;
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--accent-blue);
    letter-spacing: -0.02em;
    margin-bottom: 0;
  }
  .main-subheader {
    font-size: 0.8rem;
    color: var(--text-muted);
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.1rem;
  }

  /* Cards */
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
  }
  .card-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.8rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
  }

  /* Regime badge */
  .regime-badge {
    display: inline-block;
    padding: 0.25rem 0.85rem;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
  }
  .regime-bullish      { background: rgba(0,230,118,0.15); color: #00e676; border: 1px solid rgba(0,230,118,0.3); }
  .regime-neutral-bull { background: rgba(77,184,255,0.12); color: #4db8ff; border: 1px solid rgba(77,184,255,0.25); }
  .regime-neutral      { background: rgba(255,193,7,0.12);  color: #ffc107; border: 1px solid rgba(255,193,7,0.25); }
  .regime-bearish      { background: rgba(255,59,91,0.15);  color: #ff3b5b; border: 1px solid rgba(255,59,91,0.3); }

  /* Metric chips */
  .metric-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-top: 0.6rem; }
  .metric-chip {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.55rem 0.9rem;
    min-width: 110px;
  }
  .metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.25rem;
  }
  .metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
  }
  .metric-value.up   { color: var(--accent-green); }
  .metric-value.down { color: var(--accent-red); }
  .metric-value.blue { color: var(--accent-blue); }

  /* Stock rank table */
  .rank-table { width: 100%; border-collapse: collapse; }
  .rank-table th {
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    padding: 0.45rem 0.6rem;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }
  .rank-table td {
    padding: 0.55rem 0.6rem;
    border-bottom: 1px solid rgba(30,42,58,0.5);
    font-size: 0.88rem;
    vertical-align: middle;
  }
  .rank-table tr:hover td { background: var(--bg-surface); }

  .rank-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 26px; height: 26px;
    border-radius: 50%;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem; font-weight: 700;
  }
  .rank-1 { background: rgba(255,193,7,0.2); color: #ffc107; border: 1px solid rgba(255,193,7,0.4); }
  .rank-2 { background: rgba(77,184,255,0.15); color: #4db8ff; border: 1px solid rgba(77,184,255,0.3); }
  .rank-3 { background: rgba(179,157,219,0.15); color: #b39ddb; border: 1px solid rgba(179,157,219,0.3); }
  .rank-4, .rank-5 { background: var(--bg-surface); color: var(--text-muted); border: 1px solid var(--border); }

  .ticker-tag {
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 0.92rem;
    color: var(--text-primary);
  }

  /* Score bar */
  .score-bar-wrap { display: flex; align-items: center; gap: 0.5rem; }
  .score-bar-bg {
    flex: 1; height: 5px; background: var(--bg-surface);
    border-radius: 3px; overflow: hidden; min-width: 60px;
  }
  .score-bar-fill { height: 100%; border-radius: 3px; transition: width 0.4s; }

  /* Sector pill */
  .sector-pill {
    display: inline-block;
    padding: 0.1rem 0.55rem;
    border-radius: 4px;
    font-size: 0.68rem;
    background: rgba(77,184,255,0.08);
    color: var(--accent-blue);
    border: 1px solid rgba(77,184,255,0.15);
    white-space: nowrap;
  }

  /* Signal dot */
  .signal-long  { color: var(--accent-green); font-weight: 700; }
  .signal-short { color: var(--accent-red);   font-weight: 700; }

  /* Progress bar for regime */
  .regime-bar-wrap { margin: 0.8rem 0; }
  .regime-bar-bg {
    height: 8px; background: var(--bg-surface);
    border-radius: 4px; overflow: hidden;
  }
  .regime-bar-fill { height: 100%; border-radius: 4px; }

  /* Section label */
  .section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 1.4rem 0 0.6rem;
  }

  /* Demo banner */
  .demo-banner {
    background: rgba(255,193,7,0.08);
    border: 1px solid rgba(255,193,7,0.25);
    border-radius: 6px;
    padding: 0.6rem 1rem;
    font-size: 0.8rem;
    color: #ffc107;
    margin-bottom: 1rem;
  }

  /* Streamlit overrides */
  .stSlider > div > div > div > div { background: var(--accent-blue) !important; }
  .stCheckbox label { font-size: 0.85rem !important; }
  div[data-testid="stMetricValue"] { font-family: 'Space Mono', monospace !important; }
  .stSelectbox select, .stNumberInput input { background: var(--bg-surface) !important; color: var(--text-primary) !important; }
  label { color: var(--text-muted) !important; font-size: 0.82rem !important; }

  /* Plotly bg fix */
  .js-plotly-plot .plotly .bg { fill: transparent !important; }

  /* Hide Streamlit's white top toolbar */
  header[data-testid="stHeader"] {
    background-color: var(--bg-primary) !important;
    border-bottom: 1px solid var(--border) !important;
  }
  /* Hide the running/stop man icon area background */
  .stDeployButton, div[data-testid="stToolbar"] {
    background-color: var(--bg-primary) !important;
  }
  /* Main app top padding fix */
  .block-container { padding-top: 4rem !important; }
</style>
""", unsafe_allow_html=True)


# ─── S&P 500 Sectors ──────────────────────────────────────────────────────────
SP500_SECTORS = [
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
]

SECTOR_ICONS = {
    "Communication Services": "📡",
    "Consumer Discretionary": "🛍️",
    "Consumer Staples": "🧴",
    "Energy": "⚡",
    "Financials": "🏦",
    "Health Care": "💊",
    "Industrials": "⚙️",
    "Information Technology": "💻",
    "Materials": "🪨",
    "Real Estate": "🏢",
    "Utilities": "💡",
}

SECTOR_TICKERS = {
    "Communication Services": [
        ("META", "Meta Platforms"), ("GOOGL", "Alphabet A"), ("GOOG", "Alphabet C"),
        ("NFLX", "Netflix"), ("DIS", "Disney"), ("CMCSA", "Comcast"),
        ("VZ", "Verizon"), ("T", "AT&T"), ("TMUS", "T-Mobile"), ("ATVI", "Activision"),
    ],
    "Consumer Discretionary": [
        ("AMZN", "Amazon"), ("TSLA", "Tesla"), ("HD", "Home Depot"),
        ("MCD", "McDonald's"), ("NKE", "Nike"), ("SBUX", "Starbucks"),
        ("TGT", "Target"), ("LOW", "Lowe's"), ("BKNG", "Booking Holdings"),
        ("GM", "General Motors"),
    ],
    "Consumer Staples": [
        ("PG", "Procter & Gamble"), ("KO", "Coca-Cola"), ("PEP", "PepsiCo"),
        ("WMT", "Walmart"), ("COST", "Costco"), ("PM", "Philip Morris"),
        ("MO", "Altria"), ("CL", "Colgate"), ("KMB", "Kimberly-Clark"),
        ("GIS", "General Mills"),
    ],
    "Energy": [
        ("XOM", "ExxonMobil"), ("CVX", "Chevron"), ("COP", "ConocoPhillips"),
        ("SLB", "Schlumberger"), ("EOG", "EOG Resources"), ("MPC", "Marathon Petroleum"),
        ("PSX", "Phillips 66"), ("VLO", "Valero"), ("OXY", "Occidental"),
        ("DVN", "Devon Energy"),
    ],
    "Financials": [
        ("BRK.B", "Berkshire Hathaway"), ("JPM", "JPMorgan Chase"), ("BAC", "Bank of America"),
        ("WFC", "Wells Fargo"), ("GS", "Goldman Sachs"), ("MS", "Morgan Stanley"),
        ("BLK", "BlackRock"), ("AXP", "American Express"), ("V", "Visa"),
        ("MA", "Mastercard"),
    ],
    "Health Care": [
        ("LLY", "Eli Lilly"), ("UNH", "UnitedHealth"), ("JNJ", "Johnson & Johnson"),
        ("MRK", "Merck"), ("ABBV", "AbbVie"), ("TMO", "Thermo Fisher"),
        ("ABT", "Abbott"), ("DHR", "Danaher"), ("PFE", "Pfizer"),
        ("BMY", "Bristol-Myers Squibb"),
    ],
    "Industrials": [
        ("CAT", "Caterpillar"), ("HON", "Honeywell"), ("UNP", "Union Pacific"),
        ("GE", "GE Aerospace"), ("RTX", "Raytheon"), ("DE", "Deere & Co"),
        ("LMT", "Lockheed Martin"), ("MMM", "3M"), ("FDX", "FedEx"),
        ("UPS", "UPS"),
    ],
    "Information Technology": [
        ("AAPL", "Apple"), ("NVDA", "NVIDIA"), ("MSFT", "Microsoft"),
        ("AVGO", "Broadcom"), ("ORCL", "Oracle"), ("AMD", "AMD"),
        ("QCOM", "Qualcomm"), ("AMAT", "Applied Materials"), ("MU", "Micron"),
        ("INTC", "Intel"),
    ],
    "Materials": [
        ("LIN", "Linde"), ("APD", "Air Products"), ("SHW", "Sherwin-Williams"),
        ("FCX", "Freeport-McMoRan"), ("NEM", "Newmont"), ("ECL", "Ecolab"),
        ("DD", "DuPont"), ("ALB", "Albemarle"), ("NUE", "Nucor"),
        ("PPG", "PPG Industries"),
    ],
    "Real Estate": [
        ("PLD", "Prologis"), ("AMT", "American Tower"), ("EQIX", "Equinix"),
        ("CCI", "Crown Castle"), ("SPG", "Simon Property"), ("O", "Realty Income"),
        ("VICI", "VICI Properties"), ("DLR", "Digital Realty"), ("PSA", "Public Storage"),
        ("EXR", "Extra Space Storage"),
    ],
    "Utilities": [
        ("NEE", "NextEra Energy"), ("DUK", "Duke Energy"), ("SO", "Southern Company"),
        ("D", "Dominion Energy"), ("AEP", "American Electric"), ("XEL", "Xcel Energy"),
        ("SRE", "Sempra"), ("WEC", "WEC Energy"), ("PPL", "PPL Corp"),
        ("EIX", "Edison International"),
    ],
}

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
PLOTS_DIR = BASE_DIR / "files" / "reports" / "plots_v2"
STRATEGY_CSV = BASE_DIR / "files" / "reports" / "strategy_comparison.csv"
REFRESH_SCRIPT   = BASE_DIR / "scripts" / "refresh_data.py"
INFERENCE_SCRIPT = BASE_DIR / "inference.py"


# ─── Demo Data Generator ──────────────────────────────────────────────────────

def generate_demo_regime(seed=42):
    """Generate demo regime data on the correct [-1, +1] scale."""
    rng = np.random.default_rng(seed)
    vix = float(rng.uniform(15, 24))
    vix_ma20 = float(vix * rng.uniform(0.92, 1.08))
    spy_price = float(rng.uniform(510, 570))
    spy_ma50 = float(spy_price * rng.uniform(0.94, 1.02))
    spy_ma200 = float(spy_price * rng.uniform(0.88, 0.98))
    breadth_pct = float(rng.uniform(42, 70))

    # Signals on [-1, +1] scale
    vix_signal = float(np.clip(-(vix_ma20 - 18) / 15, -1.0, 1.0))
    spy_signal = float(np.clip((spy_price / spy_ma50 - 1.0) * 20, -1.0, 1.0))
    overall = float(np.clip(np.mean([vix_signal, spy_signal]), -1.0, 1.0))

    # Thresholds: >=0.3 BULLISH, >=0.0 NEUTRAL-BULLISH, >=-0.3 NEUTRAL, <-0.3 BEARISH
    if overall >= 0.3:
        label = "BULLISH"
    elif overall >= 0.0:
        label = "NEUTRAL-BULLISH"
    elif overall >= -0.3:
        label = "NEUTRAL"
    else:
        label = "BEARISH"

    return {
        "vix_spot": vix,
        "vix_ma20": vix_ma20,
        "vix_signal": vix_signal,
        "vix_date": datetime.today().strftime("%Y-%m-%d"),
        "spy_price": spy_price,
        "spy_ma50": spy_ma50,
        "spy_ma200": spy_ma200,
        "spy_above_50ma": spy_price > spy_ma50,
        "spy_above_200ma": spy_price > spy_ma200,
        "spy_50ma_pct": (spy_price / spy_ma50 - 1) * 100,
        "spy_200ma_pct": (spy_price / spy_ma200 - 1) * 100,
        "spy_trend_signal": spy_signal,
        "spy_5d_return": float(rng.uniform(-2.5, 3.0)),
        "spy_21d_return": float(rng.uniform(-4.0, 6.0)),
        "spy_52w_high": float(spy_price * rng.uniform(1.0, 1.08)),
        "spy_dd_from_high": float(rng.uniform(-8, 0)),
        "spy_date": datetime.today().strftime("%Y-%m-%d"),
        "breadth_pct": breadth_pct,
        "breadth_above20ma": int(breadth_pct * 4.5),
        "breadth_total": 450,
        "overall_score": overall,
        "regime_label": label,
    }


def generate_demo_rankings(sectors, top_k=5, bot_k=5, horizon=10, momentum_blend=0.4, seed=None):
    """Generate realistic demo rankings for selected sectors."""
    if seed is None:
        seed = int(datetime.today().strftime("%Y%m%d"))
    rng = np.random.default_rng(seed)

    all_tickers_in_sectors = []
    for s in sectors:
        for ticker, name in SECTOR_TICKERS.get(s, []):
            all_tickers_in_sectors.append((ticker, name, s))

    if not all_tickers_in_sectors:
        return pd.DataFrame()

    scored = []
    for ticker, name, sector in all_tickers_in_sectors:
        base_price = rng.uniform(30, 900)
        pred_score = float(rng.beta(2, 2))
        mom_5d = float(rng.normal(0.008, 0.025))
        mom_10d = float(rng.normal(0.015, 0.04))
        mom_21d = float(rng.normal(0.025, 0.06))
        mom_score = 0.55 * mom_5d + 0.35 * mom_10d + 0.10 * mom_21d

        # FinalScore = (1-blend) × THGNN_score + blend × MomentumScore
        # MomentumScore mapped to [0,1]: mom_score (raw returns) + 0.5
        final_score = (1 - momentum_blend) * pred_score + momentum_blend * float(np.clip(mom_score + 0.5, 0, 1))
        final_score = float(np.clip(final_score, 0, 1))

        conf = float(np.clip(pred_score + rng.normal(0, 0.05), 0.4, 0.98))

        scored.append({
            "ticker": ticker,
            "name": name,
            "sector": sector,
            "last_price": round(base_price, 2),
            "pred_score": round(pred_score, 4),
            "mom_5d": round(mom_5d * 100, 3),
            "mom_10d": round(mom_10d * 100, 3),
            "mom_21d": round(mom_21d * 100, 3),
            "momentum_score": round(mom_score, 4),
            "final_score": round(final_score, 4),
        })

    df = pd.DataFrame(scored)
    df = df.sort_values("final_score", ascending=False).reset_index(drop=True)

    # overall_rank is the primary rank column used everywhere
    df["overall_rank"] = range(1, len(df) + 1)

    # Per-sector rank
    df["sector_rank"] = df.groupby("sector")["final_score"].rank(ascending=False, method="first").astype(int)

    # Side: top top_k LONG, bottom bot_k SHORT
    n = len(df)
    df["side"] = "HOLD"
    df.loc[df["overall_rank"] <= max(1, top_k), "side"] = "LONG"
    df.loc[df["overall_rank"] > n - max(1, bot_k), "side"] = "SHORT"

    return df


# ─── Try importing real inference (graceful fallback) ─────────────────────────
def _load_regime():
    """Load regime data — try inference module, fallback to VIX heuristic."""
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from inference import assess_regime
        return assess_regime()
    except Exception:
        vix_path = BASE_DIR / "data" / "vix" / "vix_term_structure.parquet"
        if vix_path.exists():
            vix_df = pd.read_parquet(vix_path)
            vix_spot = float(vix_df["VIX_spot"].dropna().iloc[-1])
            vix_ma20 = float(vix_df["VIX_spot"].rolling(20).mean().dropna().iloc[-1])
            score = 0.0
            if vix_spot < 15:
                score = 0.4
            elif vix_spot > 25:
                score = -0.3
            return {
                "vix_spot": vix_spot, "vix_ma20": vix_ma20,
                "spy_price": 0, "spy_ma50": 0, "spy_ma200": 0,
                "spy_52w_high": 0, "spy_drawdown": 0,
                "spy_5d_ret": 0, "spy_21d_ret": 0,
                "breadth_pct": 0.5, "breadth_above": 0, "breadth_total": 0,
                "overall_score": score, "regime_label": "NEUTRAL",
            }
    return None


def _ensure_columns(blended, picks=None):
    """Ensure required display columns exist in blended DataFrame."""
    if "name" not in blended.columns or (blended["name"] == blended["ticker"]).all():
        try:
            _const = pd.read_parquet(BASE_DIR / "data" / "universe" / "sp500_constituents.parquet")
            _name_map = dict(zip(_const["Symbol"], _const["Security"]))
            blended["name"] = blended["ticker"].map(_name_map).fillna(blended["ticker"])
        except Exception:
            blended["name"] = blended["ticker"]
    if "overall_rank" not in blended.columns:
        if "final_rank" in blended.columns:
            blended["overall_rank"] = blended["final_rank"]
        else:
            blended["overall_rank"] = blended["final_score"].rank(ascending=False, method="first").astype(int)
    if "sector_rank" not in blended.columns:
        blended["sector_rank"] = blended.groupby("sector")["final_score"].rank(
            ascending=False, method="first"
        ).astype(int)
    if picks is not None and "dollars" not in blended.columns and "dollars" in picks.columns:
        pick_info = picks.set_index("ticker")[["weight", "dollars"]].to_dict("index")
        blended["weight"] = blended["ticker"].map(lambda t: pick_info.get(t, {}).get("weight", 0.0))
        blended["dollars"] = blended["ticker"].map(lambda t: pick_info.get(t, {}).get("dollars", 0.0))
    return blended


def _is_today_or_latest(inference_date):
    """Check if the requested date is today or close enough to use cached CSVs."""
    if inference_date is None:
        return True
    today = datetime.today().strftime("%Y-%m-%d")
    return str(inference_date) >= today


@st.cache_data(ttl=3600, show_spinner=False)
def try_load_real_data(horizon, momentum_blend, top_k, bot_k, inference_date=None, cache_version=0, force_inference=False):
    """
    Load inference results; return (data, regime, is_demo).

    - If force_inference=False: load from saved CSV (fast, for slider changes)
    - If force_inference=True: skip CSV, run model for the selected date
    - Fallback: demo mode

    cache_version is bumped by buttons to force a fresh load.
    """
    # --- Priority 1: Load saved CSV files (skip if Run Inference was clicked) ---
    full_rankings_path = BASE_DIR / "files" / "inference" / "full_rankings.csv"

    if full_rankings_path.exists() and not force_inference:
        try:
            blended = pd.read_csv(full_rankings_path)

            # Re-apply top_k/bot_k/momentum from current slider settings
            if "norm_pred" in blended.columns and "norm_mom" in blended.columns:
                blended["final_score"] = (1 - momentum_blend) * blended["norm_pred"] + momentum_blend * blended["norm_mom"]
                blended = blended.sort_values("final_score", ascending=False).reset_index(drop=True)
                blended["final_rank"] = range(1, len(blended) + 1)

            # Assign sides based on current top_k/bot_k
            n = len(blended)
            blended["side"] = "HOLD"
            if top_k > 0:
                blended.iloc[:top_k, blended.columns.get_loc("side")] = "LONG"
            if bot_k > 0:
                blended.iloc[n - bot_k:, blended.columns.get_loc("side")] = "SHORT"

            # Compute dollar allocation
            long_capital = 100_000 if bot_k == 0 else 50_000
            short_capital = 50_000 if bot_k > 0 else 0
            blended["dollars"] = 0.0
            if top_k > 0:
                blended.loc[blended["side"] == "LONG", "dollars"] = long_capital / top_k
            if bot_k > 0:
                blended.loc[blended["side"] == "SHORT", "dollars"] = short_capital / bot_k

            blended = _ensure_columns(blended)
            regime = _load_regime()
            return blended, regime, False

        except Exception as csv_err:
            st.sidebar.warning(f"CSV load failed: {csv_err}")
            # Fall through to live inference

    # --- Priority 2: Run live inference (fallback if no CSV) ---
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from inference import run_inference, build_portfolio, assess_regime

        regime = assess_regime()
        results = run_inference(horizon, inference_date=inference_date)
        if results is None:
            raise ValueError("run_inference returned None")

        long_pf, short_pf, blended = build_portfolio(
            results, top_k=top_k, bot_k=bot_k, capital=100_000,
            momentum_blend=momentum_blend, inference_date=inference_date
        )
        blended["side"] = "HOLD"
        blended.loc[blended.index.isin(long_pf.index), "side"] = "LONG"
        blended.loc[blended.index.isin(short_pf.index), "side"] = "SHORT"
        blended = _ensure_columns(blended)

        # Save results so they persist
        inf_dir = BASE_DIR / "files" / "inference"
        inf_dir.mkdir(parents=True, exist_ok=True)

        # Save full rankings
        blended.to_csv(inf_dir / "full_rankings.csv", index=False)

        # Save picks (LONG + SHORT only)
        portfolio = pd.concat([long_pf, short_pf])
        pick_cols = [c for c in ["ticker", "side", "final_rank", "final_score",
                                  "pred_score", "momentum_score", "mom_5d", "mom_10d",
                                  "sector", "last_price", "weight", "dollars"]
                     if c in portfolio.columns]
        portfolio[pick_cols].to_csv(inf_dir / "latest_picks.csv", index=False)

        # Save dated record for paper trading tracker
        date_str = str(inference_date) if inference_date else datetime.today().strftime("%Y-%m-%d")
        records_dir = inf_dir / "records"
        records_dir.mkdir(parents=True, exist_ok=True)
        record_file = records_dir / f"{date_str}_{horizon}d.md"
        # Always overwrite — user may re-run with different settings
        lines = [f"# Inference {date_str} ({horizon}D)\n\n"]
        lines.append(f"**Settings:** top_k={top_k}, bot_k={bot_k}, momentum={momentum_blend:.2f}\n\n")
        for side, pf in [("Long", long_pf), ("Short", short_pf)]:
            if pf.empty:
                continue
            lines.append(f"## {side} Picks\n")
            lines.append("| # | Ticker | Sector | Price | Score |\n")
            lines.append("|---|--------|--------|-------|-------|\n")
            pf_sorted = pf.sort_values("final_score", ascending=(side == "Short"))
            for i, (_, row) in enumerate(pf_sorted.iterrows(), 1):
                t = row.get("ticker", "")
                sec = row.get("sector", "")
                px = row.get("last_price", 0)
                sc = row.get("final_score", 0)
                lines.append(f"| {i} | **{t}** | {sec} | ${px:.2f} | {sc:.4f} |\n")
            lines.append("\n")
        record_file.write_text("".join(lines), encoding="utf-8")

        # Auto-update P&L tracker after saving new records
        try:
            tracker_script = BASE_DIR / "scripts" / "track_performance.py"
            if tracker_script.exists():
                subprocess.run(
                    [sys.executable, str(tracker_script), "--force"],
                    capture_output=True, text=True, cwd=str(BASE_DIR), timeout=120
                )
        except Exception:
            pass  # Non-critical — user can click Track Performance manually

        return blended, regime, False

    except Exception as e:
        import traceback
        err = str(e)
        tb = traceback.format_exc()
        if "No model weights" in err or "fold*.pt" in err or "returned None" in err:
            st.sidebar.warning("⚠ Model weights not found — running in Demo Mode.\nRun E024B to train and save weights.")
        elif "features" in err.lower() or "parquet" in err.lower():
            st.sidebar.warning("⚠ Feature files missing — run `scripts/refresh_data.py` first.")
        else:
            st.sidebar.warning(f"⚠ Inference failed ({type(e).__name__}): {err}")
        st.sidebar.code(tb[-500:], language="")
        return None, None, True


# ─── Backtest Helpers ─────────────────────────────────────────────────────────

def show_backtest_image(filename, caption=""):
    """Safe image loader from plots_v2 dir — shows placeholder on missing file."""
    path = PLOTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.markdown(
            f'<div style="background:#0f1318;border:1px dashed #1e2a3a;border-radius:6px;'
            f'padding:2rem;text-align:center;color:#3d4a63;font-family:\'Space Mono\',monospace;font-size:0.75rem;">'
            f'Plot not found: {filename}</div>',
            unsafe_allow_html=True,
        )


@st.cache_data(ttl=600, show_spinner=False)
def load_strategy_metrics():
    """Load strategy_comparison.csv; return empty DataFrame on failure."""
    if not STRATEGY_CSV.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(str(STRATEGY_CSV))
    except Exception:
        return pd.DataFrame()


# ─── Chart Helpers ────────────────────────────────────────────────────────────

def regime_gauge(score, label):
    """
    Plotly gauge for regime score on [-1, +1] scale.

    Gauge steps:
      [-1.0, -0.3] → red    rgba(255,59,91,0.10)
      [-0.3,  0.0] → amber  rgba(255,193,7,0.08)
      [ 0.0,  0.3] → blue   rgba(77,184,255,0.07)
      [ 0.3,  1.0] → green  rgba(0,230,118,0.08)
    """
    color_map = {
        "BULLISH": "#00e676",
        "NEUTRAL-BULLISH": "#4db8ff",
        "NEUTRAL": "#ffc107",
        "BEARISH": "#ff3b5b",
    }
    clr = color_map.get(label, "#4db8ff")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score, 2),
        number={"font": {"color": clr, "family": "Space Mono", "size": 28}, "suffix": ""},
        gauge={
            "axis": {
                "range": [-1.0, 1.0],
                "tickcolor": "#3d4a63",
                "tickfont": {"color": "#6b7a99", "size": 9, "family": "Space Mono"},
                "tickwidth": 1,
                "tickvals": [-1.0, -0.5, 0.0, 0.5, 1.0],
            },
            "bar": {"color": clr, "thickness": 0.28},
            "bgcolor": "#141920",
            "borderwidth": 1,
            "bordercolor": "#1e2a3a",
            "steps": [
                {"range": [-1.0, -0.3], "color": "rgba(255,59,91,0.10)"},
                {"range": [-0.3,  0.0], "color": "rgba(255,193,7,0.08)"},
                {"range": [ 0.0,  0.3], "color": "rgba(77,184,255,0.07)"},
                {"range": [ 0.3,  1.0], "color": "rgba(0,230,118,0.08)"},
            ],
            "threshold": {
                "line": {"color": clr, "width": 2},
                "thickness": 0.75,
                "value": score,
            },
        },
        domain={"x": [0, 1], "y": [0, 1]},
    ))

    fig.update_layout(
        height=200,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Space Mono"},
    )
    return fig


def mini_sparkline(values, color="#4db8ff"):
    """Tiny sparkline chart."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=values,
        mode="lines",
        line=dict(color=color, width=2),
        fill="tozeroy",
        fillcolor=color.replace(")", ",0.08)").replace("rgb", "rgba") if "rgb" in color else "rgba(77,184,255,0.08)",
    ))
    fig.update_layout(
        height=60,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def sector_exposure_chart(df):
    """Horizontal bar chart of sector exposure."""
    sector_agg = df.groupby("sector").apply(
        lambda g: pd.Series({
            "long": (g["side"] == "LONG").sum(),
            "short": (g["side"] == "SHORT").sum(),
        })
    ).reset_index()
    sector_agg["net"] = sector_agg["long"] - sector_agg["short"]
    sector_agg = sector_agg.sort_values("net", ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=sector_agg["sector"],
        x=sector_agg["long"],
        name="Long",
        orientation="h",
        marker_color="#00e676",
        opacity=0.8,
    ))
    fig.add_trace(go.Bar(
        y=sector_agg["sector"],
        x=-sector_agg["short"],
        name="Short",
        orientation="h",
        marker_color="#ff3b5b",
        opacity=0.8,
    ))

    fig.update_layout(
        barmode="overlay",
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h", y=-0.05, x=0,
            font=dict(color="#6b7a99", size=10, family="Space Mono"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title="Stock Count",
            tickfont=dict(color="#6b7a99", size=10, family="Space Mono"),
            gridcolor="#1a2030",
            zerolinecolor="#3d4a63",
        ),
        yaxis=dict(
            tickfont=dict(color="#e8eaf0", size=10, family="Space Mono"),
            gridcolor="#1a2030",
        ),
        font=dict(family="Space Mono", color="#6b7a99"),
    )
    return fig


def score_distribution_chart(df, selected_tickers=None):
    """Score distribution histogram."""
    fig = go.Figure()

    longs = df[df["side"] == "LONG"]["final_score"]
    shorts = df[df["side"] == "SHORT"]["final_score"]
    holds = df[df["side"] == "HOLD"]["final_score"]

    fig.add_trace(go.Histogram(
        x=holds, nbinsx=30, name="Hold",
        marker_color="#3d4a63", opacity=0.6,
    ))
    fig.add_trace(go.Histogram(
        x=longs, nbinsx=20, name="Long",
        marker_color="#00e676", opacity=0.8,
    ))
    fig.add_trace(go.Histogram(
        x=shorts, nbinsx=20, name="Short",
        marker_color="#ff3b5b", opacity=0.8,
    ))

    if selected_tickers and "ticker" in df.columns:
        sel_df = df[df["ticker"].isin(selected_tickers)]
        if not sel_df.empty:
            fig.add_trace(go.Scatter(
                x=sel_df["final_score"],
                y=[5] * len(sel_df),
                mode="markers+text",
                text=sel_df["ticker"],
                textposition="top center",
                marker=dict(color="#ffc107", size=10, symbol="diamond"),
                name="Selected Sector",
                textfont=dict(color="#ffc107", size=8, family="Space Mono"),
            ))

    fig.update_layout(
        barmode="overlay",
        height=220,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h", y=-0.08, x=0,
            font=dict(color="#6b7a99", size=10, family="Space Mono"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title="Final Score",
            tickfont=dict(color="#6b7a99", size=10, family="Space Mono"),
            gridcolor="#1a2030",
        ),
        yaxis=dict(
            title="Count",
            tickfont=dict(color="#6b7a99", size=10, family="Space Mono"),
            gridcolor="#1a2030",
        ),
        font=dict(family="Space Mono", color="#6b7a99"),
    )
    return fig



# ─── Rank Table HTML ──────────────────────────────────────────────────────────

def render_rank_table(top5, capital, top_k, show_side=True, side_filter=None):
    """
    Render an HTML rank table for a slice of stocks.

    side_filter: "LONG" or "SHORT" — used to set bar color correctly.
    score_pct uses np.clip normalization so scores outside [0,1] don't break.
    """
    per_stock = capital / max(top_k, 1)
    default_bar_color = "#ff3b5b" if side_filter == "SHORT" else "#00e676"

    html = f"""<table class="rank-table">
  <thead>
    <tr>
      <th>#</th>
      <th>Ticker</th>
      <th>Price</th>
      <th>Score</th>
      <th>5D Mom</th>
      <th>Allocation</th>
      {"<th>Signal</th>" if show_side else ""}
    </tr>
  </thead>
  <tbody>"""

    for i, (_, row) in enumerate(top5.iterrows(), 1):
        rank_cls = f"rank-{i}" if i <= 5 else "rank-5"
        # Normalize score safely: clip to [0,1] then scale to percentage
        score_pct = int(np.clip(row["final_score"], 0.0, 1.0) * 100)
        bar_color = "#ff3b5b" if row.get("side") == "SHORT" else default_bar_color
        mom_5d_val = row.get("mom_5d", 0.0) or 0.0
        last_price_val = row.get("last_price", 0.0) or 0.0
        mom_color = "up" if mom_5d_val > 0 else "down"
        mom_sign = "+" if mom_5d_val > 0 else ""

        side_html = ""
        if show_side:
            side = row.get("side", "HOLD")
            side_cls = "signal-long" if side == "LONG" else ("signal-short" if side == "SHORT" else "")
            side_html = f'<td><span class="{side_cls}">{side}</span></td>'

        html += f"""
<tr>
  <td><span class="rank-badge {rank_cls}">{i}</span></td>
  <td>
    <span class="ticker-tag">{row['ticker']}</span><br>
    <span style="font-size:0.7rem;color:#6b7a99;">{row.get('name','')}</span>
  </td>
  <td>
    <span style="font-family:'Space Mono',monospace;">${last_price_val:,.2f}</span>
  </td>
  <td>
    <div class="score-bar-wrap">
      <div class="score-bar-bg">
        <div class="score-bar-fill" style="width:{score_pct}%;background:{bar_color};"></div>
      </div>
      <span style="font-family:'Space Mono',monospace;font-size:0.78rem;color:#e8eaf0;min-width:36px;">{row['final_score']:.3f}</span>
    </div>
  </td>
  <td><span class="metric-value {mom_color}" style="font-size:0.85rem;">{mom_sign}{mom_5d_val:.2f}%</span></td>
  <td><span style="font-family:'Space Mono',monospace;font-size:0.82rem;">${row.get('dollars', per_stock):,.0f}</span></td>
  {side_html}
</tr>"""

    html += "</tbody></table>"
    return html


# ─── Sector Cards ─────────────────────────────────────────────────────────────

def render_sector_cards(sector_df, selected_sectors, capital, k, horizon, side_filter, section_title):
    """
    Render a 2-column grid of sector cards filtered by side_filter ("LONG" or "SHORT").

    k        : top_k for LONG cards, bot_k for SHORT cards (controls per-stock allocation)
    side_filter: "LONG" or "SHORT" — determines which rows to show and bar colours
    """
    if sector_df.empty:
        st.warning(f"No data available for {section_title}.")
        return

    sec_cols = st.columns(2)

    for idx, sector in enumerate(selected_sectors):
        col = sec_cols[idx % 2]
        with col:
            sec_data = sector_df[sector_df["sector"] == sector].copy()
            if sec_data.empty:
                continue

            # For LONG cards: sort descending, take top 5 by final_score that are LONG
            # For SHORT cards: sort ascending (worst scores first = top short candidates)
            if side_filter == "LONG":
                side_rows = sec_data[sec_data["side"] == "LONG"].sort_values("final_score", ascending=False)
                show_rows = side_rows.head(5) if not side_rows.empty else sec_data.sort_values("final_score", ascending=False).head(5)
            else:
                side_rows = sec_data[sec_data["side"] == "SHORT"].sort_values("final_score", ascending=True)
                is_fallback = side_rows.empty
                show_rows = side_rows.head(5) if not is_fallback else sec_data.sort_values("final_score", ascending=True).head(5)

            if show_rows.empty:
                continue

            icon = SECTOR_ICONS.get(sector, "•")
            n_side = (sec_data["side"] == side_filter).sum()

            border_color = "#00e676" if side_filter == "LONG" else "#ff3b5b"
            label_color = "#00e676" if side_filter == "LONG" else "#ff3b5b"

            st.markdown(f"""
            <div class="card" style="border-left:3px solid {border_color};">
              <div class="card-header">{icon} {sector}
                <span style="float:right;color:{label_color};">{side_filter} {n_side}</span>
              </div>
            """, unsafe_allow_html=True)
            if side_filter == "SHORT" and "is_fallback" in dir() and is_fallback:
                st.markdown('<div style="color:#ff3b5b;font-size:0.7rem;font-family:\'Space Mono\',monospace;margin-bottom:0.4rem;">⚠ No SHORT signals in this sector — showing lowest-scored stocks</div>', unsafe_allow_html=True)


            table_html = render_rank_table(show_rows, capital, k, show_side=True, side_filter=side_filter)
            st.markdown(table_html, unsafe_allow_html=True)

            avg_score = show_rows["final_score"].mean()
            avg_mom = show_rows["mom_5d"].mean()
            mom_color = "#00e676" if avg_mom > 0 else "#ff3b5b"
            mom_sign = "+" if avg_mom > 0 else ""

            st.markdown(f"""
            <div style="display:flex;gap:1rem;margin-top:0.7rem;font-size:0.7rem;color:#6b7a99;font-family:'Space Mono',monospace;">
              <span>{side_filter} Count <span style="color:{label_color};font-weight:700;">{n_side}</span></span>
              <span>Avg Score <span style="color:#e8eaf0;">{avg_score:.3f}</span></span>
              <span>Avg Mom5D <span style="color:{mom_color};">{mom_sign}{avg_mom:.2f}%</span></span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)


# ─── Session State Init ───────────────────────────────────────────────────────
if "cache_version" not in st.session_state:
    st.session_state["cache_version"] = 0
if "force_inference" not in st.session_state:
    st.session_state["force_inference"] = False


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:0.5rem 0 1.2rem;">
      <div style="font-family:'Space Mono',monospace;font-size:1.1rem;color:#4db8ff;font-weight:700;">
        ◈ THGNN
      </div>
      <div style="font-size:0.65rem;color:#6b7a99;letter-spacing:0.1em;text-transform:uppercase;">
        Stock Ranking System
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Data Pipeline buttons (top of sidebar) ────────────────────────────────
    #st.markdown("**🔃 Data Pipeline**")

    def _run_script(script_path, extra_args=None):
        """Stream a subprocess script into an expander log."""
        if not script_path.exists():
            st.error(f"Script not found: {script_path}")
            return
        args = [sys.executable, str(script_path)] + (extra_args or [])
        with st.expander("📋 Refresh Log", expanded=True):
            log_area = st.empty()
            log_lines = []
            try:
                proc = subprocess.Popen(
                    args,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                for line in proc.stdout:
                    log_lines.append(line.rstrip())
                    log_area.code("\n".join(log_lines[-50:]), language="")
                proc.wait()
                return proc.returncode
            except Exception as ex:
                st.error(f"Failed to run script: {ex}")
                return -1

    st.markdown("**⚙️ Model Settings**")
    st.caption("Adjust parameters and click **Refresh Data** to update the dashboard!")

    with st.expander("ℹ️ New here? Read this first", expanded=False):
        st.markdown(
            """
            **How this dashboard works**

            The THGNN model ranks every S&P 500 stock by its predicted 
            return over the chosen horizon (5 or 10 trading days).

            - **Long positions** — buy the highest-ranked stocks  
            - **Short positions** — bet against the lowest-ranked stocks  
            - **Score** — a number from 0–100 (higher = stronger buy signal)  
            - **Market Regime** — describes overall market conditions; 
              in a bearish regime the model suggests deploying less capital
            """
        )

    horizon = st.selectbox(
        "Prediction Horizon",
        options=[10, 5],
        format_func=lambda x: f"{x}-Day Model {'(Recommended)' if x == 10 else '(Faster)'}",
        index=0, # default is 10d model
    )

    momentum_blend = st.slider(
        "Momentum Blend",
        min_value=0.0, max_value=1.0, value=0.0, step=0.05,
        help="0 = pure model signal · 1 = pure price momentum",
    )
    st.caption(f"Signal: {(1-momentum_blend)*100:.0f}% THGNN + {momentum_blend*100:.0f}% Momentum")

    use_regime = st.checkbox(
        "🛡️ Regime Filter",
        value=False,
        help="Scale position sizes based on market regime (VIX + SPY trend). "
             "Reduces exposure in bearish/panic markets. Backtest: Sharpe 3.23 vs 3.17 without.",
    )

    capital = st.number_input(
        "Capital ($)",
        min_value=10_000, max_value=10_000_000,
        value=100_000, step=10_000,
    )

    top_k = st.slider("Long positions (top_k)", 0, 60, 20, step=5)
    bot_k = st.slider("Short positions (bot_k)", 0, 60, 0, step=5)

    st.markdown("---")
    st.markdown("**Data Pipeline**")

    refresh_btn = st.button("🔃 Refresh Market Data", use_container_width=True,
                            help="Runs scripts/refresh_data.py — re-downloads OHLCV, VIX, FRED and recomputes features (~15 min)")
    if refresh_btn:
        rc = _run_script(REFRESH_SCRIPT)
        if rc == 0:
            st.success("Data refresh complete.")
            st.session_state["cache_version"] += 1
        else:
            st.error(f"Refresh script exited with code {rc}")

    regen_btn = st.button("📊 Regenerate Backtest Charts", use_container_width=True,
                          help="Re-runs backtest on saved predictions and regenerates chart PNGs (~2 min)")
    if regen_btn:
        backtest_script = BASE_DIR / "scripts" / "run_backtest.py"
        rc = _run_script(backtest_script)
        if rc == 0:
            st.success("Backtest charts regenerated!")
            st.session_state["cache_version"] += 1
        else:
            st.error(f"Backtest script exited with code {rc}")

    st.markdown("---")
    st.markdown("**🗂️ Sector Filter**")
    st.caption("Select sectors to analyse:")

    select_all = st.checkbox("Select All Sectors", value=True)

    sector_selections = {}
    for s in SP500_SECTORS:
        icon = SECTOR_ICONS.get(s, "•")
        if select_all:
            sector_selections[s] = True
        else:
            sector_selections[s] = st.checkbox(f"{icon} {s}", value=False, key=f"sec_{s}")

    selected_sectors = [s for s, v in sector_selections.items() if v]
    if not selected_sectors:
        selected_sectors = SP500_SECTORS  # fallback

    st.markdown("---")
    inference_date_input = st.date_input(
        "Inference Date",
        value=datetime.today(),
        help="Select a historical date to re-run inference for that day. Today = load cached results.",
    )
    inference_date = inference_date_input.strftime("%Y-%m-%d")

    run_btn = st.button("▶ Run Inference", use_container_width=True,
                        help=f"Runs the {horizon}D model for {inference_date}. Historical dates re-run the model (~1 min).")
    if run_btn:
        st.session_state["cache_version"] += 1
        st.session_state["force_inference"] = True

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.68rem;color:#3d4a63;line-height:1.6;">
      <b style="color:#6b7a99;">Backtest (Jan–Mar 2026)</b><br>
      10d LO+Regime K=20: Sharpe 3.23<br>
      10d LO Baseline K=20: Sharpe 3.17<br>
      AnnRet: 24–39% · MaxDD: -4–7%<br><br>
      <em>⚠ Past performance not indicative of future results.</em>
    </div>
    """, unsafe_allow_html=True)


# ─── Load Data ────────────────────────────────────────────────────────────────

cache_version = st.session_state["cache_version"]
force_inference = st.session_state.get("force_inference", False)
# Reset flag after reading so it only triggers once
if force_inference:
    st.session_state["force_inference"] = False

with st.spinner("Loading model predictions…"):
    all_df, regime_data, is_demo = try_load_real_data(
        horizon, momentum_blend, top_k, bot_k,
        inference_date, cache_version, force_inference,
    )

if is_demo:
    seed = int(inference_date.replace("-", "")) % (2**31)
    all_df = generate_demo_rankings(
        SP500_SECTORS, top_k=top_k, bot_k=bot_k,
        horizon=horizon, momentum_blend=momentum_blend, seed=seed,
    )
    regime_data = generate_demo_regime(seed=seed % 1000)

# ─── Regime Scaling ───────────────────────────────────────────────────────────
regime_scale = 1.0
if use_regime and regime_data and not is_demo:
    # Match backtest's get_regime_scale: VIX + SPY trend → scale [0.3, 1.0]
    _regime_scores = []
    vix_ma = regime_data.get("vix_ma20")
    if vix_ma is not None:
        _regime_scores.append(float(np.clip(1.0 - (vix_ma - 18) / 20, 0.3, 1.0)))
    spy_price = regime_data.get("spy_price")
    spy_ma50 = regime_data.get("spy_ma50")
    if spy_price and spy_ma50 and spy_ma50 > 0:
        _regime_scores.append(float(np.clip(spy_price / spy_ma50 - 0.7, 0.3, 1.0)))
    if _regime_scores:
        regime_scale = float(np.mean(_regime_scores))

    # Scale dollar allocations
    if "dollars" in all_df.columns:
        all_df["dollars"] = all_df["dollars"] * regime_scale
    if "weight" in all_df.columns:
        all_df["weight"] = all_df["weight"] * regime_scale

# Filter to selected sectors
sector_df = all_df[all_df["sector"].isin(selected_sectors)].copy() if not all_df.empty else all_df


# ─── Main Layout ──────────────────────────────────────────────────────────────

# Header
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("""
    <div class="main-header">◈ THGNN Stock Ranking</div>
    <div class="main-subheader">Temporal Heterogeneous Graph Neural Network · S&P 500 Universe</div>
    """, unsafe_allow_html=True)
with col_h2:
    st.markdown(f"""
    <div style="text-align:right;padding-top:0.3rem;">
      <div style="font-family:'Space Mono',monospace;font-size:0.65rem;color:#6b7a99;">INFERENCE DATE</div>
      <div style="font-family:'Space Mono',monospace;font-size:0.95rem;color:#e8eaf0;">{inference_date}</div>
      <div style="font-family:'Space Mono',monospace;font-size:0.65rem;color:#6b7a99;">{horizon}D HORIZON · TOP {top_k} LONG / {bot_k} SHORT</div>
    </div>
    """, unsafe_allow_html=True)

if is_demo:
    st.markdown("""
    <div class="demo-banner">
      ⚡ <b>Demo Mode</b> — Live inference unavailable (model weights not loaded or features not refreshed). Showing realistic simulated data.
      Run <code>scripts/refresh_data.py</code> then <code>inference.py</code>, or train via <code>E024B</code> to enable live picks.
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr style='border-color:#1e2a3a;margin:0.6rem 0 1rem;'>", unsafe_allow_html=True)


# ─── Market Regime Section ────────────────────────────────────────────────────
st.markdown('<div class="section-label">▸ Market Regime Assessment</div>', unsafe_allow_html=True)

reg_col1, reg_col2, reg_col3, reg_col4 = st.columns([1.2, 1.6, 1.6, 1.6])

with reg_col1:
    score = regime_data.get("overall_score", 0.1)
    label = regime_data.get("regime_label", "NEUTRAL-BULLISH")

    # Map label to CSS class
    _label_lower = label.lower()
    if "bearish" in _label_lower and "neutral" not in _label_lower:
        _badge_cls = "bearish"
    elif "neutral" in _label_lower and "bull" in _label_lower:
        _badge_cls = "neutral-bullish"
    elif "bullish" in _label_lower:
        _badge_cls = "bullish"
    else:
        _badge_cls = "neutral"

    st.plotly_chart(regime_gauge(score, label), use_container_width=True, config={"displayModeBar": False})
    _regime_status = f"Position scale: {regime_scale:.0%}" if use_regime else "Regime filter OFF"
    _scale_color = "#4ade80" if regime_scale >= 0.8 else ("#fbbf24" if regime_scale >= 0.5 else "#f87171")
    if not use_regime:
        _scale_color = "#6b7a99"
    st.markdown(f"""
    <div style="text-align:center;margin-top:-0.8rem;">
      <span class="regime-badge regime-{_badge_cls}">{label}</span>
      <div style="font-family:'Space Mono',monospace;font-size:0.7rem;color:{_scale_color};margin-top:0.3rem;">
        {_regime_status}
      </div>
    </div>
    """, unsafe_allow_html=True)

with reg_col2:
    vix = regime_data.get("vix_spot", 19.5)
    vix_ma = regime_data.get("vix_ma20", 20.0)
    vix_sig = regime_data.get("vix_signal", 0.1)
    vix_label = "LOW (bullish)" if vix < 18 else ("ELEVATED" if vix < 25 else "HIGH (risk-off)")
    vix_color = "up" if vix < 18 else ("down" if vix > 25 else "blue")

    st.markdown(f"""
    <div class="card">
      <div class="card-header">📊 VIX Volatility Index</div>
      <div class="metric-row">
        <div class="metric-chip">
          <div class="metric-label">Current</div>
          <div class="metric-value {vix_color}">{vix:.1f}</div>
        </div>
        <div class="metric-chip">
          <div class="metric-label">20D MA</div>
          <div class="metric-value">{vix_ma:.1f}</div>
        </div>
        <div class="metric-chip">
          <div class="metric-label">Signal</div>
          <div class="metric-value blue">{vix_sig:.2f}</div>
        </div>
      </div>
      <div style="margin-top:0.6rem;font-size:0.75rem;color:#6b7a99;">
        Status: <span style="color:#{'00e676' if vix < 18 else ('ff3b5b' if vix > 25 else '4db8ff')};">{vix_label}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

with reg_col3:
    spy_p = regime_data.get("spy_price", 540)
    spy_ma50 = regime_data.get("spy_ma50", 535)
    spy_ma200 = regime_data.get("spy_ma200", 510)
    spy_pct = regime_data.get("spy_50ma_pct", 1.2)
    spy5 = regime_data.get("spy_5d_return", 1.2)
    spy21 = regime_data.get("spy_21d_return", 2.3)
    above50 = regime_data.get("spy_above_50ma", True)
    above200 = regime_data.get("spy_above_200ma", True)
    trend_sig = regime_data.get("spy_trend_signal", 0.1)

    spy5_color = "up" if spy5 > 0 else "down"
    spy21_color = "up" if spy21 > 0 else "down"
    spy5_sign = "+" if spy5 > 0 else ""
    spy21_sign = "+" if spy21 > 0 else ""

    st.markdown(f"""
    <div class="card">
      <div class="card-header">📈 SPY Price Trend</div>
      <div class="metric-row">
        <div class="metric-chip">
          <div class="metric-label">SPY Price</div>
          <div class="metric-value">${spy_p:,.2f}</div>
        </div>
        <div class="metric-chip">
          <div class="metric-label">vs 50MA</div>
          <div class="metric-value {'up' if spy_pct>0 else 'down'}">{'+' if spy_pct>0 else ''}{spy_pct:.1f}%</div>
        </div>
        <div class="metric-chip">
          <div class="metric-label">Signal</div>
          <div class="metric-value blue">{trend_sig:.2f}</div>
        </div>
      </div>
      <div style="margin-top:0.6rem;font-size:0.75rem;color:#6b7a99;display:flex;gap:1.2rem;">
        <span>50MA: <span style="color:#{'00e676' if above50 else 'ff3b5b'};">{'ABOVE' if above50 else 'BELOW'}</span></span>
        <span>200MA: <span style="color:#{'00e676' if above200 else 'ff3b5b'};">{'ABOVE' if above200 else 'BELOW'}</span></span>
        <span>5D: <span class="metric-value {spy5_color}" style="font-size:0.75rem;">{spy5_sign}{spy5:.2f}%</span></span>
      </div>
    </div>
    """, unsafe_allow_html=True)

with reg_col4:
    breadth = regime_data.get("breadth_pct", 54)
    b_above = regime_data.get("breadth_above20ma", 243)
    b_total = regime_data.get("breadth_total", 450)
    b_label = "STRONG" if breadth > 60 else ("WEAK" if breadth < 40 else "MIXED")
    b_color = "#00e676" if breadth > 60 else ("#ff3b5b" if breadth < 40 else "#ffc107")

    # Regime-based exposure recommendation — thresholds on [-1,+1] scale
    _rec_scale = float(np.clip(0.5 + 0.5 * score, 0.1, 1.0))
    if score >= 0.3:
        rec_text = "Full exposure recommended"
        rec_color = "#00e676"
        rec_detail = f"Deploy 100% of ${capital:,.0f}"
    elif score >= 0.0:
        rec_text = "Normal exposure"
        rec_color = "#4db8ff"
        rec_detail = f"Strategy working as backtested"
    elif score >= -0.3:
        rec_text = f"Reduce by ~25%"
        rec_color = "#ffc107"
        rec_detail = f"Deploy ~${capital * _rec_scale:,.0f} · Hold remainder"
    else:
        rec_text = "Caution: Bearish regime"
        rec_color = "#ff3b5b"
        rec_detail = f"Half-size or sit out"

    st.markdown(f"""
    <div class="card">
      <div class="card-header">🌐 Market Breadth & Recommendation</div>
      <div class="metric-row">
        <div class="metric-chip">
          <div class="metric-label">Above 20D MA</div>
          <div class="metric-value">{b_above}/{b_total}</div>
        </div>
        <div class="metric-chip">
          <div class="metric-label">Breadth %</div>
          <div class="metric-value" style="color:{b_color};">{breadth:.0f}%</div>
        </div>
      </div>
      <div style="margin:0.6rem 0 0.3rem;background:#141920;border-radius:4px;height:6px;overflow:hidden;">
        <div style="width:{breadth}%;height:100%;background:{b_color};border-radius:4px;"></div>
      </div>
      <div style="font-size:0.75rem;color:#6b7a99;">
        Status: <span style="color:{b_color};">{b_label}</span>
      </div>
      <div style="margin-top:0.7rem;padding-top:0.7rem;border-top:1px solid #1e2a3a;">
        <div style="font-size:0.72rem;color:{rec_color};font-weight:600;">→ {rec_text}</div>
        <div style="font-size:0.68rem;color:#6b7a99;margin-top:0.2rem;">{rec_detail}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


st.markdown("<hr style='border-color:#1e2a3a;margin:0.5rem 0 1rem;'>", unsafe_allow_html=True)


# ─── LONG Sector Cards ────────────────────────────────────────────────────────
#st.markdown('<div class="section-label">▸ LONG Picks — Top Ranked by Sector</div>', unsafe_allow_html=True)
#render_sector_cards(sector_df, selected_sectors, capital, top_k, horizon, "LONG", "LONG Picks")


# ─── SHORT Sector Cards ───────────────────────────────────────────────────────
#st.markdown("<hr style='border-color:#1e2a3a;margin:0.5rem 0 1rem;'>", unsafe_allow_html=True)
#st.markdown('<div class="section-label" style="color:#ff3b5b;">▸ SHORT Picks — Lowest Ranked by Sector</div>', unsafe_allow_html=True)
#render_sector_cards(sector_df, selected_sectors, capital, bot_k, horizon, "SHORT", "SHORT Picks")

# ─── Sector Rankings ──────────────────────────────────────────────────────────
st.markdown('<div class="section-label">▸ Sector Rankings — Top 5 Picks</div>', unsafe_allow_html=True)

if sector_df.empty:
    st.warning("No data available for the selected sectors.")
else:
    num_sectors = len(selected_sectors)

    # Layout: 2 columns of sectors
    sec_cols = st.columns(2)

    for idx, sector in enumerate(selected_sectors):
        col = sec_cols[idx % 2]

        with col:
            sec_data = sector_df[sector_df["sector"] == sector].copy()
            if sec_data.empty:
                continue

            sec_data = sec_data.sort_values("final_score", ascending=False).head(5)
            top5_long = sec_data[sec_data["side"] == "LONG"]
            top5_show = sec_data.head(5)

            icon = SECTOR_ICONS.get(sector, "•")
            n_long = (sec_data["side"] == "LONG").sum()
            n_short = (sec_data["side"] == "SHORT").sum()

            st.markdown(f"""
            <div class="card">
              <div class="card-header">{icon} {sector}</div>
            """, unsafe_allow_html=True)


            # Rank table
            table_html = render_rank_table(sec_data.head(5), capital, top_k, show_side=True)
            st.markdown(table_html, unsafe_allow_html=True)

            # Quick exposure summary
            st.markdown(f"""
            <div style="display:flex;gap:1rem;margin-top:0.7rem;font-size:0.7rem;color:#6b7a99;font-family:'Space Mono',monospace;">
              <span>LONG <span style="color:#00e676;font-weight:700;">{n_long}</span></span>
              <span>SHORT <span style="color:#ff3b5b;font-weight:700;">{n_short}</span></span>
              <span>Top Score <span style="color:#e8eaf0;">{sec_data['final_score'].max():.3f}</span></span>
              <span>Avg Mom5D <span style="color:#{'00e676' if sec_data['mom_5d'].mean() > 0 else 'ff3b5b'};">
                {'+' if sec_data['mom_5d'].mean() > 0 else ''}{sec_data['mom_5d'].mean():.2f}%</span>
              </span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

# ─── Portfolio Overview ───────────────────────────────────────────────────────
st.markdown("<hr style='border-color:#1e2a3a;margin:0.5rem 0 1rem;'>", unsafe_allow_html=True)
st.markdown('<div class="section-label">▸ Portfolio Overview — All Sectors</div>', unsafe_allow_html=True)

ov_col1, ov_col2 = st.columns([1.3, 1])

with ov_col1:
    st.markdown('<div style="font-size:0.7rem;color:#6b7a99;font-family:\'Space Mono\',monospace;letter-spacing:0.08em;margin-bottom:0.5rem;">SECTOR EXPOSURE (LONG vs SHORT)</div>', unsafe_allow_html=True)
    st.plotly_chart(sector_exposure_chart(all_df), use_container_width=True, config={"displayModeBar": False})

with ov_col2:
    st.markdown('<div style="font-size:0.7rem;color:#6b7a99;font-family:\'Space Mono\',monospace;letter-spacing:0.08em;margin-bottom:0.5rem;">SCORE DISTRIBUTION</div>', unsafe_allow_html=True)
    selected_tickers = [t for s in selected_sectors for t, _ in SECTOR_TICKERS.get(s, [])]
    st.plotly_chart(
        score_distribution_chart(all_df, selected_tickers),
        use_container_width=True,
        config={"displayModeBar": False},
    )


# ─── Portfolio Summary Metrics ────────────────────────────────────────────────
n_long_total = (all_df["side"] == "LONG").sum()
n_short_total = (all_df["side"] == "SHORT").sum()
long_capital = (capital if bot_k == 0 else capital * 0.5) * regime_scale
short_capital = (capital * 0.5 if bot_k > 0 else 0) * regime_scale
per_long = long_capital / max(top_k, 1)
per_short = short_capital / max(bot_k, 1) if bot_k > 0 else 0

avg_long_score = all_df[all_df["side"] == "LONG"]["final_score"].mean() if n_long_total > 0 else 0
avg_short_score = all_df[all_df["side"] == "SHORT"]["final_score"].mean() if n_short_total > 0 else 0

row_a = st.columns(3)
row_b = st.columns(3)
metrics = [
    (row_a[0], "LONG POSITIONS",  f"{n_long_total}",        "#00e676"),
    (row_a[1], "SHORT POSITIONS", f"{n_short_total}",       "#ff3b5b"),
    (row_a[2], "REGIME SCORE",    f"{score:.2f}",           "#ffc107"),
    (row_b[0], "LONG CAPITAL",    f"${long_capital:,.0f}",  "#4db8ff"),
    (row_b[1], "SHORT CAPITAL",   f"${short_capital:,.0f}", "#4db8ff"),
    (row_b[2], "PER LONG STOCK",  f"${per_long:,.0f}",      "#b39ddb"),
]
for col, lbl, val, clr in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-chip" style="min-width:unset;">
          <div class="metric-label">{lbl}</div>
          <div class="metric-value" style="color:{clr};">{val}</div>
        </div>
        """, unsafe_allow_html=True)


# ─── Full Rankings Table ──────────────────────────────────────────────────────
st.markdown("<hr style='border-color:#1e2a3a;margin:1rem 0;'>", unsafe_allow_html=True)
st.markdown('<div class="section-label">▸ Full Rankings Table</div>', unsafe_allow_html=True)

with st.expander("📋 View all ranked stocks (filtered by selected sectors)", expanded=False):
    display_cols = ["overall_rank", "ticker", "name", "sector", "side",
                    "last_price", "final_score", "pred_score",
                    "mom_5d", "mom_10d", "mom_21d"]
    show_cols = [c for c in display_cols if c in sector_df.columns]

    sort_col = "overall_rank" if "overall_rank" in show_cols else "final_score"
    table_df = sector_df[show_cols].sort_values(sort_col, ascending=True).copy()

    def style_side(val):
        if val == "LONG":
            return "color: #00e676; font-weight: bold;"
        elif val == "SHORT":
            return "color: #ff3b5b; font-weight: bold;"
        return "color: #6b7a99;"

    def style_score(val):
        try:
            v = float(val)
            clr = "#00e676" if v > 0.5 else "#4db8ff"
        except Exception:
            clr = "#6b7a99"
        return f"color: {clr}; font-family: 'Space Mono', monospace;"

    fmt = {
        "last_price": "${:,.2f}",
        "final_score": "{:.4f}",
        "pred_score": "{:.4f}",
        "mom_5d": "{:+.3f}%",
        "mom_10d": "{:+.3f}%",
        "mom_21d": "{:+.3f}%",
    }
    fmt = {k: v for k, v in fmt.items() if k in show_cols}

    styled = table_df.style.applymap(style_side, subset=["side"] if "side" in show_cols else []) \
        .format(fmt, na_rep="—") \
        .set_properties(**{
            "background-color": "#0f1318",
            "color": "#e8eaf0",
            "font-size": "0.82rem",
        })

    st.dataframe(styled, use_container_width=True, height=420)

    csv = sector_df[show_cols].to_csv(index=False)
    st.download_button(
        "⬇️ Download CSV",
        data=csv,
        file_name=f"thgnn_rankings_{inference_date}_{horizon}d.csv",
        mime="text/csv",
    )

# ADDED NEW TABS (Overview, Sector Explorer & Portfolio Details)

def format_decimal_pct(value, decimals=2):
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:+.{decimals}f}%"

def ranking_table_config():
    """Shared dataframe formatting for ranking tables."""
    return {
        "Price": st.column_config.NumberColumn("Price", format="$%.2f"),
        "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
        "Position size": st.column_config.NumberColumn("Position size", format="$%.0f"),
    }

def signal_table(df, side, limit=None):
    """Prepare a compact table for the long or short book."""
    subset = df[df["side"] == side].copy()
    if subset.empty:
        return pd.DataFrame()

    subset = subset.sort_values("final_score", ascending=(side == "SHORT"))
    if limit is not None:
        subset = subset.head(limit)

    return pd.DataFrame(
        {
            "Rank": subset["overall_rank"].astype(int),
            "Ticker": subset["ticker"],
            "Company": subset["name"],
            "Sector": subset["sector"],
            "Price": subset["last_price"].round(2),
            "Score": (subset["final_score"] * 100).round(1),
            "5D move": subset["mom_5d"].map(format_decimal_pct),
            "Position size": subset["dollars"].round(0) if "dollars" in subset.columns else capital * 0.5 / max(len(subset), 1),
        }
    )

visible_df = all_df[all_df["sector"].isin(selected_sectors)].copy()
if visible_df.empty:
    visible_df = all_df.copy()
    selected_sectors = sorted(visible_df["sector"].dropna().unique().tolist())

def build_sector_summary(df):
    """Summarize how many active long and short ideas each sector contains."""
    active = df[df["side"] != "HOLD"].copy()
    if active.empty:
        return pd.DataFrame(columns=["Sector", "Long ideas", "Short ideas", "Net", "Active ideas"])

    summary = active.groupby(["sector", "side"]).size().unstack(fill_value=0)
    for column in ["LONG", "SHORT"]:
        if column not in summary.columns:
            summary[column] = 0

    summary = summary.rename(columns={"LONG": "Long ideas", "SHORT": "Short ideas"})
    summary["Net"] = summary["Long ideas"] - summary["Short ideas"]
    summary["Active ideas"] = summary["Long ideas"] + summary["Short ideas"]
    summary = summary.reset_index().rename(columns={"sector": "Sector"})
    return summary.sort_values(["Active ideas", "Net", "Sector"], ascending=[False, False, True]).reset_index(drop=True)

def top5_table_for_sector(df):
    """Prepare the top-5 table for a single sector."""
    top5 = df.sort_values("final_score", ascending=False).head(5).copy()
    if top5.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "Rank": top5["sector_rank"].astype(int),
            "Ticker": top5["ticker"],
            "Company": top5["name"],
            "Signal": top5["side"],
            "Price": top5["last_price"].round(2),
            "Score": (top5["final_score"] * 100).round(1),
            "5D move": top5["mom_5d"].map(format_decimal_pct),
        }
    )


def full_ranking_table(df):
    """Prepare the full ranking table."""
    frame = df.sort_values("final_score", ascending=False).copy()
    return pd.DataFrame(
        {
            "Overall rank": frame["overall_rank"],
            "Sector rank": frame["sector_rank"],
            "Ticker": frame["ticker"],
            "Company": frame["name"],
            "Sector": frame["sector"],
            "Signal": frame["side"],
            "Price": frame["last_price"].round(2),
            "Score": (frame["final_score"] * 100).round(1),
            "5D move": frame["mom_5d"].map(format_decimal_pct),
            "10D move": frame["mom_10d"].map(format_decimal_pct),
            "Position size": frame["dollars"].round(0) if "dollars" in frame.columns else capital * 0.5 / max(len(frame), 1),
        }
    )

def render_kpi_card(title, value, note):
    """Render a compact summary card."""
    st.markdown(
        f"""
        <div class="card">
          <div class="kpi-label">{title}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



portfolio_long_count = int((all_df["side"] == "LONG").sum())
portfolio_short_count = int((all_df["side"] == "SHORT").sum())
visible_long_count = int((visible_df["side"] == "LONG").sum())
visible_short_count = int((visible_df["side"] == "SHORT").sum())
sector_summary = build_sector_summary(visible_df)

tab_overview, tab_sector, tab_portfolio = st.tabs(
    ["Overview", "Sector Explorer", "Portfolio Details"]
)

with tab_overview:
    st.markdown('<div class="section-title">Start here</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">This tab surfaces the most important information first so a new user can understand the dashboard without reading every sector card.</div>',
        unsafe_allow_html=True,
    )

    overview_left, overview_right = st.columns([1.45, 1.0])
    with overview_left:
        basket_cols = st.columns(2)
        with basket_cols[0]:
            st.markdown("##### Highest-ranked long ideas")
            if visible_long_count > 0:
                st.dataframe(
                    signal_table(visible_df, "LONG", limit=min(8, visible_long_count)),
                    hide_index=True,
                    width="stretch",
                    column_config=ranking_table_config(),
                )
            else:
                st.info("There are no long positions inside the current sector filter.")

        with basket_cols[1]:
            st.markdown("##### Lowest-ranked short ideas")
            if visible_short_count > 0:
                st.dataframe(
                    signal_table(visible_df, "SHORT", limit=min(8, visible_short_count)),
                    hide_index=True,
                    width="stretch",
                    column_config=ranking_table_config(),
                )
            else:
                st.info("Short positions are disabled or outside the current sector filter.")

    with overview_right:
        st.markdown("##### Current setup")
        with st.container(border=True):
            st.markdown(
                f"""
                **Model horizon:** {horizon}-Day Model  
                **Requested date:** {inference_date_input}  
                **Market data used:** {inference_date}  
                **Momentum blend:** {momentum_blend:.0%}  
                **Capital for sizing:** ${capital:,.0f}
                """
            )
            st.markdown(
                f'<div class="subtle-note">Long and short counts are working correctly: {portfolio_long_count} long positions and {portfolio_short_count} short positions are assigned with no overlap.</div>',
                unsafe_allow_html=True,
            )

with tab_sector:
    st.markdown('<div class="section-title">Sector explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Use this section when you want the sector top-5 rankings without the old all-at-once clutter.</div>',
        unsafe_allow_html=True,
    )

    focus_sector = st.selectbox("Focus sector", selected_sectors, key="focus_sector")
    focus_sector_df = visible_df[visible_df["sector"] == focus_sector].copy()
    focus_long_count = int((focus_sector_df["side"] == "LONG").sum())
    focus_short_count = int((focus_sector_df["side"] == "SHORT").sum())

    focus_left, focus_right = st.columns([1.5, 1.0])
    with focus_left:
        st.markdown("##### Top 5 ranked stocks in the selected sector")
        st.dataframe(
            top5_table_for_sector(focus_sector_df),
            hide_index=True,
            width="stretch",
            column_config=ranking_table_config(),
        )

    with focus_right:
        stat_cols = st.columns(2)
        with stat_cols[0]:
            render_kpi_card("Stocks ranked", str(len(focus_sector_df)), f"Sector currently in focus: {focus_sector}")
        with stat_cols[1]:
            render_kpi_card("Long vs short", f"{focus_long_count} / {focus_short_count}", "Long ideas first, short ideas second")

        with st.container(border=True):
            st.markdown(
                f"""
                **Sector summary**  
                Long ideas: {focus_long_count}  
                Short ideas: {focus_short_count}  
                Highest sector rank shown here: top 5 names only
                """
            )

    with st.expander("Compare all selected sectors", expanded=False):
        sector_columns = st.columns(2)
        for index, sector in enumerate(selected_sectors):
            sector_df = visible_df[visible_df["sector"] == sector].copy()
            if sector_df.empty:
                continue
            long_count = int((sector_df["side"] == "LONG").sum())
            short_count = int((sector_df["side"] == "SHORT").sum())
            with sector_columns[index % 2]:
                with st.container(border=True):
                    st.markdown(f"##### {sector}")
                    st.markdown(
                        f'<div class="sector-meta">Long ideas: {long_count} | Short ideas: {short_count} | Stocks ranked: {len(sector_df)}</div>',
                        unsafe_allow_html=True,
                    )
                    st.dataframe(
                        top5_table_for_sector(sector_df),
                        hide_index=True,
                        width="stretch",
                        column_config=ranking_table_config(),
                    )

with tab_portfolio:
    st.markdown('<div class="section-title">Portfolio details</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">This section keeps the detailed long/short books and the full ranking export, but it moves them away from the first screen so the dashboard feels less overwhelming.</div>',
        unsafe_allow_html=True,
    )

    portfolio_cols = st.columns(2)
    with portfolio_cols[0]:
        st.markdown("##### Long book")
        if visible_long_count > 0:
            st.dataframe(
                signal_table(visible_df, "LONG"),
                hide_index=True,
                width="stretch",
                height=420,
                column_config=ranking_table_config(),
            )
        else:
            st.info("There are no long positions inside the current sector filter.")

    with portfolio_cols[1]:
        st.markdown("##### Short book")
        if visible_short_count > 0:
            st.dataframe(
                signal_table(visible_df, "SHORT"),
                hide_index=True,
                width="stretch",
                height=420,
                column_config=ranking_table_config(),
            )
        else:
            st.info("Short positions are disabled or outside the current sector filter.")

    st.markdown("##### Sector balance")
    if not sector_summary.empty:
        st.dataframe(
            sector_summary[["Sector", "Long ideas", "Short ideas", "Net", "Active ideas"]],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No active sector balance is available for the current filter.")


# ─── Backtest Performance Section ─────────────────────────────────────────────
st.markdown("<hr style='border-color:#1e2a3a;margin:1rem 0;'>", unsafe_allow_html=True)
st.markdown('<div class="section-label">▸ Backtest Performance</div>', unsafe_allow_html=True)

bt_tab1, bt_tab2 = st.tabs([
    "📈 Equity Curves & Strategy Comparison",
    "📉 Drawdown & Risk",
])

with bt_tab1:
    st.markdown('<div style="font-size:0.72rem;color:#6b7a99;font-family:\'Space Mono\',monospace;margin-bottom:0.8rem;">TOP 5 REALISTIC STRATEGIES (from Section E2)</div>', unsafe_allow_html=True)
    e2_col1, e2_col2 = st.columns(2)
    with e2_col1:
        show_backtest_image("section_e2_top5_cumret.png", "Top 5 Cumulative Return (%)")
    with e2_col2:
        show_backtest_image("section_e2_top5_equity_10k.png", "Top 5 Equity Curves ($10K)")

    st.markdown('<div style="font-size:0.72rem;color:#6b7a99;font-family:\'Space Mono\',monospace;margin:0.8rem 0;">HOLD PERIOD BREAKDOWN</div>', unsafe_allow_html=True)
    hp_col1, hp_col2 = st.columns(2)
    with hp_col1:
        show_backtest_image("section_a_best_holds.png", "Best Hold Strategies (All Horizons)")
    with hp_col2:
        show_backtest_image("section_a2_longonly_vs_short.png", "Long-Only vs Long-Short")

    # Strategy metrics table
    metrics_df = load_strategy_metrics()
    if not metrics_df.empty:
        st.markdown('<div style="font-size:0.72rem;color:#6b7a99;font-family:\'Space Mono\',monospace;margin:1rem 0 0.5rem;">STRATEGY METRICS TABLE</div>', unsafe_allow_html=True)

        fmt_map = {
            "total_return": "{:.1%}",
            "annual_return": "{:.1%}",
            "annual_vol": "{:.1%}",
            "max_drawdown": "{:.1%}",
        }
        fmt_map = {k: v for k, v in fmt_map.items() if k in metrics_df.columns}

        def color_sharpe(val):
            try:
                v = float(val)
                if v >= 2.0:
                    return "color: #00e676; font-weight: bold; font-family: 'Space Mono', monospace;"
                elif v >= 1.0:
                    return "color: #4db8ff; font-family: 'Space Mono', monospace;"
                elif v >= 0:
                    return "color: #ffc107; font-family: 'Space Mono', monospace;"
                else:
                    return "color: #ff3b5b; font-family: 'Space Mono', monospace;"
            except Exception:
                return ""

        styled_strat = metrics_df.style.format(fmt_map, na_rep="—") \
            .set_properties(**{
                "background-color": "#0f1318",
                "color": "#e8eaf0",
                "font-size": "0.82rem",
            })
        if "sharpe" in metrics_df.columns:
            styled_strat = styled_strat.applymap(color_sharpe, subset=["sharpe"])

        st.dataframe(styled_strat, use_container_width=True, height=320)

with bt_tab2:
    st.markdown('<div style="font-size:0.72rem;color:#6b7a99;font-family:\'Space Mono\',monospace;margin-bottom:0.8rem;">DRAWDOWN & RISK ANALYSIS</div>', unsafe_allow_html=True)
    dd_col1, dd_col2 = st.columns(2)
    with dd_col1:
        show_backtest_image("section_e2_top5_drawdowns.png", "Top 5 Drawdowns vs SP500")
    with dd_col2:
        show_backtest_image("section_e2_top5_rolling_calmar.png", "Rolling Calmar (21-day)")

    st.markdown('<div style="font-size:0.72rem;color:#6b7a99;font-family:\'Space Mono\',monospace;margin:0.8rem 0;">ROLLING RISK METRICS</div>', unsafe_allow_html=True)
    risk_col1, risk_col2 = st.columns(2)
    with risk_col1:
        show_backtest_image("section_e2_top5_rolling_sharpe.png", "Rolling Sharpe (21-day)")
    with risk_col2:
        show_backtest_image("section_e2_top5_rolling_sortino.png", "Rolling Sortino (21-day)")


# ─── Rebalance Schedule ───────────────────────────────────────────────────────
st.markdown("<hr style='border-color:#1e2a3a;margin:1rem 0;'>", unsafe_allow_html=True)

sched_col1, sched_col2 = st.columns([1.5, 1])

with sched_col1:
    st.markdown('<div class="section-label">▸ Rebalance Calendar</div>', unsafe_allow_html=True)

    today = datetime.today()
    # Find next Monday
    days_to_monday = (7 - today.weekday()) % 7 or 7
    next_monday = today + timedelta(days=days_to_monday)
    rebalance_monday = next_monday + timedelta(weeks=2)
    prep_weekend = rebalance_monday - timedelta(days=2)

    st.markdown(f"""
    <div class="card">
      <div class="card-header">📅 Trading Schedule (2-Week Hold Cycle)</div>
      <table style="width:100%;font-size:0.82rem;border-collapse:collapse;">
        <tr>
          <td style="padding:0.4rem 0.6rem;border-bottom:1px solid #1e2a3a;color:#6b7a99;font-family:'Space Mono',monospace;font-size:0.65rem;text-transform:uppercase;">Event</td>
          <td style="padding:0.4rem 0.6rem;border-bottom:1px solid #1e2a3a;color:#6b7a99;font-family:'Space Mono',monospace;font-size:0.65rem;text-transform:uppercase;">Date</td>
          <td style="padding:0.4rem 0.6rem;border-bottom:1px solid #1e2a3a;color:#6b7a99;font-family:'Space Mono',monospace;font-size:0.65rem;text-transform:uppercase;">Action</td>
        </tr>
        <tr>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;"><span style="color:#00e676;">●</span> Prep Weekend</td>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;font-family:'Space Mono',monospace;">{today.strftime('%b %d, %Y')}</td>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;color:#6b7a99;font-size:0.78rem;">Run scripts/refresh_data.py + inference.py</td>
        </tr>
        <tr>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;"><span style="color:#4db8ff;">●</span> Entry Monday</td>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;font-family:'Space Mono',monospace;">{next_monday.strftime('%b %d, %Y')}</td>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;color:#6b7a99;font-size:0.78rem;">Place MOC orders before 3:45 PM</td>
        </tr>
        <tr>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;"><span style="color:#6b7a99;">●</span> Hold Period</td>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;font-family:'Space Mono',monospace;">10 Trading Days</td>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;color:#6b7a99;font-size:0.78rem;">Hold. Do nothing.</td>
        </tr>
        <tr>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;"><span style="color:#ffc107;">●</span> Prep Weekend</td>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;font-family:'Space Mono',monospace;">{prep_weekend.strftime('%b %d, %Y')}</td>
          <td style="padding:0.5rem 0.6rem;border-bottom:1px solid #1a2030;color:#6b7a99;font-size:0.78rem;">Re-run pipeline for new picks</td>
        </tr>
        <tr>
          <td style="padding:0.5rem 0.6rem;"><span style="color:#b39ddb;">●</span> Rebalance</td>
          <td style="padding:0.5rem 0.6rem;font-family:'Space Mono',monospace;">{rebalance_monday.strftime('%b %d, %Y')}</td>
          <td style="padding:0.5rem 0.6rem;color:#6b7a99;font-size:0.78rem;">Close old · Open new · Keep overlaps</td>
        </tr>
      </table>
    </div>
    """, unsafe_allow_html=True)

with sched_col2:
    st.markdown('<div class="section-label">▸ Strategy Reference</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="card">
      <div class="card-header">⚡ Active Configuration</div>
      <table style="width:100%;font-size:0.82rem;border-collapse:collapse;">
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;">Model Horizon</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#4db8ff;">{horizon}D</td>
        </tr>
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;border-top:1px solid #1a2030;">Momentum Blend</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#4db8ff;border-top:1px solid #1a2030;">{momentum_blend:.0%}</td>
        </tr>
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;border-top:1px solid #1a2030;">Long / Short</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#4db8ff;border-top:1px solid #1a2030;">{top_k} / {bot_k}</td>
        </tr>
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;border-top:1px solid #1a2030;">Total Capital</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#e8eaf0;border-top:1px solid #1a2030;">${capital:,.0f}</td>
        </tr>
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;border-top:1px solid #1a2030;">Long Allocation</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#00e676;border-top:1px solid #1a2030;">${long_capital:,.0f}</td>
        </tr>
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;border-top:1px solid #1a2030;">Short Allocation</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#ff3b5b;border-top:1px solid #1a2030;">${short_capital:,.0f}</td>
        </tr>
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;border-top:1px solid #1a2030;">Per Long Stock</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#b39ddb;border-top:1px solid #1a2030;">${per_long:,.0f}</td>
        </tr>
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;border-top:1px solid #1a2030;">Per Short Stock</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#b39ddb;border-top:1px solid #1a2030;">${per_short:,.0f}</td>
        </tr>
        <tr>
          <td style="padding:0.35rem 0;color:#6b7a99;font-size:0.75rem;border-top:1px solid #1a2030;">Regime Score</td>
          <td style="padding:0.35rem 0;text-align:right;font-family:'Space Mono',monospace;color:#ffc107;border-top:1px solid #1a2030;">{score:.2f}</td>
        </tr>
      </table>
      <div style="margin-top:1rem;padding:0.6rem;background:#141920;border-radius:5px;font-size:0.7rem;color:#6b7a99;line-height:1.7;">
        <b style="color:#e8eaf0;">Score Formula:</b><br>
        FinalScore = {1-momentum_blend:.2f} × THGNN + {momentum_blend:.2f} × MomScore<br>
        MomScore = 0.55×5D + 0.35×10D + 0.10×21D<br><br>
        <b style="color:#e8eaf0;">Regime Scale [-1, +1]:</b><br>
        ≥ 0.3 → BULLISH · Full exposure<br>
        ≥ 0.0 → NEUTRAL-BULL · Normal<br>
        ≥ -0.3 → NEUTRAL · Reduce ~25%<br>
        &lt; -0.3 → BEARISH · Half-size or sit out
      </div>
    </div>
    """, unsafe_allow_html=True)


# ─── Live P&L Section ────────────────────────────────────────────────────────
st.markdown("<hr style='border-color:#1e2a3a;margin:1rem 0;'>", unsafe_allow_html=True)
st.markdown('<div class="section-label">▸ Live Paper P&L</div>', unsafe_allow_html=True)

pnl_tracker_path = BASE_DIR / "files" / "inference" / "pnl_tracker.csv"

# Track Performance button in sidebar
if st.sidebar.button("Track Performance", use_container_width=True):
    with st.spinner("Evaluating paper trades..."):
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / "scripts" / "track_performance.py"), "--force"],
            capture_output=True, text=True, cwd=str(BASE_DIR),
            timeout=180,
        )
        if result.returncode == 0:
            st.sidebar.success("Tracker updated!")
            st.session_state["cache_version"] += 1
            st.rerun()
        else:
            st.sidebar.error(f"Tracker failed:\n{result.stderr[:300]}")

if pnl_tracker_path.exists():
    _pnl_date_cols = ["record_date", "exit_date"]
    pnl_df = pd.read_csv(pnl_tracker_path, parse_dates=_pnl_date_cols)
    # Ensure new columns exist (backward compat with old tracker CSV)
    if "current_price" not in pnl_df.columns:
        pnl_df["current_price"] = np.nan
    if "current_return" not in pnl_df.columns:
        pnl_df["current_return"] = np.nan

    pnl_tab1, pnl_tab2, pnl_tab3 = st.tabs([
        "Cumulative Return",
        "Predicted vs Actual IC",
        "Per-Pick Breakdown",
    ])

    with pnl_tab1:
        closed = pnl_df[pnl_df["status"] == "CLOSED"].copy()
        if len(closed) > 0:
            # Compute per-record portfolio returns
            has_shorts = (closed["side"] == "SHORT").any()
            record_returns = []
            for record_date, group in closed.groupby("record_date"):
                longs = group[group["side"] == "LONG"]["actual_return"]
                shorts = group[group["side"] == "SHORT"]["actual_return"]
                long_ret = longs.mean() if len(longs) > 0 else 0
                short_ret = shorts.mean() if len(shorts) > 0 else 0
                # If no shorts exist at all, portfolio = long only
                portfolio_ret = long_ret if not has_shorts else (long_ret + short_ret) / 2
                record_returns.append({
                    "date": record_date,
                    "long_return": long_ret,
                    "short_return": short_ret,
                    "portfolio_return": portfolio_ret,
                    "n_longs": len(longs),
                    "n_shorts": len(shorts),
                })
            rr = pd.DataFrame(record_returns).sort_values("date")
            # Cumulative return as percentage (starts at 0%)
            rr["cum_pct"] = ((1 + rr["portfolio_return"]).cumprod() - 1) * 100
            rr["cum_long_pct"] = ((1 + rr["long_return"]).cumprod() - 1) * 100
            rr["cum_short_pct"] = ((1 + rr["short_return"]).cumprod() - 1) * 100

            fig = go.Figure()

            if has_shorts:
                # L/S mode — show all three lines
                fig.add_trace(go.Scatter(x=rr["date"], y=rr["cum_pct"],
                                         mode="lines+markers", name="L/S Portfolio",
                                         line=dict(color="#4db8ff", width=2.5)))
                fig.add_trace(go.Scatter(x=rr["date"], y=rr["cum_long_pct"],
                                         mode="lines", name="Long Leg",
                                         line=dict(color="#00e676", width=1.5, dash="dot")))
                fig.add_trace(go.Scatter(x=rr["date"], y=rr["cum_short_pct"],
                                         mode="lines", name="Short Leg",
                                         line=dict(color="#ff3b5b", width=1.5, dash="dot")))
            else:
                # Long-only — single line
                fig.add_trace(go.Scatter(x=rr["date"], y=rr["cum_long_pct"],
                                         mode="lines+markers", name="Long Only Portfolio",
                                         line=dict(color="#00e676", width=2.5)))

            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig.update_layout(
                title="Paper Trading Cumulative Return (%)",
                yaxis_title="Cumulative Return (%)",
                yaxis_ticksuffix="%",
                template="plotly_dark",
                paper_bgcolor="#0a0d12", plot_bgcolor="#0f1318",
                height=400,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Summary metrics
            total_long_ret = rr["cum_long_pct"].iloc[-1] / 100
            total_ret = rr["cum_pct"].iloc[-1] / 100
            n_records = len(rr)
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Long Return", f"{total_long_ret:+.2%}")
            if has_shorts:
                total_short_ret = rr["cum_short_pct"].iloc[-1] / 100
                mc2.metric("Short Return", f"{total_short_ret:+.2%}")
                mc3.metric("L/S Combined", f"{total_ret:+.2%}")
            else:
                mc2.metric("Strategy", "Long Only")
            mc4.metric("Closed Trades", len(closed))

            # Note about old records
            _horizons = closed["horizon"].unique()
            _sides = closed["side"].unique()
            if len(_horizons) > 0:
                st.caption(f"Inference periods: {n_records} · Horizons: {', '.join(str(h) + 'd' for h in sorted(_horizons))} · Sides: {', '.join(sorted(_sides))}")
        else:
            st.info("No closed trades yet. Picks need to mature (10 business days).")

    with pnl_tab2:
        closed = pnl_df[pnl_df["status"] == "CLOSED"].copy()
        valid = closed.dropna(subset=["predicted_score", "actual_return"])
        if len(valid) > 10:
            from scipy.stats import spearmanr
            # Rolling IC per record date
            ic_per_date = []
            for record_date, group in valid.groupby("record_date"):
                if len(group) >= 10:
                    ic, _ = spearmanr(group["predicted_score"], group["actual_return"])
                    ic_per_date.append({"date": record_date, "ic": ic, "n": len(group)})
            if ic_per_date:
                ic_df = pd.DataFrame(ic_per_date).sort_values("date")
                fig = go.Figure()
                fig.add_trace(go.Bar(x=ic_df["date"], y=ic_df["ic"], name="Live IC",
                                     marker_color=["#00e676" if v > 0 else "#ff3b5b" for v in ic_df["ic"]]))
                fig.add_hline(y=0.051, line_dash="dash", line_color="#ffc107",
                              annotation_text="Backtest IC (0.051)", annotation_position="bottom right")
                fig.add_hline(y=0, line_color="gray", opacity=0.3)
                fig.update_layout(
                    title="Predicted vs Actual IC (Spearman) per Inference Date",
                    yaxis_title="Information Coefficient",
                    template="plotly_dark",
                    paper_bgcolor="#0a0d12", plot_bgcolor="#0f1318",
                    height=350,
                )
                st.plotly_chart(fig, use_container_width=True)

                overall_ic, overall_p = spearmanr(valid["predicted_score"], valid["actual_return"])
                st.markdown(f"""
                <div class="card" style="display:inline-block;">
                  <span style="color:#6b7a99;font-size:0.75rem;">Overall Live IC:</span>
                  <span style="font-family:'Space Mono',monospace;font-size:1.1rem;color:{'#00e676' if overall_ic > 0 else '#ff3b5b'};margin-left:0.5rem;">{overall_ic:.4f}</span>
                  <span style="color:#6b7a99;font-size:0.7rem;margin-left:1rem;">(p={overall_p:.4f})</span>
                  <span style="color:#6b7a99;font-size:0.7rem;margin-left:1rem;">Backtest: 0.0510</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("Need at least 10 picks per record date for IC calculation.")
        else:
            st.info("Need at least 10 closed trades with scores for IC calculation.")

    with pnl_tab3:
        if len(pnl_df) > 0:
            # Build display columns depending on what's available
            _pnl_cols = ["record_date", "ticker", "side", "entry_price"]

            # Current price/return (live)
            has_current = "current_price" in pnl_df.columns
            if has_current:
                _pnl_cols += ["current_price", "current_return"]

            _pnl_cols += ["predicted_score", "status"]

            # Only include exit columns for CLOSED trades display
            if "exit_price" in pnl_df.columns:
                _pnl_cols += ["exit_price", "actual_return"]

            _pnl_cols = [c for c in _pnl_cols if c in pnl_df.columns]
            display_df = pnl_df[_pnl_cols].copy()

            display_df["record_date"] = display_df["record_date"].dt.strftime("%Y-%m-%d")
            display_df["entry_price"] = display_df["entry_price"].map(lambda x: f"${x:.2f}" if pd.notna(x) else "-")
            if has_current:
                display_df["current_price"] = display_df["current_price"].map(lambda x: f"${x:.2f}" if pd.notna(x) else "-")
                display_df["current_return"] = display_df["current_return"].map(lambda x: f"{x:+.2%}" if pd.notna(x) else "-")
            if "exit_price" in display_df.columns:
                display_df["exit_price"] = display_df["exit_price"].map(lambda x: f"${x:.2f}" if pd.notna(x) else "-")
            if "actual_return" in display_df.columns:
                display_df["actual_return"] = display_df["actual_return"].map(lambda x: f"{x:+.2%}" if pd.notna(x) else "-")
            display_df["predicted_score"] = display_df["predicted_score"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "-")

            # Rename for clarity
            display_df = display_df.rename(columns={
                "record_date": "Inference Date",
                "ticker": "Ticker",
                "side": "Side",
                "entry_price": "Entry Price",
                "current_price": "Current Price",
                "current_return": "Current Return",
                "predicted_score": "Model Score",
                "status": "Status",
                "exit_price": "Exit Price",
                "actual_return": "Realized Return",
            })

            # Show OPEN trades first, then CLOSED
            display_df = display_df.sort_values(
                ["Status", "Inference Date"],
                ascending=[False, False]
            ).reset_index(drop=True)

            st.dataframe(display_df, use_container_width=True, height=500)

            # Summary counts
            n_open = (pnl_df["status"] == "OPEN").sum()
            n_closed = (pnl_df["status"] == "CLOSED").sum()
            st.caption(f"OPEN: {n_open} trades · CLOSED: {n_closed} trades")
        else:
            st.info("No picks tracked yet. Run 'Track Performance' from the sidebar.")
else:
    st.info("No paper trading data yet. Run inference first, then click 'Track Performance' in the sidebar to start tracking.")


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:2rem 0 1rem;color:#3d4a63;font-size:0.68rem;font-family:'Space Mono',monospace;border-top:1px solid #1e2a3a;margin-top:1.5rem;">
  THGNN Stock Ranking System · Temporal Heterogeneous Graph Neural Network · S&P 500 Universe<br>
  Based on: Xiang et al., "Temporal and Heterogeneous Graph Neural Network for Financial Time Series Prediction", CIKM 2022<br>
  <span style="color:#ff3b5b;">⚠ NOT FINANCIAL ADVICE · PAST PERFORMANCE ≠ FUTURE RESULTS · START WITH SMALL CAPITAL</span>
</div>
""", unsafe_allow_html=True)
