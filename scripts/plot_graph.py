"""
Generate a high-quality stock correlation graph visualization.
Shows Top-K=20 positive & negative edges for S&P 500 stocks, colored by GICS sector.
"""

import numpy as np
import pandas as pd
import json
from scipy import sparse
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

# ── Paths ──
ROOT = Path(__file__).resolve().parent.parent
GRAPH_DIR = ROOT / "data" / "graph"
UNIVERSE_PATH = ROOT / "data" / "universe" / "sp500_constituents.parquet"
TICKER_INDEX_PATH = GRAPH_DIR / "ticker_index.json"
CORR_DIR = GRAPH_DIR / "daily_correlations"
OUTPUT_DIR = ROOT / "data" / "graph"

# ── Pick a recent date ──
# Use the latest available correlation file
corr_files = sorted([f for f in CORR_DIR.glob("*.npz") if "_neg" not in f.name])
latest_date = corr_files[-1].stem
print(f"Using date: {latest_date}")

# ── Load data ──
with open(TICKER_INDEX_PATH) as f:
    ticker_to_idx = json.load(f)
idx_to_ticker = {v: k for k, v in ticker_to_idx.items()}

pos_mat = sparse.load_npz(CORR_DIR / f"{latest_date}.npz")
neg_mat = sparse.load_npz(CORR_DIR / f"{latest_date}_neg.npz")

sp500 = pd.read_parquet(UNIVERSE_PATH)
ticker_to_sector = dict(zip(sp500["Symbol"], sp500["GICS_Sector"]))

print(f"Positive edges: {pos_mat.nnz:,}")
print(f"Negative edges: {neg_mat.nnz:,}")
print(f"Nodes: {pos_mat.shape[0]}")

# ── Sector colors (11 GICS sectors) ──
SECTOR_COLORS = {
    "Information Technology": "#4285F4",
    "Health Care":            "#EA4335",
    "Financials":             "#34A853",
    "Consumer Discretionary": "#FF6D01",
    "Communication Services": "#AB47BC",
    "Industrials":            "#F4B400",
    "Consumer Staples":       "#00ACC1",
    "Energy":                 "#E53935",
    "Utilities":              "#26A69A",
    "Real Estate":            "#78909C",
    "Materials":              "#8D6E63",
    "Unknown":                "#9E9E9E",
}

# ── Filter to S&P 500 tickers only ──
sp500_tickers = set(sp500["Symbol"])
sp500_indices = []
for idx in range(pos_mat.shape[0]):
    ticker = idx_to_ticker.get(idx, "")
    if ticker in sp500_tickers:
        sp500_indices.append(idx)

print(f"S&P 500 tickers in graph: {len(sp500_indices)}")

# ── Build NetworkX graph (positive edges only for layout) ──
G = nx.Graph()

# Add nodes
for idx in sp500_indices:
    ticker = idx_to_ticker[idx]
    sector = ticker_to_sector.get(ticker, "Unknown")
    G.add_node(ticker, sector=sector, idx=idx)

# Convert to COO for easier iteration
pos_coo = pos_mat.tocoo()
neg_coo = neg_mat.tocoo()

# Add positive edges (only between S&P 500 stocks)
sp500_idx_set = set(sp500_indices)
pos_edges = []
for r, c, w in zip(pos_coo.row, pos_coo.col, pos_coo.data):
    if r < c and r in sp500_idx_set and c in sp500_idx_set:  # upper triangle only
        t1 = idx_to_ticker[r]
        t2 = idx_to_ticker[c]
        pos_edges.append((t1, t2, float(w)))
        G.add_edge(t1, t2, weight=float(w), edge_type="positive")

neg_edges = []
for r, c, w in zip(neg_coo.row, neg_coo.col, neg_coo.data):
    if r < c and r in sp500_idx_set and c in sp500_idx_set:
        t1 = idx_to_ticker[r]
        t2 = idx_to_ticker[c]
        neg_edges.append((t1, t2, float(w)))

print(f"Positive edges (S&P 500): {len(pos_edges):,}")
print(f"Negative edges (S&P 500): {len(neg_edges):,}")

# ═══════════════════════════════════════════════════════════
# FIGURE 1: Full S&P 500 Graph — Positive Edges
# ═══════════════════════════════════════════════════════════
print("\nGenerating full graph visualization...")

# Remove low-degree outliers that get flung to edges
min_degree = 3
low_deg = [n for n, d in dict(G.degree()).items() if d < min_degree]
G_plot = G.copy()
G_plot.remove_nodes_from(low_deg)
print(f"Removed {len(low_deg)} low-degree nodes (degree < {min_degree}), {len(G_plot.nodes())} remain")

fig, ax = plt.subplots(1, 1, figsize=(30, 30), facecolor="white")

# Force-directed layout
pos = nx.spring_layout(G_plot, k=0.28, iterations=200, seed=42, weight="weight")

# Get node colors
node_colors = [SECTOR_COLORS.get(G_plot.nodes[n]["sector"], "#9E9E9E") for n in G_plot.nodes()]

# Draw edges — weight-proportional width
edge_weights = [G_plot[u][v]["weight"] for u, v in G_plot.edges()]
max_w = max(edge_weights) if edge_weights else 1
edge_widths = [0.3 + 2.0 * (w / max_w) for w in edge_weights]

nx.draw_networkx_edges(G_plot, pos, ax=ax, alpha=0.2, width=edge_widths, edge_color="#AAAAAA")

# Draw nodes
degrees = dict(G_plot.degree())
max_deg = max(degrees.values())
node_sizes = [120 + 400 * (degrees[n] / max_deg) for n in G_plot.nodes()]

nx.draw_networkx_nodes(G_plot, pos, ax=ax,
    node_color=node_colors, node_size=node_sizes,
    edgecolors="white", linewidths=1.0, alpha=0.95)

# Draw ALL labels
nx.draw_networkx_labels(G_plot, pos, ax=ax, font_size=6, font_weight="bold", font_color="#222222")

# Legend — big and readable
legend_patches = [mpatches.Patch(color=c, label=s) for s, c in SECTOR_COLORS.items() if s != "Unknown"]
leg = ax.legend(handles=legend_patches, loc="upper left", fontsize=21, framealpha=0.95,
          title="GICS Sector", title_fontsize=18, ncol=2,
          borderpad=1.0, labelspacing=0.7, handlelength=2.5, handleheight=1.5)
leg.get_title().set_fontweight("bold")

ax.set_title(f"S&P 500 Stock Correlation Graph -- {latest_date}\n"
             f"Top-K=20 Positive Edges | {len(G_plot.nodes())} stocks, {G_plot.number_of_edges():,} edges | 252-day Pearson",
             fontsize=26, fontweight="bold", pad=25)
ax.axis("off")

plt.tight_layout()
out1 = OUTPUT_DIR / "sp500_full_graph.png"
fig.savefig(out1, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved: {out1}")
plt.close()


# ═══════════════════════════════════════════════════════════
# FIGURE 2: Single Stock Ego Graph (e.g. AAPL top-20 neighbors)
# ═══════════════════════════════════════════════════════════
FOCUS_STOCK = "AAPL"
print(f"\nGenerating ego graph for {FOCUS_STOCK}...")

fig2, axes = plt.subplots(1, 2, figsize=(28, 14), facecolor="white")

for ax_idx, (title, edge_list, cmap_name, edge_color) in enumerate([
    ("Positive Edges (Co-movement)", pos_edges, "Oranges", "#E65100"),
    ("Negative Edges (Hedging)", neg_edges, "Blues", "#1565C0"),
]):
    ax = axes[ax_idx]

    # Find edges connected to focus stock
    focus_edges = [(t1, t2, w) for t1, t2, w in edge_list if t1 == FOCUS_STOCK or t2 == FOCUS_STOCK]
    focus_edges.sort(key=lambda x: abs(x[2]), reverse=True)
    top_edges = focus_edges[:20]  # Top-20

    if not top_edges:
        ax.text(0.5, 0.5, f"No edges for {FOCUS_STOCK}", ha="center", va="center", fontsize=14)
        ax.set_title(title)
        continue

    # Build ego subgraph
    E = nx.Graph()
    E.add_node(FOCUS_STOCK, sector=ticker_to_sector.get(FOCUS_STOCK, "Unknown"))
    for t1, t2, w in top_edges:
        neighbor = t2 if t1 == FOCUS_STOCK else t1
        E.add_node(neighbor, sector=ticker_to_sector.get(neighbor, "Unknown"))
        E.add_edge(FOCUS_STOCK, neighbor, weight=abs(w))

    # Circular layout with focus in center
    ego_pos = nx.spring_layout(E, k=2.0, iterations=50, seed=42)
    # Force center node to center
    ego_pos[FOCUS_STOCK] = np.array([0.0, 0.0])

    # Node colors
    ego_colors = [SECTOR_COLORS.get(E.nodes[n]["sector"], "#9E9E9E") for n in E.nodes()]
    ego_sizes = [600 if n == FOCUS_STOCK else 300 for n in E.nodes()]

    # Edge widths proportional to weight
    e_weights = [E[u][v]["weight"] for u, v in E.edges()]
    max_ew = max(e_weights) if e_weights else 1
    e_widths = [1 + 4 * (w / max_ew) for w in e_weights]
    e_alphas = [0.3 + 0.5 * (w / max_ew) for w in e_weights]

    # Draw
    nx.draw_networkx_edges(E, ego_pos, ax=ax, width=e_widths, alpha=0.5, edge_color=edge_color)
    nx.draw_networkx_nodes(E, ego_pos, ax=ax, node_color=ego_colors, node_size=ego_sizes,
                           edgecolors="white", linewidths=2, alpha=0.95)
    nx.draw_networkx_labels(E, ego_pos, ax=ax, font_size=9, font_weight="bold", font_color="#222222")

    # Edge weight labels
    edge_labels = {(u, v): f"{E[u][v]['weight']:.2f}" for u, v in E.edges()}
    nx.draw_networkx_edge_labels(E, ego_pos, edge_labels, ax=ax, font_size=7, font_color="#666666")

    ax.set_title(f"{FOCUS_STOCK} — {title}\nTop 20 neighbors by |correlation|",
                 fontsize=14, fontweight="bold", pad=15)
    ax.axis("off")

# Shared legend
legend_patches = [mpatches.Patch(color=c, label=s) for s, c in SECTOR_COLORS.items() if s != "Unknown"]
fig2.legend(handles=legend_patches, loc="lower center", fontsize=10, ncol=6,
            title="GICS Sector", title_fontsize=11, framealpha=0.9)

fig2.suptitle(f"Stock Ego Graph — {FOCUS_STOCK} Top-20 Neighbors | {latest_date}",
              fontsize=20, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.06, 1, 0.95])
out2 = OUTPUT_DIR / "sp500_ego_graph_AAPL.png"
fig2.savefig(out2, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved: {out2}")
plt.close()


# ═══════════════════════════════════════════════════════════
# FIGURE 3: Sector-level aggregated graph
# ═══════════════════════════════════════════════════════════
print("\nGenerating sector-level graph...")

# Count edges between sectors
sector_edge_counts = {}
sector_edge_weights = {}
for t1, t2, w in pos_edges:
    s1 = ticker_to_sector.get(t1, "Unknown")
    s2 = ticker_to_sector.get(t2, "Unknown")
    if s1 == "Unknown" or s2 == "Unknown":
        continue
    key = tuple(sorted([s1, s2]))
    sector_edge_counts[key] = sector_edge_counts.get(key, 0) + 1
    sector_edge_weights[key] = sector_edge_weights.get(key, 0) + w

# Count stocks per sector
sector_counts = {}
for n in G.nodes():
    s = G.nodes[n]["sector"]
    sector_counts[s] = sector_counts.get(s, 0) + 1

# Build sector graph
SG = nx.Graph()
for sector, count in sector_counts.items():
    if sector != "Unknown":
        SG.add_node(sector, count=count)

for (s1, s2), count in sector_edge_counts.items():
    avg_w = sector_edge_weights[(s1, s2)] / count
    SG.add_edge(s1, s2, weight=count, avg_weight=avg_w)

fig3, ax = plt.subplots(1, 1, figsize=(18, 18), facecolor="white")

# Layout
sec_pos = nx.spring_layout(SG, k=3.0, iterations=100, seed=42, weight="weight")

# Node sizes proportional to stock count
sec_sizes = [SG.nodes[n]["count"] * 30 for n in SG.nodes()]
sec_colors = [SECTOR_COLORS.get(n, "#9E9E9E") for n in SG.nodes()]

# Edge widths
sec_edge_weights = [SG[u][v]["weight"] for u, v in SG.edges()]
max_sew = max(sec_edge_weights)
sec_edge_widths = [0.5 + 8 * (w / max_sew) for w in sec_edge_weights]

# Separate intra vs inter sector edges
intra_edges = [(u, v) for u, v in SG.edges() if u == v]
inter_edges = [(u, v) for u, v in SG.edges() if u != v]

nx.draw_networkx_edges(SG, sec_pos, edgelist=SG.edges(), ax=ax,
                       width=sec_edge_widths, alpha=0.3, edge_color="#888888")
nx.draw_networkx_nodes(SG, sec_pos, ax=ax, node_color=sec_colors,
                       node_size=sec_sizes, edgecolors="white", linewidths=3, alpha=0.95)

# Labels with stock count
sec_labels = {n: f"{n}\n({SG.nodes[n]['count']})" for n in SG.nodes()}
nx.draw_networkx_labels(SG, sec_pos, sec_labels, ax=ax, font_size=10, font_weight="bold")

# Edge labels (number of cross-sector edges)
edge_labels = {}
for u, v in SG.edges():
    if u != v:
        edge_labels[(u, v)] = f"{SG[u][v]['weight']:,}"
nx.draw_networkx_edge_labels(SG, sec_pos, edge_labels, ax=ax, font_size=8, font_color="#555555")

ax.set_title(f"S&P 500 Sector Correlation Graph — {latest_date}\n"
             f"Node size = # stocks | Edge width = # positive correlation edges between sectors",
             fontsize=16, fontweight="bold", pad=20)
ax.axis("off")

plt.tight_layout()
out3 = OUTPUT_DIR / "sp500_sector_graph.png"
fig3.savefig(out3, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved: {out3}")
plt.close()

print("\nAll graph visualizations generated!")
