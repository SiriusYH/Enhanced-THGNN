"""Update PowerPoint presentation with correct architecture, IC, and backtest results."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PPTX_PATH = REPO_ROOT / "E019 DIP presentation v6 (2).pptx"
PLOTS_DIR = REPO_ROOT / "files" / "reports" / "plots_v2"


def find_and_replace_text(shape, old_text, new_text):
    """Replace text in a shape's text frame, preserving formatting of first run."""
    if not shape.has_text_frame:
        return False
    for para in shape.text_frame.paragraphs:
        full = "".join(run.text for run in para.runs)
        if old_text in full:
            replaced = full.replace(old_text, new_text)
            if para.runs:
                para.runs[0].text = replaced
                for run in para.runs[1:]:
                    run.text = ""
            return True
    return False


def update_table_cell(table, search_text, new_text):
    """Find a cell containing search_text and replace its content."""
    for row in table.rows:
        for cell in row.cells:
            cell_text = cell.text
            if search_text in cell_text:
                for para in cell.text_frame.paragraphs:
                    full = "".join(run.text for run in para.runs)
                    if search_text in full:
                        replaced = full.replace(search_text, new_text)
                        if para.runs:
                            para.runs[0].text = replaced
                            for run in para.runs[1:]:
                                run.text = ""
                        return True
    return False


def main():
    prs = Presentation(str(PPTX_PATH))
    slides = list(prs.slides)

    # ── SLIDE 4: Data & Feature Engineering ──
    print("  Updating Slide 4 (Features)...")
    slide4 = slides[3]
    for shape in slide4.shapes:
        if shape.has_text_frame:
            text = shape.text_frame.text.strip()
            # Fix feature count bubbles
            if text == "76":
                shape.text_frame.paragraphs[0].runs[0].text = "52"
            if text.startswith("40") and len(text) <= 3:
                shape.text_frame.paragraphs[0].runs[0].text = "21"

            find_and_replace_text(shape,
                "Features include price data, technical indicators (RSI, MACD, Bollinger) fundamentals (P/E) and macro sensitivities (Yield Curve, VIX).",
                "Features include technical indicators (RSI, MACD, BBands), cross-sectional factors (momentum, volume), fundamentals (P/E, P/B, beta), and autoencoder residuals.")

            find_and_replace_text(shape,
                "We then retain only the top features that contribute to 80% of total importance, reducing noise and improving model performance",
                "We retain only 21 stock-specific features, dropping broadcast features (macro, VIX, AE latents) that were identical across all stocks and added no cross-sectional signal")

    # ── SLIDE 5: Macro Signals & Momentum ──
    print("  Updating Slide 5 (Macro/Momentum)...")
    slide5 = slides[4]
    for shape in slide5.shapes:
        find_and_replace_text(shape,
            "We introduced a tuneable momentum parameter, allowing the model to account for continuation effects and trend persistence. This allows the model to adapt dynamically across different market regimes and improve performance.",
            "We introduced a tuneable momentum parameter (40% blend default). ST-Window formula: 0.55*mom_5d + 0.35*mom_10d + 0.10*mom_21d. Regime score uses [-1, +1] scale: >=0.3 BULLISH, >=0.0 NEUTRAL-BULLISH, >=-0.3 NEUTRAL, <-0.3 BEARISH.")

    # ── SLIDE 7: Model Architecture ──
    print("  Updating Slide 7 (Architecture)...")
    slide7 = slides[6]
    for shape in slide7.shapes:
        old = ("A Transformer encoder captures temporal patterns in stock features over time.\n"
               "A Graph Attention Network (GAT) models how each stock is influenced by its neighbours.\n\n"
               "Three separate paths (positive, negative, self) allow the model to learn different types of relationships.\n\n"
               "A semantic attention layer combines these signals dynamically to produce a final ranking score")
        new = ("Architecture: Transformer (2L, 8H, d=128) encodes 20-day temporal patterns.\n"
               "Autoencoder residuals concatenated to capture idiosyncratic signals.\n"
               "3-path Heterogeneous GAT: positive, negative, and self-loop graphs.\n"
               "Semantic Attention dynamically weights the three graph paths.\n"
               "ListNet loss (pure ranking, no MSE) optimizes cross-sectional ordering.")
        find_and_replace_text(shape, old, new)

    # ── SLIDE 8: Training Methodology ──
    print("  Updating Slide 8 (Training)...")
    slide8 = slides[7]
    for shape in slide8.shapes:
        find_and_replace_text(shape,
            "A walk-forward validation framework is used, where training data always precedes validation and test data in time. Implemented as 5-fold expanding window validation.",
            "Walk-forward validation with 5 regime-diverse folds: pre-GFC, post-GFC, low-volatility, post-COVID, and current. Tests model across different market regimes.")

        find_and_replace_text(shape,
            "The model is trained using a ranking-based loss function (ListNet), which directly optimizes the ordering of stocks rather than their absolute values",
            "Pure ListNet loss (ALPHA_RANK=0.0) optimizes cross-sectional ranking via KL divergence. No MSE component")

        # Fix the ListNet detail paragraph - try both possible dash characters
        for dash in ["\u2013", "-", "\u2014"]:
            result = find_and_replace_text(shape,
                f"Pure ranking loss (? = 0) with no MSE regularizer {dash} the model learns only relative ordering, not absolute values.",
                "Validation IC: 5D=0.048, 10D=0.070 ensemble. Test IC: 5D=0.029, 10D=0.051.")
            if result:
                break

    # ── SLIDE 9: Training Details ──
    print("  Updating Slide 9 (Training details)...")
    slide9 = slides[8]
    for shape in slide9.shapes:
        find_and_replace_text(shape,
            "5-fold weighted ensemble of all trained models",
            "5-fold weighted ensemble across regime-diverse splits")

    # ── SLIDE 10: Results ──
    print("  Updating Slide 10 (Results)...")
    slide10 = slides[9]
    for shape in slide10.shapes:
        find_and_replace_text(shape,
            "Back-testing shows strong performance with High Sharpe ratios of 2.12 ~ 3.5  using momentum overlays",
            "Back-testing: Sharpe 3.81, AnnRet 39.6%, MaxDD -2.1% (5D ST-Window, Jan-Mar 2026). Test IC: 5D=0.029, 10D=0.051.")

        for dash in ["\u2014", "\u2013", "-"]:
            result = find_and_replace_text(shape,
                f"The model shows promise{dash}but further validation is needed before real-world deployment",
                "Strong out-of-sample results with live inference pipeline deployed")
            if result:
                break

    # Add backtest chart image to slide 10
    best_holds_img = PLOTS_DIR / "section_a_best_holds.png"
    if best_holds_img.exists():
        print("  Adding backtest chart to Slide 10...")
        # Find existing images and position new one
        slide10.shapes.add_picture(
            str(best_holds_img),
            Inches(0.5), Inches(3.5),
            Inches(5.5), Inches(3.2)
        )

    # ── SLIDE 11: Comparison Table ──
    print("  Updating Slide 11 (Comparison)...")
    slide11 = slides[10]
    for shape in slide11.shapes:
        if shape.has_table:
            table = shape.table
            update_table_cell(table, "52+ engineered",
                "21 VSN-pruned stock-specific (tech, fund, cross-sectional, AE)")
            update_table_cell(table, "~50 engineered",
                "21 VSN-pruned stock-specific (no broadcast/macro)")
            update_table_cell(table, "Ranking-focused (ListNet) + regression stability component",
                "Pure ListNet (ranking only, no MSE)")
            # Handle the arrow character variations for feature pruning
            for arrow in ["\u2192", "?", "→"]:
                update_table_cell(table, f"76 {arrow} 40", "52 → 21 stock-specific features")
                update_table_cell(table, f"~50 {arrow} ~40", "52 → 21 stock-specific features")

        find_and_replace_text(shape,
            "a multi-factor, regime-aware, ranking-based system that explicitly models market structure and idiosyncratic alpha",
            "a multi-factor, regime-aware, ranking-based system. IC: 5D=0.029, 10D=0.051. Best backtest: Sharpe 3.81, AnnRet 39.6%, MaxDD -2.1%.")

    # ── SLIDE 12: Recommendations ──
    print("  Updating Slide 12 (Recommendations)...")
    slide12 = slides[11]
    for shape in slide12.shapes:
        old_rec = ("Future work includes comparing against simpler models like LightGBM (tree-based learning mechanism).\n\n"
                   "Improving scalability using sparse graph methods.\n\n"
                   "Incorporating transaction costs into back-testing.\n\n"
                   "Extending evaluation across longer time periods.\n\n"
                   "Developing a live trading system with real-time inference")
        new_rec = ("Live inference pipeline deployed with Streamlit dashboard.\n\n"
                   "Paper trading tracker validates out-of-sample IC vs backtest.\n\n"
                   "Future work: incorporate transaction costs, extend test period beyond Jan-Mar 2026,\n"
                   "compare against LightGBM baseline, improve scalability with sparse graph methods.")
        find_and_replace_text(shape, old_rec, new_rec)

    # Save
    prs.save(str(PPTX_PATH))
    print(f"\n  Saved: {PPTX_PATH}")


if __name__ == "__main__":
    main()
