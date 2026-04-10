"""
Stock Ranking Pipeline Runner
==============================
Executes the full pipeline in order using jupyter nbconvert.

Pipeline order:
  1. DIP_E019_Data_Scraper.ipynb      — Modules 2B, 3, 4, 5, 6, 6B, 7, 8B
  2. DIP_E020_Label_Construction.ipynb — Forward-return labels
  3. DIP_E022_TFT_Feature_Selection.ipynb — TFT feature importance & selection

NOTE: Module 1 (ticker scraping) and Module 2A were removed from the automated
pipeline. Run Module 1 manually before executing this script if you need fresh
ticker lists.

NOTE: DIP_E024B_Simplified.ipynb (THGNN training) is NOT included here.
It requires GPU and interactive monitoring — run it manually in Jupyter after
this pipeline completes. Make sure to re-run the save/prediction cells in E024B
after E022 changes to avoid feature mismatch.

Usage:
  python scripts/run_pipeline.py
  python scripts/run_pipeline.py --skip E019 E020
  python scripts/run_pipeline.py --skip E022
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

NOTEBOOKS = [
    ("E019", "DIP_E019_Data_Scraper.ipynb"),
    ("E020", "DIP_E020_Label_Construction.ipynb"),
    ("E022", "DIP_E022_TFT_Feature_Selection.ipynb"),
]


def run_notebook(name: str, filename: str) -> tuple[bool, float]:
    """Execute a notebook via jupyter nbconvert. Returns (success, elapsed_seconds)."""
    nb_path = REPO_ROOT / filename
    if not nb_path.exists():
        print(f"  ERROR: {nb_path} not found, skipping.")
        return False, 0.0

    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook",
        "--execute",
        "--inplace",
        "--ExecutePreprocessor.timeout=7200",
        str(nb_path),
    ]

    print(f"  Command: {' '.join(cmd)}")
    start = time.time()
    try:
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
        elapsed = time.time() - start
        print(f"  Completed in {elapsed:.1f}s")
        return True, elapsed
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start
        print(f"  FAILED after {elapsed:.1f}s (return code {e.returncode})")
        return False, elapsed


def main():
    parser = argparse.ArgumentParser(description="Run the stock ranking pipeline.")
    parser.add_argument(
        "--skip",
        nargs="+",
        default=[],
        metavar="ID",
        help="Notebook IDs to skip, e.g. --skip E019 E020",
    )
    args = parser.parse_args()

    skip_set = {s.upper() for s in args.skip}

    print("=" * 60)
    print("Stock Ranking Pipeline")
    print("=" * 60)

    if skip_set:
        print(f"Skipping: {', '.join(sorted(skip_set))}")
    print()

    results = []
    total_start = time.time()

    for tag, filename in NOTEBOOKS:
        if tag.upper() in skip_set:
            print(f"[{tag}] {filename} — SKIPPED (user request)")
            results.append((tag, filename, "SKIPPED", 0.0))
            continue

        print(f"[{tag}] {filename}")
        success, elapsed = run_notebook(tag, filename)
        status = "OK" if success else "FAILED"
        results.append((tag, filename, status, elapsed))

        if not success:
            print(f"\n  Pipeline stopped due to failure in {tag}.")
            print("  Fix the error and re-run with --skip for already-completed steps.")
            break

        print()

    total_elapsed = time.time() - total_start

    # Summary
    print()
    print("=" * 60)
    print("Pipeline Summary")
    print("=" * 60)
    for tag, filename, status, elapsed in results:
        time_str = f"{elapsed:.1f}s" if elapsed > 0 else "-"
        print(f"  [{tag}] {status:>7}  {time_str:>8}  {filename}")

    print(f"\nTotal time: {total_elapsed:.1f}s")

    failed = [r for r in results if r[2] == "FAILED"]
    if failed:
        print(f"\n{len(failed)} notebook(s) FAILED. See output above for details.")
        sys.exit(1)

    print("\nAll notebooks completed successfully.")
    print(
        "\nNext step: Open DIP_E024B_Simplified.ipynb in Jupyter and run training + "
        "save/prediction cells manually (requires GPU)."
    )


if __name__ == "__main__":
    main()
