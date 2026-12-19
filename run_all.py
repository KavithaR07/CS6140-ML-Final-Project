"""Run the whole project in order, from the raw files in data/raw to the final figures.

From the repo root:
    python run_all.py                 everything (about 45 minutes, most of it Random Forest and AdaBoost)
    python run_all.py --skip-data     start from the processed data that's already committed
    python run_all.py --only-analysis rescore and redraw from saved predictions (needs a full run first)

No internet or API keys needed. The raw downloads are already in data/raw (see RUNNING.md
for how to refresh them). Each step stops the run if it fails.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA = [
    ("Point-in-time FRED", ["src/build_fred_point_in_time.py"]),
    ("SEC fundamentals", ["src/sec_fundamental_features.py"]),
    ("Modeling tables", ["src/build_modeling_table.py"]),
    ("GMM regimes", ["src/regimes.py"]),
    ("Shared dataset", ["src/build_shared_dataset.py"]),
    ("Pipeline checks", ["src/check_shared_pipeline.py"]),
    ("EDA charts", ["src/eda_modeling_table.py"]),
    ("Feature overlap charts", ["src/feature_overlap_chart.py"]),
    ("Stock profiles and reported numbers", ["src/eda_stock_profiles.py"]),
    ("Stock screen", ["src/eda_stock_screen.py"]),
    ("Development-period EDA charts", ["src/eda_development_figures.py"]),
]

MODELS = [
    ("Ridge", ["src/ridge_baseline.py"]),
    ("Random Forest", ["src/random_forest.py"]),
    ("AdaBoost", ["src/adaboost.py"]),
    ("Regime-count sensitivity", ["src/cluster_count_sweep.py"]),
]

ANALYSIS = [
    ("Ridge by regime", ["src/regime_analysis.py", "results/ridge/predictions.csv"]),
    ("Random Forest by regime", ["src/regime_analysis.py", "results/random_forest/predictions.csv"]),
    ("AdaBoost by regime", ["src/regime_analysis.py", "results/adaboost/predictions.csv"]),
    ("Final model comparison", ["src/final_model_analysis.py"]),
    ("Final figures", ["src/final_visualizations.py"]),
]


def run(name, args):
    print(f"\n=== {name}: python {' '.join(args)}", flush=True)
    start = time.time()
    result = subprocess.run([sys.executable, *args], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\n{name} failed (exit code {result.returncode}). Stopping here.")
    print(f"=== {name} done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-data", action="store_true", help="use the committed processed data")
    parser.add_argument("--only-analysis", action="store_true", help="only rescore saved predictions")
    args = parser.parse_args()

    steps = ANALYSIS
    if not args.only_analysis:
        steps = MODELS + steps
        if not args.skip_data:
            steps = DATA + steps

    start = time.time()
    for name, step in steps:
        run(name, step)
    print(f"\nAll {len(steps)} steps finished in {(time.time() - start) / 60:.1f} minutes.")
