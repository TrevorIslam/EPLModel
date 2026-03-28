from __future__ import annotations

import argparse
from pathlib import Path

from epl_model.pipeline import DEFAULT_SEASONS, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the EPL market pricing model pipeline.")
    parser.add_argument("--download", action="store_true", help="Download any missing Football-Data EPL CSVs.")
    parser.add_argument("--test-fraction", type=float, default=0.20, help="Chronological test fraction.")
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=0.02,
        help="Minimum model probability edge over no-vig market probability for a bet.",
    )
    parser.add_argument("--max-goals", type=int, default=10, help="Max goals per side in 1X2 probability grid.")
    parser.add_argument(
        "--skip-improved-model",
        action="store_true",
        help="Run only the baseline model and market benchmark.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    results = run_pipeline(
        data_dir=repo_root / "data" / "raw",
        results_dir=repo_root / "results",
        seasons=DEFAULT_SEASONS,
        test_fraction=args.test_fraction,
        edge_threshold=args.edge_threshold,
        max_goals=args.max_goals,
        download_missing=args.download,
        run_improved_model=not args.skip_improved_model,
    )

    print("Evaluation summary:")
    print(results["evaluation"].to_string(index=False))
    print("\nBacktest summary:")
    print(results["backtest_summary"].to_string(index=False))
    if "comparison_evaluation" in results:
        print("\nBaseline vs improved vs market:")
        print(results["comparison_evaluation"].to_string(index=False))
        print("\nModel selection:")
        print(results["model_selection"].to_string(index=False))


if __name__ == "__main__":
    main()
