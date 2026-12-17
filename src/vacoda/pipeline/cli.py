#!/usr/bin/env python3
"""
vacoda.pipeline.cli

Run the VACODA master pipeline.
"""
from __future__ import annotations

import os
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the VACODA master pipeline."
    )

    parser.add_argument(
        "--no-confirm",
        action="store_true",
        help="Run without interactive confirmation.",
    )

    parser.add_argument(
        "--example",
        action="store_true",
        help="Run VACODA using the bundled example dataset.",
    )

    parser.add_argument(
        "--force-all",
        action="store_true",
        help="Force all steps to run, ignoring existing checkpoints.",
    )

    parser.add_argument(
        "--target-hs",
        type=str,
        default=None,
        help="Override pipeline scope.target_hs, e.g. H5.",
    )

    parser.add_argument(
        "--min-year",
        type=int,
        default=None,
        help="Override pipeline scope.min_year.",
    )

    parser.add_argument(
        "--max-year",
        type=int,
        default=None,
        help="Override pipeline scope.max_year.",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override pipeline engine.threads.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.example:
        os.environ["VACODA_EXAMPLE_MODE"] = "1"

    try:
        from vacoda.config.paths import get_storage_root, get_example_raw_dir
        from vacoda.pipeline.pipeline_workflow import run_pipeline

    except FileNotFoundError as exc:
        if type(exc).__name__ != "ProjectRootError":
            raise

        raise SystemExit(
            f"\nVACODA configuration error:\n{exc}\n"
        ) from None

    if args.example:
        example_root = get_storage_root()
        raw_dir = get_example_raw_dir()

        if not raw_dir.is_dir() or not any(raw_dir.glob("*.csv")):
            raise SystemExit(
                "\nVACODA example data not found:\n"
                f"{raw_dir}\n"
            )

        print("\nVACODA EXAMPLE MODE")
        print(f"Storage root: {example_root}")
        print(f"Raw data:     {raw_dir}")
        print("Target HS:    H5")
        print("Year range:   2017–2025")
        print()

    run_pipeline(
        require_confirmation=False if args.no_confirm else None,
        force_run_all=True if args.force_all else None,
        target_hs="H5" if args.example else args.target_hs,
        min_year=2017 if args.example else args.min_year,
        max_year=2025 if args.example else args.max_year,
        threads=(
            args.threads
            if args.threads is not None
            else (4 if args.example else None)
        ),
    )


if __name__ == "__main__":
    main()
