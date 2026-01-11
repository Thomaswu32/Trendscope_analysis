# -*- coding: utf-8 -*-
"""
CLI to generate monthly combo rankings without touching existing pipeline.
Examples:
  python scripts/generate_combo_ranking.py --year 2025 --month 3
  python scripts/generate_combo_ranking.py --all
"""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trendscope.combo_analyzer import format_month_string, generate_combo_ranking
from trendscope.config import get_month_folders


def main():
    parser = argparse.ArgumentParser(description="Generate monthly combo rankings (color+category(+style_top1)).")
    parser.add_argument("--year", type=int, help="Year, e.g., 2025")
    parser.add_argument("--month", type=int, help="Month, e.g., 3")
    parser.add_argument("--month-str", help="Month string YYYY-MM (optional)")
    parser.add_argument("--all", action="store_true", help="Run for all months found in data/tags")
    args = parser.parse_args()

    if args.all:
        months = get_month_folders()
        if not months:
            print("No months found.")
            return
        for m in months:
            generate_combo_ranking(m)
        return

    if args.month_str:
        generate_combo_ranking(args.month_str)
    elif args.year and args.month:
        month_str = format_month_string(args.year, args.month)
        generate_combo_ranking(month_str)
    else:
        parser.error("Provide --all or (--year and --month) or --month-str")


if __name__ == "__main__":
    main()
