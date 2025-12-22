"""Convenience entrypoint to run CLI with `python main.py ...`.
Core code lives in src/trendscope."""

from pathlib import Path
import sys


def bootstrap():
    repo_root = Path(__file__).resolve().parent
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))


def main():
    bootstrap()
    from trendscope.main import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
