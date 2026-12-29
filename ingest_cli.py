"""CLI script to build the vector + BM25 index without opening the UI."""

from __future__ import annotations

import argparse
import json

from src.ingest.index import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Index Computer Networks PDFs.")
    parser.add_argument(
        "--include-pptx",
        action="store_true",
        help="Also index Chapter 1-7 .pptx slide decks.",
    )
    args = parser.parse_args()
    manifest = build_index(include_pptx=args.include_pptx)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
