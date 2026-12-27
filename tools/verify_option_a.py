#!/usr/bin/env python3
"""Check an existing Option A layout without MLX or loading model code."""

import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from ling_jang import draft_config, target_config


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also read and hash all 208.5 GiB of tensor data",
    )
    parser.add_argument("--target-only", action="store_true")
    args = parser.parse_args()
    try:
        if not args.target_only:
            draft_config(args.model, full=args.full)
            print("Option A 2-bit draft verified.", flush=True)
        target_config(args.model, full=args.full)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Refused: {error}\n")
    print(
        "Option A target verified.",
        "Full SHA-256 checks passed."
        if args.full
        else "Checked metadata, headers and sizes only.",
    )


if __name__ == "__main__":
    main()
