#!/usr/bin/env python3
"""Compare each stored 7096 hunk with a local oMLX Git checkout. No network."""

import hashlib
import json
import re
import subprocess
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkout",
        type=Path,
        help="oMLX Git repository containing the pinned base and head",
    )
    checkout = parser.parse_args().checkout
    pr = json.loads((ROOT / "src/compatibility.json").read_bytes())["pr"]
    recorded = json.loads((ROOT / "backports/7096/changes.json").read_bytes())
    raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(checkout),
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--no-color",
            "--abbrev=7",
            "--unified=3",
            "--diff-algorithm=myers",
            pr["merge_base"],
            pr["head"],
            "--",
            "omlx",
        ]
    )
    if hashlib.sha256(raw).hexdigest() != pr["applied_delta"]:
        raise ValueError("The Git delta differs from the reviewed 7096 input")
    found = {}
    for diff in raw.decode().split("diff --git ")[1:]:
        name = diff.split(" b/")[0].removeprefix("a/")
        changes = []
        for hunk in re.split(r"^@@ .*?@@.*?\n", diff, flags=re.MULTILINE)[1:]:
            changes.append(
                [
                    "".join(
                        line[1:] for line in hunk.splitlines(True) if line[0] in allowed
                    )
                    for allowed in (" -", " +")
                ]
            )
        found[name] = changes
    if found != {k: v["changes"] for k, v in recorded.items()}:
        raise ValueError("Backport changes differ from the upstream hunks")
    print(
        f"Verified {sum(map(len, found.values()))} hunks in {len(found)} runtime files at {pr['head']}"
    )


if __name__ == "__main__":
    main()
