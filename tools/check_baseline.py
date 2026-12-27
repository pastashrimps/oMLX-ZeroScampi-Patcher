#!/usr/bin/env python3
"""Verify the vendored ZeroPruned v1.0.1 tree offline, including executable bits."""
import hashlib
import os
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "zeropruned"
TREE = "499bb47a18f8637c493e3765954add7047bebf9e"


def object_id(kind, data):
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).digest()


def tree_id(directory):
    rows = []
    for path in directory.iterdir():
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise ValueError(f"Unexpected source link {path}")
        if path.name in {".DS_Store", "__pycache__", ".pytest_cache", ".ruff_cache"}:
            continue
        if stat.S_ISDIR(mode):
            name, prefix, digest = path.name + "/", b"40000", tree_id(path)
        elif stat.S_ISREG(mode):
            name = path.name
            prefix = b"100755" if mode & stat.S_IXUSR else b"100644"
            digest = object_id("blob", path.read_bytes())
        else:
            raise ValueError(f"Unexpected source entry {path}")
        rows.append((os.fsencode(name), prefix + b" " + os.fsencode(path.name) + b"\0" + digest))
    return object_id("tree", b"".join(row for _, row in sorted(rows)))


if __name__ == "__main__":
    if ROOT.is_symlink() or tree_id(ROOT).hex() != TREE:
        raise SystemExit("ZeroPruned differs from the pinned release. Check git status.")
    print("ZeroPruned v1.0.1 source tree verified", TREE)
