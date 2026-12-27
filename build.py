#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a deterministic, offline macOS patcher from the frozen ZeroPruned base."""

import argparse
import ast
import base64
import hashlib
import json
import os
import runpy
import stat
import textwrap
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = "0.2.0"
COMMAND = "oMLX Model Patcher.command"
NAME = "oMLX-Model-Patcher-v" + VERSION
PATCH = "omlx/patches/ling_jang/"
ZERO = runpy.run_path(str(ROOT / "zeropruned/build.py"))
GUIDES = ("docs/ling.md", "docs/maintenance.md", "docs/validation.md")
DOCUMENTS = {
    "NOTICE": "NOTICE",
    "LICENSE": "LICENSE",
    "ZeroPruned-NOTICE": "zeropruned/NOTICE",
    "ZeroPruned-LICENSE": "zeropruned/LICENSE",
    "oMLX-NOTICE": "backports/7096/NOTICE",
    "oMLX-LICENSE": "backports/7096/LICENSE",
    "vMLX-NOTICE": "adapters/ling_jang/kernels/NOTICE",
    "vMLX-LICENSE": "adapters/ling_jang/kernels/LICENSE",
}


def read(name):
    return ZERO["read_file"](ROOT / name)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payload():
    adapter = ROOT / "adapters/ling_jang"
    files = {}
    kernels = runpy.run_path(str(ROOT / "tools/vendor_kernels.py"))["FILES"]
    names = (
        [
            "__init__.py",
            "native.py",
            "option_a.json",
            "scampi300.json",
            "scampi300l45.json",
            "compact.py",
            "kernels/NOTICE",
            "kernels/LICENSE",
        ]
        + [f"kernels/{k}__init__.py" for k in ("", "metal/", "jangt/", "jangh/")]
        + [f"kernels/{k}.py" for k in kernels]
    )
    for name in names:
        contents = read(adapter / name)
        if name.endswith(".py"):
            ast.parse(contents, filename=name, feature_version=(3, 11))
        if name.endswith(".json"):
            json.loads(contents)
        files[PATCH + name] = contents
    for name, source in DOCUMENTS.items():
        if not name.startswith("vMLX-"):
            files[PATCH + "notices/" + name] = read(source)
    zero = ZERO["payload"](ZERO["SRC"])
    if (
        digest(zero)
        != "c3257b36d20d564c661d04bee06f58d776f7d4e78139d9b7ce14c862ebc945a9"
    ):
        raise ValueError("Frozen ZeroPruned payload changed")
    obj = {
        "zero": json.loads(zero),
        "pr": json.loads(read("backports/7096/changes.json")),
        "compat": json.loads(read("src/compatibility.json")),
        "add": files,
        "hooks": json.loads(read("src/ling_edits.json")),
    }
    if len(obj["pr"]) != 15 or not obj["hooks"].keys() <= obj["pr"].keys():
        raise ValueError("Unexpected Ling patch plan")
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode(), digest(zero)


def render():
    raw, old_digest = payload()
    # Reuse only the non-destructive offline helpers from the unmodified 1.0.1 source.
    template = read("zeropruned/src/patcher.py.in")

    def take(start, end):
        return template[template.index(start) : template.index(end)]

    helpers = (
        take("#!/usr/bin/python3", "def same_resources(")
        .replace(
            "ZeroPruned Patcher for oMLX",
            "oMLX Model Patcher (based on ZeroPruned 1.0.1)",
        )
        .replace("PAYLOAD_SHA256", old_digest)
        + take("def inputs(", "def verify_files(")
        + take("def bytecodes(", "def examine(")
        + take("def native_rename(", "def stage(")
    )
    runtime = (
        read("src/combined.py.in")
        .replace("@VERSION@", VERSION)
        .replace("@DIGEST@", digest(raw))
    )
    encoded = "\n".join(
        textwrap.wrap(base64.b64encode(zlib.compress(raw, 9)).decode(), 112)
    )
    command = (
        helpers
        + runtime
        + "\n"
        + template[template.index("BLOB = b") :].replace("PAYLOAD_BASE64", encoded)
    )
    ast.parse(command, filename=COMMAND, feature_version=(3, 9))
    return command.encode()


def build(directory):
    directory = Path(os.path.abspath(directory.expanduser()))
    if directory.resolve() != directory or any(
        parent.name.lower().endswith(".app")
        or parent.name.lower() == ".omlx"
        or (parent / "model.safetensors.index.json").exists()
        for parent in (directory, *directory.parents)
    ):
        raise ValueError("Choose a real build directory outside apps and models")
    directory.mkdir(exist_ok=True, parents=True)
    cmd = render()
    files = {COMMAND: cmd, "README.md": read("README.md").encode()}
    files.update({k: read(v).encode() for k, v in DOCUMENTS.items()})
    files.update({name: read(name).encode() for name in GUIDES})
    files["SHA256SUMS"] = "".join(
        f"{digest(b)}  {k}\n" for k, b in files.items()
    ).encode()
    archive = directory / (NAME + ".zip")
    target = directory / COMMAND
    checksums = directory / "SHA256SUMS"
    if any(p.exists() or p.is_symlink() for p in (target, archive, checksums)):
        raise FileExistsError("Use an empty output directory")
    with zipfile.ZipFile(archive, "x") as z:
        for name, body in files.items():
            entry = zipfile.ZipInfo(
                f"oMLX Model Patcher/{name}", (2026, 12, 27, 0, 0, 0)
            )
            entry.create_system = 3
            entry.external_attr = (
                stat.S_IFREG | (0o755 if name == COMMAND else 0o644)
            ) << 16
            z.writestr(entry, body, zipfile.ZIP_DEFLATED, compresslevel=9)
    with target.open("xb") as f:
        f.write(cmd)
    target.chmod(0o755)
    with checksums.open("x") as f:
        f.write(
            f"{digest(cmd)}  {COMMAND}\n{digest(archive.read_bytes())}  {archive.name}\n"
        )
    print(checksums.read_text(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    build(parser.parse_args().output)
