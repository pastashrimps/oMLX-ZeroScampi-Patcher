# SPDX-License-Identifier: Apache-2.0
"""Strict, MLX-free discovery and integrity checks for the Option A layout."""

import hashlib
import json
import logging
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name("option_a.json").read_bytes())
TARGET_SHARDS = tuple(sorted(k for k in CATALOG if k.startswith("model-")))
DRAFT = "dspark/dspark.safetensors"
DRAFT_META = "dspark/dspark_config.json"
log = logging.getLogger(__name__)


def is_packed(path, config=None):
    """Recognize the packed family even when one marker is missing."""
    return (Path(path) / "jang_config.json").exists() or (
        isinstance(config, dict)
        and any(k in config for k in ("jangt", "jangtq", "jang_config"))
    )


def _check(root, name, *, full=False):
    spec = CATALOG[name]
    file = root / name
    if (
        file.resolve() != file
        or not file.is_file()
        or file.stat().st_size != spec["bytes"]
    ):
        raise ValueError(f"Missing, linked or wrong-sized Option A file: {name}")
    with file.open("rb") as reader:
        count = spec.get("header_bytes", spec["bytes"])
        data = reader.read(count)
        digest = hashlib.sha256(data)
        if digest.hexdigest() != spec.get("header_sha256", spec["sha256"]):
            raise ValueError(f"Unsupported Option A metadata or tensor layout: {name}")
        if full and "header_bytes" in spec:
            while block := reader.read(8 << 20):
                digest.update(block)
            if digest.hexdigest() != spec["sha256"]:
                raise ValueError(f"Option A weight checksum failed: {name}")
    return data


def target_config(path, *, full=False):
    root = Path(path).resolve(strict=True)
    if {p.name for p in root.glob("*.safetensors")} != set(TARGET_SHARDS):
        raise ValueError("Expected exactly the 70 catalogued Ling Option A shards")
    if any(root.glob("*.py")) or any(root.glob("*.bin")):
        raise ValueError(
            "Unexpected executable model code or binary weights in Option A"
        )
    config = None
    for name in CATALOG:
        if not name.startswith("dspark/"):
            data = _check(root, name, full=full)
            if name == "config.json":
                config = json.loads(data)
    return config


def draft_config(path, *, full=False):
    root = Path(path).resolve(strict=True)
    cfg = json.loads(_check(root, "config.json"))
    if {p.name for p in (root / "dspark").glob("*.safetensors")} != {Path(DRAFT).name}:
        raise ValueError("Expected only the packed Option A draft in dspark/")
    meta = json.loads(_check(root, DRAFT_META))
    _check(root, DRAFT, full=full)
    if (
        meta.get("format") != "dspark_jangt"
        or cfg["dspark_config"]["target_layer_ids"] != [55, 63, 71]
        or len(meta["quantization"]) != 9
        or any(
            q["mode"] != "jangt" or q["kbits"] != 2
            for q in meta["quantization"].values()
        )
    ):
        raise ValueError("Unsupported 2-bit Ling DSpark settings")
    return cfg, meta


def draft_weights(path, config):
    """The admin panel and memory estimator use this same inexpensive guard."""
    try:
        cfg, _ = draft_config(path)
        for key in (
            "model_type",
            "text_config",
            "dspark_config",
            "quantization",
            "jangt",
        ):
            if config.get(key) != cfg[key]:
                return None
        return Path(path) / DRAFT
    except (OSError, RuntimeError, ValueError) as error:
        log.warning("Ling JANGT draft unavailable: %s", error)
        return None


def packed_checkpoint(path):
    if is_packed(path):
        return True
    file = Path(path) / "config.json"
    if not file.is_file():
        return False
    return is_packed(path, json.loads(file.read_bytes()))
