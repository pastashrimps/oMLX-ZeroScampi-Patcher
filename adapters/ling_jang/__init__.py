# SPDX-License-Identifier: Apache-2.0
"""Strict, MLX-free discovery and integrity checks for verified Scampi layouts."""

import hashlib
import json
import logging
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name("option_a.json").read_bytes())
SCAMPI = json.loads(Path(__file__).with_name("scampi300.json").read_bytes())
SCAMPI_L45 = json.loads(Path(__file__).with_name("scampi300l45.json").read_bytes())
# The distributed 3.14 checkpoint changed only local_build.name. Pin the
# exact configuration bytes and reuse all 80 other entries from Option A.
SCAMPI_314 = {
    **CATALOG,
    "config.json": {
        "bytes": 140222,
        "sha256": "7122eaa9ea1f461c58ec8bd47802718eabb7d1bec61c2a380307e900519ef292",
    },
}
if not CATALOG.keys() == SCAMPI.keys() == SCAMPI_L45.keys():
    raise ValueError("Inconsistent Ling catalog inventories")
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


def _select(root):
    """Select a single catalog for this whole load, independent of folder name."""
    file = root / "config.json"
    if file.resolve() != file or not file.is_file():
        raise ValueError("Missing or linked Ling configuration")
    size = file.stat().st_size
    candidates = [
        x
        for x in (CATALOG, SCAMPI_314, SCAMPI, SCAMPI_L45)
        if size == x["config.json"]["bytes"]
    ]
    if not candidates:
        raise ValueError("Unsupported Ling configuration size")
    raw = file.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    matches = [x for x in candidates if digest == x["config.json"]["sha256"]]
    if len(matches) != 1:
        raise ValueError("Unknown or ambiguous Ling configuration")
    return matches[0], json.loads(raw)


def _check(root, name, catalog, *, full=False):
    spec = catalog[name]
    file = root / name
    if (
        file.resolve() != file
        or not file.is_file()
        or file.stat().st_size != spec["bytes"]
    ):
        raise ValueError(f"Missing, linked or wrong-sized Scampi file: {name}")
    with file.open("rb") as reader:
        count = spec.get("header_bytes", spec["bytes"])
        data = reader.read(count)
        digest = hashlib.sha256(data)
        if digest.hexdigest() != spec.get("header_sha256", spec["sha256"]):
            raise ValueError(f"Unsupported Scampi metadata or tensor layout: {name}")
        if full and "header_bytes" in spec:
            while block := reader.read(8 << 20):
                digest.update(block)
            if digest.hexdigest() != spec["sha256"]:
                raise ValueError(f"Scampi weight checksum failed: {name}")
    return data


def target_config(path, *, full=False):
    root = Path(path).resolve(strict=True)
    if {p.name for p in root.glob("*.safetensors")} != set(TARGET_SHARDS):
        raise ValueError("Expected exactly the 70 catalogued Scampi shards")
    if any(root.glob("*.py")) or any(root.glob("*.bin")):
        raise ValueError("Unexpected executable model code or binary weights in Scampi")
    catalog, config = _select(root)
    for name in catalog:
        if name != "config.json" and not name.startswith("dspark/"):
            _check(root, name, catalog, full=full)
    return config


def draft_config(path, *, full=False):
    root = Path(path).resolve(strict=True)
    catalog, cfg = _select(root)
    if {p.name for p in (root / "dspark").glob("*.safetensors")} != {Path(DRAFT).name}:
        raise ValueError("Expected only the packed Scampi draft in dspark/")
    meta = json.loads(_check(root, DRAFT_META, catalog))
    _check(root, DRAFT, catalog, full=full)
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
            "local_build",
        ):
            if config.get(key) != cfg.get(key):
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
