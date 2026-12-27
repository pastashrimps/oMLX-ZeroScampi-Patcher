"""Exercise the deployed header gates without real weights or MLX."""

import hashlib
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

import build


class LayoutTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "ling_layout", build.ROOT / "adapters/ling_jang/__init__.py"
        )
        self.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.api)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "dspark").mkdir()
        self.cfg = {
            "model_type": "bailing_moe_v3_vl",
            "text_config": {},
            "jangt": {},
            "quantization": {},
            "dspark_config": {"target_layer_ids": [55, 63, 71]},
        }
        self.api.CATALOG = {}
        self.api.TARGET_SHARDS = ("model-1.safetensors",)
        for name, config in [
            ("config.json", self.cfg),
            ("jang_config.json", {}),
            (
                self.api.DRAFT_META,
                {
                    "format": "dspark_jangt",
                    "quantization": {
                        str(i): {"mode": "jangt", "kbits": 2} for i in range(9)
                    },
                },
            ),
        ]:
            self.entry(name, json.dumps(config).encode())
        for name in [*self.api.TARGET_SHARDS, self.api.DRAFT]:
            self.entry(name, struct.pack("<Q", 2) + b"{}data", 10)

    def entry(self, name, blob, header=0):
        dest = self.root / name
        dest.write_bytes(blob)
        item = {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}
        if header:
            item.update(
                header_bytes=header,
                header_sha256=hashlib.sha256(blob[:header]).hexdigest(),
            )
        self.api.CATALOG[name] = item

    def test_valid_and_folder_alias(self):
        self.assertEqual(self.api.target_config(self.root, full=True), self.cfg)
        self.assertEqual(
            self.api.draft_weights(self.root, self.cfg), self.root / self.api.DRAFT
        )
        alias = self.root / "renamed"
        alias.symlink_to(self.root)
        self.assertTrue(self.api.packed_checkpoint(alias))
        self.assertEqual(self.api.draft_config(alias, full=True)[0], self.cfg)

    def test_distributed_314_has_one_pinned_difference(self):
        original = json.loads(
            (build.ROOT / "adapters/ling_jang/option_a.json").read_bytes()
        )
        catalog = self.api.SCAMPI_314
        self.assertEqual(catalog.keys(), original.keys())
        self.assertEqual(
            {key for key in original if original[key] != catalog[key]}, {"config.json"}
        )
        self.assertEqual(
            catalog["config.json"],
            {
                "bytes": 140222,
                "sha256": "7122eaa9ea1f461c58ec8bd47802718eabb7d1bec61c2a380307e900519ef292",
            },
        )

    def test_distributed_314_target_draft_and_renamed_config(self):
        cfg = {**self.cfg, "local_build": {"name": "Scampi 3.14"}}
        raw = json.dumps(cfg).encode()
        self.api.SCAMPI_314 = {
            **self.api.CATALOG,
            "config.json": {
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
        }
        path = self.root / "config.json"
        path.write_bytes(raw)
        self.assertEqual(self.api.target_config(self.root, full=True), cfg)
        self.assertEqual(self.api.draft_config(self.root, full=True)[0], cfg)
        self.assertIsNone(self.api.draft_weights(self.root, self.cfg))
        # Keep the byte count. A different name must still fail both entry points.
        path.write_bytes(raw.replace(b"Scampi 3.14", b"Scampi 3.15"))
        for loader in (self.api.target_config, self.api.draft_config):
            with (
                self.subTest(loader=loader.__name__),
                self.assertRaisesRegex(ValueError, "Unknown or ambiguous"),
            ):
                loader(self.root)

    def test_select_one_catalog_and_reject_mixing(self):
        # Every shard must come from the one catalog selected by config.json.
        legacy = self.api.CATALOG
        compact = dict(legacy)
        self.api.CATALOG = compact
        cfg = {**self.cfg, "local_build": {"scampi_storage": "scampi-guard-v1"}}
        self.entry("config.json", json.dumps(cfg).encode())
        name = self.api.TARGET_SHARDS[0]
        old_shard = (self.root / name).read_bytes()
        self.entry(name, old_shard.replace(b"{}", b"[]"), 10)
        self.api.CATALOG = legacy
        self.api.SCAMPI = compact
        self.assertEqual(self.api.target_config(self.root, full=True), cfg)
        self.assertEqual(self.api.draft_config(self.root, full=True)[0], cfg)
        self.assertIsNone(self.api.draft_weights(self.root, self.cfg))
        (self.root / name).write_bytes(old_shard)
        with self.assertRaises(ValueError):
            self.api.target_config(self.root)
        self.api.SCAMPI = legacy
        (self.root / "config.json").write_bytes(json.dumps(self.cfg).encode())
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.api.target_config(self.root)

    def test_missing_draft_leaves_target_available(self):
        (self.root / self.api.DRAFT).unlink()
        with self.assertLogs("ling_layout", level="WARNING"):
            self.assertIsNone(self.api.draft_weights(self.root, self.cfg))
        self.assertEqual(self.api.target_config(self.root), self.cfg)

    def test_l45_config_selects_only_its_own_shards(self):
        original = self.api.CATALOG
        shard = self.api.TARGET_SHARDS[0]
        self.api.CATALOG = dict(original)
        cfg = {**self.cfg, "local_build": {"scampi_storage": "scampi-guard-v2"}}
        self.entry("config.json", json.dumps(cfg).encode())
        old = (self.root / shard).read_bytes()
        self.entry(shard, old.replace(b"{}", b"[]"), 10)
        self.api.SCAMPI_L45 = self.api.CATALOG
        self.api.CATALOG = original
        self.assertEqual(self.api.target_config(self.root, full=True), cfg)
        self.assertEqual(
            self.api.draft_weights(self.root, cfg), self.root / self.api.DRAFT
        )
        self.assertIsNone(self.api.draft_weights(self.root, self.cfg))
        (self.root / shard).write_bytes(old)
        with self.assertRaisesRegex(ValueError, "tensor layout"):
            self.api.target_config(self.root)

    def test_wrong_sidecar_and_sibling_config(self):
        self.assertIsNone(
            self.api.draft_weights(
                self.root, {**self.cfg, "jangt": {"unexpected": True}}
            )
        )
        sidecar = self.root / self.api.DRAFT_META
        sidecar.write_text(sidecar.read_text().replace('"kbits": 2', '"kbits": 3'))
        with self.assertRaises(ValueError):
            self.api.draft_config(self.root)

    def test_unknown_weights_and_executable_model_code(self):
        for name in ("extra.safetensors", "modeling.py", "model.bin"):
            file = self.root / name
            file.touch()
            with self.assertRaises(ValueError):
                self.api.target_config(self.root)
            file.unlink()

    def test_linked_shard(self):
        path = self.root / self.api.TARGET_SHARDS[0]
        other = path.with_suffix(".raw")
        path.rename(other)
        path.symlink_to(other)
        with self.assertRaises(ValueError):
            self.api.target_config(self.root)

    def test_header_and_size(self):
        file = self.root / self.api.TARGET_SHARDS[0]
        raw = file.read_bytes()
        for changed in (raw[1:], raw.replace(b"{}", b"[]")):
            file.write_bytes(changed)
            with self.assertRaises(ValueError):
                self.api.target_config(self.root)

    def test_optional_full_digest_detects_payload_corruption(self):
        file = self.root / self.api.TARGET_SHARDS[0]
        file.write_bytes(file.read_bytes().replace(b"data", b"oops"))
        self.assertEqual(self.api.target_config(self.root), self.cfg)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.api.target_config(self.root, full=True)

    def test_no_format_fallback_for_missing_marker(self):
        (self.root / "jang_config.json").unlink()
        self.assertTrue(self.api.packed_checkpoint(self.root))
        with self.assertRaises(ValueError):
            self.api.target_config(self.root)
        (self.root / "config.json").write_text('{"model_type":"bailing_moe_v3_vl"}')
        self.assertFalse(self.api.packed_checkpoint(self.root))
