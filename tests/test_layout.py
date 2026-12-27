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

    def test_missing_draft_leaves_target_available(self):
        (self.root / self.api.DRAFT).unlink()
        with self.assertLogs("ling_layout", level="WARNING"):
            self.assertIsNone(self.api.draft_weights(self.root, self.cfg))
        self.assertEqual(self.api.target_config(self.root), self.cfg)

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
