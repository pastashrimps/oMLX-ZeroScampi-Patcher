"""Offline checks of the actual command, deployment plan and copy-only guards."""

import ast
import base64
import io
import json
import runpy
import tempfile
import unittest
import zipfile
import zlib
from contextlib import redirect_stdout
from pathlib import Path

import build


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            command = Path(directory) / build.COMMAND
            command.write_bytes(build.render())
            cls.loader = runpy.run_path(str(command))
        cls.raw = zlib.decompress(base64.b64decode(cls.loader["BLOB"]))
        cls.data = json.loads(cls.raw)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def put(self, name, content):
        f = self.root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content)
        return f


class PackageTests(Case):
    def test_reader_and_pr(self):
        self.assertEqual(build.digest(self.raw), self.loader["DIGEST"])
        self.assertEqual(self.raw, build.payload()[0])
        self.assertEqual(len(self.data["pr"]), 15)
        self.assertEqual(len(self.data["zero"]["add"]), 20)
        self.assertEqual(len(self.data["zero"]["edits"]), 9)
        self.assertEqual(len(self.data["hooks"]), 4)
        self.assertEqual(sum(len(v["changes"]) for v in self.data["pr"].values()), 78)
        self.assertEqual(
            self.loader["PACKAGE"],
            build.digest(build.ZERO["payload"](build.ZERO["SRC"])),
        )

    def test_runtime_is_self_contained(self):
        files = self.data["add"]
        for name, source in files.items():
            self.assertTrue(name.startswith(build.PATCH))
            if name.endswith(".py"):
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, ast.ImportFrom):
                        self.assertFalse(
                            (node.module or "").startswith("vmlx_engine"), name
                        )
                    if isinstance(node, ast.Import):
                        self.assertFalse(
                            any(a.name.startswith("vmlx_engine") for a in node.names),
                            name,
                        )
        self.assertNotIn(
            "idx_x += 128u",
            files[build.PATCH + "kernels/jangt/prefill.py"].split("_EPI_SINGLE_OUT")[0],
        )
        self.assertNotIn("prefill_int8", files[build.PATCH + "kernels/jangt/switch.py"])
        self.assertIn("JANGQ AI", files[build.PATCH + "kernels/NOTICE"])
        self.assertNotIn("def exchange(", build.render().decode())

    def test_zip_repeatable_and_executable(self):
        for name in ["one", "two"]:
            with redirect_stdout(io.StringIO()):
                build.build(self.root / name)
        for filename in [build.COMMAND, build.NAME + ".zip", "SHA256SUMS"]:
            a, b = [(self.root / p / filename).read_bytes() for p in ("one", "two")]
            self.assertEqual(a, b)
        with zipfile.ZipFile(self.root / "one" / (build.NAME + ".zip")) as z:
            self.assertEqual(
                len(z.namelist()), 3 + len(build.DOCUMENTS) + len(build.GUIDES)
            )
            for guide in build.GUIDES:
                self.assertEqual(
                    z.read("oMLX Model Patcher/" + guide), build.read(guide).encode()
                )
            entry = "oMLX Model Patcher/" + build.COMMAND
            self.assertTrue((z.getinfo(entry).external_attr >> 16) & 0o111)
            self.assertEqual(z.read(entry), build.render())
        with self.assertRaises(FileExistsError):
            build.build(self.root / "one")

    def test_refuse_nested_and_linked_output(self):
        (self.root / "link").symlink_to(self.root)
        self.put("model/model.safetensors.index.json", "{}")
        for name in (".omlx/new", "app.app/Contents", "link/sub", "model/sub"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                build.build(self.root / name)
            with self.assertRaises(self.loader["Stop"]):
                path = self.loader["path_arg"](self.root / name / "oMLX.app")
                self.loader["build"](self.root / "source.app", path, None)

    def test_catalog(self):
        catalog = json.loads(self.data["add"][build.PATCH + "option_a.json"])
        self.assertEqual(len(catalog), 81)
        self.assertEqual(sum("header_sha256" in v for v in catalog.values()), 71)
        self.assertTrue(all(len(v["sha256"]) == 64 for v in catalog.values()))
        self.assertEqual(catalog["dspark/dspark.safetensors"]["bytes"], 2325440002)

    def test_overlap_is_only_the_two_recorded_files(self):
        c = self.data["compat"]
        shared = c["files"].keys() & self.data["pr"].keys()
        self.assertEqual(shared, {"omlx/engine_pool.py", "omlx/memory_monitor.py"})
        for name in shared:
            self.assertEqual(self.data["pr"][name]["before"], c["files"][name])
            self.assertNotEqual(self.data["pr"][name]["after"], c["files"][name])


class TransitionTests(Case):
    shared = "omlx/shared.py"
    added = "omlx/feature.py"
    reader = "omlx/reader.py"
    module = "omlx/patches/ling_jang/__init__.py"

    def setUp(self):
        super().setUp()
        sha = lambda text: build.digest(text.encode())
        self.c = {
            "libraries": {"mlx": "0.32.5"},
            "source_version": "0.8.9",
            "source_build": "4515",
            "original_files": {self.shared: sha("x=0\n")},
            "interfaces": {},
            "files": {self.shared: sha("x=1\n"), self.reader: sha("x='reader'\n")},
        }
        self.d = {
            "compat": self.c,
            "zero": {
                "edits": {self.shared: [["x=0", "x=1"]]},
                "add": {self.reader: "x='reader'\n"},
            },
            "pr": {
                self.shared: {
                    "before": sha("x=1\n"),
                    "after": sha("x=1\ny=2\n"),
                    "changes": [["x=1\n", "x=1\ny=2\n"]],
                },
                self.added: {
                    "before": None,
                    "after": sha("z=2\n"),
                    "changes": [["", "z=2\n"]],
                },
            },
            "hooks": {self.added: [["z=2", "z=3"]]},
            "add": {self.module: "n=3\n"},
        }
        self.put(self.shared, "x=0\n")

    def make_zero(self):
        self.put(self.reader, "x='reader'\n")
        self.put(self.shared, "x=1\n")
        receipt = {**self.c, "adapter": self.loader["PACKAGE"], "version": "1.0.1"}
        self.put(self.loader["RECEIPT"], json.dumps(receipt))

    def run_plan(self, version="0.8.9", mlx="0.32.5"):
        return self.loader["compose"](self.root, self.d, version, "4515", {"mlx": mlx})

    def test_both_supported_starting_states_converge(self):
        _, expected, actions = self.run_plan()
        self.assertEqual(actions["7096"], "added")
        self.assertEqual(expected[self.added], b"z=3\n")
        self.make_zero()
        self.assertEqual(self.run_plan()[1], expected)
        self.put(self.shared, "x=1\ny=2\n")
        self.put(self.added, "z=2\n")
        original, actual, actions = self.run_plan()
        self.assertEqual(original[self.shared], b"x=1\ny=2\n")
        self.assertEqual(actual, expected)
        self.assertEqual(actions["7096"], "present")
        self.assertEqual((self.root / self.added).read_text(), "z=2\n")

    def test_native_pr_with_no_zero(self):
        expected = self.run_plan()[1]
        self.put(self.shared, "x=0\ny=2\n")
        self.put(self.added, "z=2\n")
        self.assertEqual(self.run_plan()[1], expected)

    def test_partial_pr_and_unrecognized_overlap(self):
        self.make_zero()
        self.put(self.added, "z=2\n")
        with self.assertRaisesRegex(self.loader["Stop"], "Partial"):
            self.run_plan()
        self.put(self.shared, "x=1\ny=3\n")
        with self.assertRaisesRegex(self.loader["Stop"], "Unexpected ZeroPruned"):
            self.run_plan()

    def test_reject_receipt_and_reader_drift(self):
        self.make_zero()
        self.put(self.reader, "x='drift'\n")
        with self.assertRaises(self.loader["Stop"]):
            self.run_plan()
        self.make_zero()
        self.put(self.loader["RECEIPT"], "{}")
        with self.assertRaises(self.loader["Stop"]):
            self.run_plan()

    def test_reject_stale_bytecode_and_existing_adapter(self):
        self.make_zero()
        cache = self.put("omlx/__pycache__/reader.cpython-311.pyc", "old")
        with self.assertRaisesRegex(self.loader["Stop"], "bytecode"):
            self.run_plan()
        cache.unlink()
        self.put(self.module, "pass")
        with self.assertRaisesRegex(self.loader["Stop"], "Existing Ling"):
            self.run_plan()

    def test_reject_version_or_library_drift(self):
        for options in ({"version": "0.8.10"}, {"mlx": "0.33.0"}):
            with self.assertRaises(self.loader["Stop"]):
                self.run_plan(**options)

    def test_reject_links_and_nonunique_edits(self):
        self.put(self.shared, "x=0\nx=0\n")
        with self.assertRaises(self.loader["Stop"]):
            self.run_plan()
        self.put(self.shared, "x=0\n")
        (self.root / self.added).symlink_to(self.root / self.shared)
        with self.assertRaisesRegex(self.loader["Stop"], "Unsafe"):
            self.run_plan()
