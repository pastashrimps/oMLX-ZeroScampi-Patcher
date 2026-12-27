"""Check the two compact Scampi formats without importing MLX."""

import importlib.util
import unittest

import build


class CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "compact", build.ROOT / "adapters/ling_jang/compact.py"
        )
        cls.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.api)

    def test_inventory(self):
        api = self.api
        self.assertEqual(len(set(api.PAIRS)), 28)
        self.assertEqual(set(api.DOWN3), {18, 27, 43, 56})
        count = saved = 0
        for i in range(4, 72):
            for side in ("gate", "up", "down"):
                for suffix in ("jt_packed", "jt_wout", "jt_ocol", "jt_scale", "jt_su"):
                    name = f"model.layers.{i}.mlp.switch_mlp.{side}_proj.{suffix}"
                    result = api.shapes(name)
                    if i not in api.PAIRS or not (
                        suffix == "jt_packed"
                        or (side == "down" and suffix == "jt_wout")
                    ):
                        self.assertIsNone(result)
                        continue
                    count += 1
                    disk, memory = result
                    self.assertEqual(api.expanded_shape(name, disk), memory)
                    if suffix == "jt_wout":
                        self.assertEqual(disk, (1,))
                        self.assertEqual(memory, (512, 4096, 1))
                        saved += 512 * 4096 * 2 - 2
                    else:
                        self.assertEqual(disk[:2], memory[:2])
                        self.assertEqual(disk[-1] + 1, memory[-1])
                        self.assertEqual(
                            disk[-1],
                            (121 if i in api.DOWN3 else 101) if side == "down" else 257,
                        )
                        saved += 512 * disk[1] * 4
                    with self.assertRaises(ValueError):
                        api.expanded_shape(name, memory)
        self.assertEqual(count, 112)
        self.assertEqual(saved, 28 * (17 * 2**20 - 2))

    def test_only_model_keys_are_expanded(self):
        for key in (
            "dspark.layers.18.mlp.switch_mlp.gate_proj.jt_packed",
            "model.layers.18.mlp.shared_experts.gate_proj.jt_packed",
            "model.layers.18.mlp.switch_mlp.gate_proj.jt_packed.extra",
            "model.layers.67.mlp.switch_mlp.gate_proj.jt_wout",
            "model.layers.69.mlp.switch_mlp.up_proj.jt_wout",
        ):
            for layout in (self.api.LAYOUT, self.api.LAYOUT_V2):
                self.assertIsNone(self.api.shapes(key, layout))
                self.assertEqual(self.api.expanded_shape(key, (1, 2), layout), (1, 2))

    def test_l45_layout(self):
        api = self.api
        full = {8, 9, 10, 13, 17, 36}
        restored = {12, 14, 20, 24, 41, 44, 45, 48, 59, 64}
        self.assertEqual(set(api.V2_LAYERS), full | restored)
        packed = scalar = folded = 0
        for i in range(72):
            for side in ("gate", "up", "down"):
                name = f"model.layers.{i}.mlp.switch_mlp.{side}_proj."
                rows = 4096 if side == "down" else 1280
                key = name + "jt_packed"
                if i not in api.V2_LAYERS:
                    self.assertEqual(api.shapes(key, api.LAYOUT_V2), api.shapes(key))
                else:
                    if side == "down":
                        width = 102 if i == 45 else 122
                    else:
                        width = 386 if i in full else 322
                    self.assertEqual(
                        api.shapes(key, api.LAYOUT_V2),
                        ((512, rows, width - 1), (512, rows, width)),
                    )
                if api.shapes(key, api.LAYOUT_V2):
                    packed += 1
                key = name + "jt_wout"
                shape = api.shapes(key, api.LAYOUT_V2)
                if i in api.V2_LAYERS or (i in api.PAIRS and side == "down"):
                    self.assertEqual(shape, ((1,), (512, rows, 1)))
                    scalar += 1
                elif (
                    side != "down" and i >= 4 and i not in (23, 31, 39, 47, 67, 69, 70)
                ):
                    self.assertEqual(shape, ((512, 1280, 1),) * 2)
                    folded += 1
                else:
                    self.assertIsNone(shape)
        self.assertEqual((packed, scalar, folded), (129, 75, 90))

    def test_reject_layout_mixups(self):
        api = self.api
        gate = "model.layers.45.mlp.switch_mlp.gate_proj.jt_packed"
        for width, expected, layout in (
            (257, 258, api.LAYOUT),
            (321, 322, api.LAYOUT_V2),
        ):
            self.assertEqual(
                api.expanded_shape(gate, (512, 1280, width), layout),
                (512, 1280, expected),
            )
            for wrong in (257, 321, 322, 258):
                if wrong != width:
                    with self.assertRaises(ValueError):
                        api.expanded_shape(gate, (512, 1280, wrong), layout)
        with self.assertRaises(ValueError):
            api.shapes(gate, "scampi-guard-v3")
        with self.assertRaises(ValueError):
            api.expanded_shape(
                gate.replace("jt_packed", "jt_wout"), (512, 1280, 1), api.LAYOUT_V2
            )
        with self.assertRaises(ValueError):
            api.expanded_shape(
                "model.layers.4.mlp.switch_mlp.up_proj.jt_wout", (1,), api.LAYOUT_V2
            )
