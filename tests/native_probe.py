"""Hardware probe. Run under the patched app's isolated omlx-cluster-python."""

import json
import sys
from pathlib import Path

from omlx._torch_stub import install

install()
import mlx.core as mx
from mlx.utils import tree_flatten
from omlx.admin.routes import _mtp_compat_for_model
from omlx.patches.bailing_moe_v3_vl import ling_dspark_weights
from omlx.patches.ling_jang import draft_config, native, target_config
from omlx.patches.ling_jang.kernels.jangt import prefill
from omlx.utils.model_loading import lightning_mtp_supported

mx.set_cache_limit(256 << 20)
mx.set_memory_limit(10 << 30)
mx.random.seed(7096)
app = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
assert Path(native.__file__).resolve().is_relative_to(app)
config = target_config(root)
draft_config(root)
assert lightning_mtp_supported(root) and not lightning_mtp_supported(
    root, automatic=True
)
assert _mtp_compat_for_model({"model_path": str(root)}) == (True, "")
assert ling_dspark_weights(root, config) == root / "dspark/dspark.safetensors"
assert "idx_x += uint(WM * WN * 32)" in prefill._EPI
print("App-local loader, manual Lightning MTP and draft selection passed")
model = native.construct(config)
expected = {k: v.shape for k, v in tree_flatten(model.parameters())}
assert len(expected) == 4275
types = {
    "BF16": mx.bfloat16,
    "F32": mx.float32,
    "F16": mx.float16,
    "I32": mx.int32,
    "U32": mx.uint32,
}
count = 0
for path in sorted(root.glob("model-*.safetensors")):
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    header.pop("__metadata__", None)
    count += len(header)
    raw = {
        k: mx.broadcast_to(mx.array(0, dtype=types[v["dtype"]]), v["shape"])
        for k, v in header.items()
    }
    for key, value in native.remap(model, raw).items():
        assert expected.pop(key) == value.shape, key
assert not expected and count == 4266
print("4266 stored tensors covered 4275 parameters, per shard")
# Access only the real head and embeddings. No materialization of the target MoE.
index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
for prefix, part in [
    ("lm_head.", model.lm_head),
    ("model.word_embeddings.", model.model.word_embeddings),
]:
    entries = {k: v for k, v in index.items() if k.startswith(prefix)}
    loaded = {}
    for name in set(entries.values()):
        weights = mx.load(str(root / name))
        loaded.update({k[len(prefix) :]: v for k, v in weights.items() if k in entries})
        del weights
    part.load_weights(list(loaded.items()), strict=True)
    mx.eval(part.parameters())
model.attach_dspark(root / "dspark")
assert model._omlx_dspark_decode_enabled and len(model.mtp.layers) == 3
context = (0.05 * mx.random.normal((1, 9, 3 * 4096))).astype(mx.bfloat16)
anchor = mx.array([[42]], mx.uint32)
cache = model.make_mtp_cache()
first, _ = model.dspark_forward(context, anchor, cache, draft_length=5)
repeat, _ = model.dspark_forward(
    context, anchor, model.make_mtp_cache(), draft_length=5
)
assert first.shape == (1, 5, 157184) and mx.all(mx.isfinite(first)).item()
assert mx.array_equal(first, repeat).item()
assert not any(k == "vmlx_engine" or k.startswith("vmlx_engine.") for k in sys.modules)
print(
    "Real 2-bit DSpark passed, deterministic fresh caches, no private runtime, peak GiB",
    round(mx.get_peak_memory() / 2**30, 2),
)
