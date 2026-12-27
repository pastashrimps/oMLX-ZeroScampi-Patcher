import json, struct
from probe import maketarget, bh, text, root, cfg, dspark, sub, mx, read
from unittest.mock import patch
import numpy as np
from vmlx_engine.jangt import prefill

# Apply the local launcher's known correction only inside this test process.
assert prefill._EPI.count("idx_x += 128u") == 1
prefill._EPI = prefill._EPI.replace("idx_x += 128u", "idx_x += uint(WM * WN * 32)")
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def selective(prefix):
    # Only materialize parameters for the requested module, never the entire checkpoint.
    names = {k: v for k, v in index.items() if k.startswith(prefix)}
    out = {}
    for name in sorted(set(names.values())):
        fn = root / name
        h = read(fn)
        with open(fn, "rb") as f:
            off = 8 + struct.unpack("<Q", f.read(8))[0]
        for k, n in names.items():
            if n != name:
                continue
            d = h[k]
            dtype = {
                "U32": "<u4",
                "I32": "<i4",
                "F16": "<f2",
                "F32": "<f4",
                "BF16": "<u2",
            }[d["dtype"]]
            a = np.memmap(
                fn,
                mode="r",
                offset=off + d["data_offsets"][0],
                shape=tuple(d["shape"]),
                dtype=dtype,
            )
            out[k] = mx.array(a)
            if d["dtype"] == "BF16":
                out[k] = out[k].view(mx.bfloat16)
            del a
    return out


class Packed(bh.SparseMoeBlock):
    def __call__(self, x, *, verify=False):
        if verify:
            pairs = [self.gate(t) for t in mx.split(x, x.shape[1], axis=1)]
            idx, weight = (mx.concatenate(p, axis=1) for p in zip(*pairs))
        else:
            idx, weight = self.gate(x)
        out = self.switch_mlp.routed(x, idx, weight, force_decode=verify)
        if self.shared_experts is not None:
            out = out + self.shared_experts(x, verify=verify)
        return out


def packed_load(layer, args, weights, i):
    pre = f"layers.{i}."
    sub(layer, i, True)
    object.__setattr__(layer.mlp, "__class__", Packed)
    layer.mlp.gate.fp32_router = True
    params = {
        k[len(pre) :]
        .replace("mlp.experts.", "mlp.switch_mlp.")
        .replace("mlp.gate.weight", "mlp.gate.gate_proj.weight"): v
        for k, v in weights.items()
        if k.startswith(pre)
    }
    kv = params.pop("attention.kv_b_proj.weight").reshape(
        args.num_attention_heads, -1, args.kv_lora_rank
    )
    k, v = mx.split(kv, [args.qk_nope_head_dim], axis=1)
    params["attention.embed_q.weight"] = mx.contiguous(k.swapaxes(1, 2))
    params["attention.unembed_out.weight"] = mx.contiguous(v)
    layer.load_weights(list(params.items()), strict=True)
    layer.eval()
    mx.eval(layer.parameters())
    print(
        "native draft layer",
        i,
        "packed tensors",
        sum("jt_" in k for k in params),
        "strict loaded",
    )


def getdraft(m):
    for key, mod in [
        ("lm_head.", m.lm_head),
        ("model.word_embeddings.", m.model.word_embeddings),
    ]:
        mod.load_weights(
            [(k[len(key) :], v) for k, v in selective(key).items()], strict=True
        )
        mx.eval(mod.parameters())
    draft = cfg["dspark_config"]
    a = bh.ModelArgs.from_dict({**text, **draft, "index_compress_ratio": 1})
    raw = mx.load(str(root / "dspark/dspark.safetensors"))
    assert len(raw) == 100
    weights = {k.removeprefix("dspark."): v for k, v in raw.items()}
    # The native constructor creates context caches and supplies the tree, vocabulary and proposal APIs.
    with patch.object(dspark, "_load_layer", packed_load):
        out = dspark._Drafter(m, a, draft, weights)
    return out


def finite(x):
    return bool(mx.all(mx.isfinite(x)).item())


def test():
    mx.random.seed(7096)
    m = maketarget()
    d = getdraft(m)
    ctx = (0.05 * mx.random.normal((1, 9, 3 * 4096))).astype(mx.bfloat16)
    anchor = mx.array([[42]], mx.uint32)
    cache = d.make_cache()
    logits, hidden = d.forward(ctx, anchor, cache, 5)
    markov, _ = d.markov(anchor)
    mx.eval(logits, hidden, markov)
    print(
        "native outputs",
        logits.shape,
        hidden.shape,
        markov.shape,
        "finite",
        *[finite(v) for v in (logits, hidden, markov)],
    )
    assert logits.shape == (1, 5, 157184) and all(
        finite(v) for v in [logits, hidden, markov]
    )
    logits2, h = d.forward(ctx[:, :2], anchor, cache, 2)
    mx.eval(logits2)
    assert finite(logits2) and all(t.offset == 11 for t in cache)
    fresh = d.make_cache()
    repeat, _ = d.forward(ctx, anchor, fresh, 5)
    print(
        "fresh cache repeat",
        mx.array_equal(logits, repeat).item(),
        "offsets",
        [t.offset for t in cache],
        [t.offset for t in fresh],
    )
    assert mx.array_equal(logits, repeat).item()
    print("MLX peak GiB", mx.get_peak_memory() / 2**30)


if __name__ == "__main__":
    test()
