import sys, json, struct, collections, math
from pathlib import Path
from omlx._torch_stub import install

install()
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from omlx.patches.bailing_moe_v3_vl.model import Model, ModelArgs, bailing_hybrid as bh
from omlx.patches.bailing_hybrid import dspark
from omlx.patches.bailing_moe_v3_vl import ling_dspark_weights
from vmlx_engine.jangt.switch import JTMixedSwitchGLU

__all__ = ["bh", "dspark", "mx", "root", "cfg", "text", "maketarget", "sub", "read"]

mx.set_cache_limit(256 << 20)
mx.set_memory_limit(12 << 30)
root = Path(sys.argv[-1])
cfg = json.loads((root / "config.json").read_text())
text = cfg["text_config"]
q = cfg["quantization"]
sc = json.loads((root / "dspark" / "dspark_config.json").read_text())


def read(fn):
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert 0 < n <= (32 << 20)
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    last = 0
    for k, s in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        a, b = s["data_offsets"]
        assert (
            last == a
            and b - a
            == math.prod(s["shape"])
            * int("".join(filter(str.isdigit, s["dtype"])))
            // 8
        )
        last = b
    assert last + n + 8 == fn.stat().st_size
    return h


def get_headers():
    allh = {}
    ix = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    for fn in sorted(root.glob("model-*.safetensors")):
        h = read(fn)
        assert not allh.keys() & h.keys()
        assert all(ix[k] == fn.name for k in h)
        allh.update(h)
    assert allh.keys() == ix.keys()
    return allh


def sub(layer, i, draft=False):
    prefix = (
        f"dspark.layers.{i}.mlp.experts."
        if draft
        else f"model.layers.{i}.mlp.switch_mlp."
    )
    meta = sc if draft else cfg
    qs = meta["quantization"]
    o = meta["jangt"]["outlier_columns"]
    assert qs[prefix + "gate_proj"] == qs[prefix + "up_proj"]
    n = cfg["dspark_config"]["num_experts"] if draft else text["num_experts"]
    lim = 0 if draft else text["expert_swiglu_limit_list"][i]
    layer.mlp.switch_mlp = JTMixedSwitchGLU(
        text["hidden_size"],
        text["moe_intermediate_size"],
        n,
        qs[prefix + "gate_proj"],
        qs[prefix + "down_proj"],
        o.get(prefix + "gate_proj", 0),
        o.get(prefix + "down_proj", 0),
        lim,
        "bailing" if lim > 0 else "silu",
    )


def maketarget():
    model = Model(ModelArgs.from_dict(cfg))
    for i in range(4, len(model.layers)):
        sub(model.layers[i], i)
    affine = {
        k.replace("linear_proj.", "linear_proj.layers."): v
        for k, v in q.items()
        if isinstance(v, dict) and v.get("mode") == "affine"
    }
    hit = set()

    def select(k, module):
        if k not in affine:
            return False
        hit.add(k)
        return affine[k]

    nn.quantize(model, group_size=64, bits=8, class_predicate=select)
    print(
        "Affine entries",
        len(affine),
        "connected",
        len(hit),
        "missing",
        list(affine.keys() - hit)[:5],
    )
    assert len(affine) == 761 and hit == affine.keys()
    model.eval()
    return model


def compare(model, w):
    parameter = {k: tuple(v.shape) for k, v in tree_flatten(model.parameters())}
    actual = {k: tuple(v.shape) for k, v in w.items()}
    for title, group in [
        ("extra", actual.keys() - parameter.keys()),
        ("missing", parameter.keys() - actual.keys()),
        (
            "shape",
            {k for k in parameter.keys() & actual.keys() if parameter[k] != actual[k]},
        ),
    ]:
        print(
            title,
            len(group),
            [(k, parameter.get(k), actual.get(k)) for k in sorted(group)[:5]],
        )
    print(
        "named tensors",
        len(parameter),
        "covered",
        sum(parameter.get(k) == v for k, v in actual.items()),
    )
    return parameter == actual


if __name__ == "__main__":
    head = get_headers()
    draft_head = read(root / "dspark/dspark.safetensors")
    print(
        "real headers",
        len(head),
        len(draft_head),
        "stock DSpark detection",
        ling_dspark_weights(root, cfg),
    )
    print("real dtypes", dict(collections.Counter(s["dtype"] for s in head.values())))
    m = maketarget()
    ts = {
        "F32": mx.float32,
        "F16": mx.float16,
        "BF16": mx.bfloat16,
        "I32": mx.int32,
        "U32": mx.uint32,
    }
    w = m.sanitize(
        {
            k: mx.broadcast_to(mx.array(0, dtype=ts[v["dtype"]]), v["shape"])
            for k, v in head.items()
        }
    )
    print("stock sanitize after packed switches")
    compare(m, w)
    for key in list(w):
        if key.endswith(".attention.embed_q.weight") or key.endswith(
            ".attention.unembed_out.weight"
        ):
            dst = key.replace(".embed_q.weight", ".w_kc").replace(
                ".unembed_out.weight", ".w_vc"
            )
            w[dst] = w.pop(key).swapaxes(-1, -2)
    print("after mapping compressed attention")
    match = compare(m, w)
    print("all matched", match)
    assert match and len(head) == 4266 and len(draft_head) == 100
    print("memory", mx.get_peak_memory() / 2**30)
