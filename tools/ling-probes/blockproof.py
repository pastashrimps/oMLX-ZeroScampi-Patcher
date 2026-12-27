import gc
from probe import maketarget, bh, mx
from draftproof import selective, finite, Packed


def remap(m, raw):
    w = m.sanitize(raw)
    for k in list(w):
        if k.endswith((".attention.embed_q.weight", ".attention.unembed_out.weight")):
            p = k.replace(".embed_q.weight", ".w_kc").replace(
                ".unembed_out.weight", ".w_vc"
            )
            w[p] = mx.contiguous(w.pop(k).swapaxes(-1, -2))
    return w


def one(i):
    mx.random.seed(7096 + i)
    m = maketarget()
    layer = m.layers[i]
    pre = f"model.layers.{i}."
    w = remap(m, selective(pre))
    layer.load_weights([(k[len(pre) :], v) for k, v in w.items()], strict=True)
    object.__setattr__(layer.mlp, "__class__", Packed)
    layer.eval()
    mx.eval(layer.parameters())
    print(
        "layer",
        i,
        "CSA" if layer.is_global else "KDA",
        "loaded",
        len(w),
        "components",
        layer.mlp.switch_mlp.gu_fmt,
        layer.mlp.switch_mlp.dn_fmt,
    )
    x = (mx.random.normal((1, 133, 4096)) * 0.1).astype(mx.bfloat16)

    def run(x, cache, offset, verify=False):
        mask = (
            bh.create_attention_mask(x, cache, return_array=True)
            if layer.is_global
            else bh.create_ssm_mask(x, cache)
        )
        out = layer(
            x,
            mask,
            cache,
            offset=offset,
            rotary=offset,
            n_confirmed=int(verify),
            verify=verify,
        )
        mx.eval(out)
        assert finite(out)
        return out

    a, b = m.make_cache()[i], m.make_cache()[i]
    warm_a = run(x[:, :128], a, 0)
    warm_b = run(x[:, :128], b, 0)
    serial = mx.concatenate(
        [run(x[:, 128 + j : 129 + j], a, 128 + j) for j in range(5)], 1
    )
    block = run(x[:, 128:], b, 128, True)
    delta = block.astype(mx.float32) - serial.astype(mx.float32)
    print(
        "layer",
        i,
        "128-token repeated prefill exactly equal",
        mx.array_equal(warm_a, warm_b).item(),
        "5-row verify equals serial",
        mx.array_equal(serial, block).item(),
        "relative L2",
        mx.sqrt(mx.sum(delta * delta) / mx.sum(serial.astype(mx.float32) ** 2)).item(),
        "peak GiB",
        round(mx.get_peak_memory() / 2**30, 3),
    )
    assert mx.array_equal(warm_a, warm_b).item()
    assert mx.array_equal(serial, block).item()


if __name__ == "__main__":
    for i in (7, 67, 69, 4):
        one(i)
        gc.collect()
        mx.clear_cache()
