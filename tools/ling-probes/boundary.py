from probe import maketarget, bh, mx
from draftproof import selective, finite, Packed
from blockproof import remap

mx.random.seed(7096)
m = maketarget()
i = 7
layer = m.layers[i]
prefix = f"model.layers.{i}."
w = remap(m, selective(prefix))
layer.load_weights([(k[len(prefix) :], v) for k, v in w.items()], strict=True)
object.__setattr__(layer.mlp, "__class__", Packed)
layer.eval()
mx.eval(layer.parameters())
indexer = layer.attention.indexer
boundary = (indexer.budget + 1) * indexer.ratio
assert boundary == 2052
print("first sparse position", boundary)
x = (mx.random.normal((1, 2064, 4096)) * 0.1).astype(mx.bfloat16)


def run(x, c, start, verify=False):
    mask = bh.create_attention_mask(x, c, return_array=True)
    out = layer(
        x, mask, c, offset=start, rotary=start, n_confirmed=int(verify), verify=verify
    )
    mx.eval(out)
    assert finite(out)
    return out


a, b = m.make_cache()[i], m.make_cache()[i]
for j in range(0, 2048, 512):
    u = run(x[:, j : j + 512], a, j)
    v = run(x[:, j : j + 512], b, j)
    assert mx.array_equal(u, v).item()
for j in (2048, 2053, 2058):
    u = mx.concatenate([run(x[:, k : k + 1], a, k) for k in range(j, j + 5)], axis=1)
    v = run(x[:, j : j + 5], b, j, True)
    delta = u.astype(mx.float32) - v.astype(mx.float32)
    print(
        "prefix",
        j,
        "five-row verification exactly equal",
        mx.array_equal(u, v).item(),
        "max abs error",
        mx.max(mx.abs(delta)).item(),
        "peak GiB",
        round(mx.get_peak_memory() / 2**30, 3),
    )
    assert mx.array_equal(u, v).item()
