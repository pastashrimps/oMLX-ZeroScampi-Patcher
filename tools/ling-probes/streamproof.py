from pathlib import Path
import gc, json
from probe import maketarget, bh, root, mx
from draftproof import selective, finite, getdraft, Packed
from blockproof import remap
from types import SimpleNamespace
from transformers import AutoTokenizer
import time

start = time.monotonic()
tok = AutoTokenizer.from_pretrained(
    str(root), local_files_only=True, trust_remote_code=False
)
messages = [{"role": "user", "content": "What is 17 + 25? Reply with just the number."}]
rendered = tok.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
ids = tok.encode(rendered, add_special_tokens=False)
tail = tok.encode("42<|role_end|> A longer test", add_special_tokens=False)[:5]
assert len(tail) == 5
print(
    "prefix length",
    len(ids),
    "teacher forced continuation",
    tail,
    repr(tok.decode(tail)),
)
m = maketarget()


def getmod(key, mod):
    mod.load_weights(
        [(k[len(key) :], v) for k, v in selective(key).items()], strict=True
    )
    mx.eval(mod.parameters())


getmod("model.word_embeddings.", m.model.word_embeddings)
getmod("model.norm.", m.model.norm)
getmod("lm_head.", m.lm_head)
warm = m.model.word_embeddings(mx.array([ids], mx.uint32))
serial = m.model.word_embeddings(mx.array([tail], mx.uint32))
verify = serial
a = m.make_cache()
b = m.make_cache()
mx.eval(warm, serial)
taps = []
N = len(ids)


def run(layer, x, cache, offset, do_verify=False):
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
        n_confirmed=int(do_verify),
        verify=do_verify,
    )
    mx.eval(out)
    assert finite(out)
    return out


def step(i, entry, prior, seq, ver):
    prefix = f"model.layers.{i}."
    w = remap(m, selective(prefix))
    entry.load_weights([(k[len(prefix) :], v) for k, v in w.items()], strict=True)
    if i >= 4:
        object.__setattr__(entry.mlp, "__class__", Packed)
    entry.eval()
    mx.eval(entry.parameters())
    out = run(entry, prior, a[i], 0)
    assert mx.array_equal(out, run(entry, prior, b[i], 0)).item(), "warmup differs"
    v = run(entry, ver, b[i], N, True)
    single = [run(entry, seq[:, j : j + 1], a[i], N + j) for j in range(5)]
    s = mx.concatenate(single, axis=1)
    mx.eval(s)
    dummy = SimpleNamespace(model=SimpleNamespace(layers=[entry]))
    assert bh.Model.mtp_partial_rollback(dummy, [b[i]], 2, 4)
    replay = run(entry, seq[:, 3:4], b[i], N + 3)
    return (
        out,
        s,
        v,
        mx.array_equal(replay, single[3]).item(),
        mx.array_equal(s, v).item(),
    )


rollback_misses = []
verify_misses = []
for i in range(72):
    warm, serial, verify, rok, vok = step(i, m.model.layers[i], warm, serial, verify)
    if not rok:
        rollback_misses.append(i)
    if not vok:
        verify_misses.append(i)
    if i in (55, 63, 71):
        taps.append(warm)
    m.model.layers[i] = None
    a[i] = None
    b[i] = None
    gc.collect()
    mx.clear_cache()
    if i % 8 == 7 or i == 0 or (not vok and len(verify_misses) < 3):
        print(
            "finished",
            i + 1,
            "serial/verify differences",
            len(verify_misses),
            "rollback differences",
            len(rollback_misses),
            "peak",
            round(mx.get_peak_memory() / 2**30, 3),
            "seconds",
            round(time.monotonic() - start, 1),
        )
pref = m.lm_head(m.model.norm(warm[:, -1:]))
ls = mx.concatenate(
    [m.lm_head(m.model.norm(serial[:, t : t + 1])) for t in range(5)], 1
)
lv = m._logits(m.model.norm(verify), verify=True)
mx.eval(pref, ls, lv)
anchor = mx.argmax(pref, axis=-1).astype(mx.uint32)
pred = [anchor.item()] + mx.argmax(ls, axis=-1).tolist()[0]
print(
    "next-token predictions", pred, "given teacher-forced rows", repr(tok.decode(pred))
)
print(
    "whole logit match",
    mx.array_equal(ls, lv).item(),
    "greedy match",
    mx.array_equal(mx.argmax(ls, axis=-1), mx.argmax(lv, axis=-1)).item(),
)
print("differences by layer", verify_misses, rollback_misses)
m.model.layers[0] = bh.DecoderLayer(m.args, 0)
d = getdraft(m)
features = mx.concatenate(taps, axis=-1)
proposals, hidden = d.forward(features, anchor, d.make_cache(), 5)
assert finite(proposals) and finite(hidden)
seq = []
prev = anchor.reshape(1)
for i in range(5):
    bias, _ = d.markov(prev)
    prev = mx.argmax(proposals[:, i] + bias, axis=-1).astype(mx.uint32)
    seq.append(prev.item())
print(
    "real hidden taps",
    features.shape,
    "draft IDs",
    seq,
    "with anchor",
    repr(tok.decode([anchor.item()] + seq)),
)
print("MLX peak GiB", mx.get_peak_memory() / 2**30, "elapsed", time.monotonic() - start)
result = {
    "prompt": messages[0]["content"],
    "prompt_tokens": N,
    "forced_ids": tail,
    "serial_top_ids": pred,
    "anchor_and_draft_ids": [anchor.item()] + seq,
    "logits_identical": mx.array_equal(ls, lv).item(),
    "layer_mismatches": verify_misses,
    "rollback_mismatches": rollback_misses,
    "peak_gib": mx.get_peak_memory() / 2**30,
}
Path("stream.json").write_text(json.dumps(result, indent=2))
assert not verify_misses and not rollback_misses and result["logits_identical"]
assert pred[:3] == tail[:3] and [anchor.item()] + seq[:2] == tail[:3]
