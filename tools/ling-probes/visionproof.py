from probe import maketarget, root, text, cfg, mx
from draftproof import selective, finite
from PIL import Image
from omlx.patches.bailing_moe_v3_vl import vlm

m = maketarget()
for prefix, after, mod in [
    ("model.visual.", "model.visual.", m.model.visual),
    ("linear_proj.", "linear_proj.", m.linear_proj),
    ("model.word_embeddings.", "model.word_embeddings.", m.model.word_embeddings),
]:
    w = m.sanitize(selective(prefix))
    assert all(k.startswith(after) for k in w)
    mod.load_weights([(k[len(after) :], v) for k, v in w.items()], strict=True)
    mx.eval(mod.parameters())
    print(prefix, len(w), "tensors loaded strictly")
vlm._register_mlx_vlm()
proc = vlm.load_processor(root, True, eos_token_ids=text["eos_token_id"])
assert isinstance(proc, vlm.Processor)


def imagesample(color):
    img = Image.new("RGB", (128, 128), color)
    data = proc(
        text="<|vision_start|><|image_pad|><|vision_end|>What color?",
        images=[img],
        return_tensors="np",
    )
    ids = mx.array(data["input_ids"])
    grid = mx.array(data["image_grid_thw"])
    px = mx.array(data["pixel_values"])
    mm = m.get_input_embeddings(input_ids=ids, pixel_values=px, image_grid_thw=grid)
    embed = mm.inputs_embeds
    assert finite(embed)
    assert mm.position_ids.shape == (3, 1, ids.shape[-1])
    print("vision grid", grid.tolist(), "tokens", ids.shape, "embedding", embed.shape)
    return ids, embed


a, x = imagesample((255, 0, 0))
b, y = imagesample((0, 0, 255))
assert mx.array_equal(a, b).item()
changed = mx.any(x != y, axis=-1)
is_img = a == cfg["image_token_id"]
assert mx.array_equal(changed, is_img).item() and mx.any(changed).item()
print(
    "changed image embeddings only",
    mx.sum(changed).item(),
    "peak GiB",
    mx.get_peak_memory() / 2**30,
)
