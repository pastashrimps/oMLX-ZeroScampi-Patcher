# SPDX-License-Identifier: Apache-2.0
"""Scampi loader. Only model-local modules change. oMLX owns the engine and caches."""

import gc
import logging
from copy import deepcopy
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.generate import wired_limit

from ..bailing_hybrid import dspark
from ..bailing_moe_v3_vl.model import Model, ModelArgs, bailing_hybrid
from . import DRAFT, TARGET_SHARDS, draft_config, target_config
from .compact import LAYOUT, LAYOUT_V2, expand
from .kernels.jangt.switch import JTMixedSwitchGLU

log = logging.getLogger(__name__)


class PackedExperts(nn.Module):
    """Reuse Ling's trained router and shared expert. JANG returns a weighted sum."""

    def __init__(self, original, switch, *, draft):
        super().__init__()
        self.gate = original.gate
        if draft:
            self.gate.fp32_router = True
        self.shared_experts = original.shared_experts
        self.num_experts_per_tok = original.num_experts_per_tok
        self.switch_mlp = switch

    def __call__(self, x, *, verify=False):
        if verify:
            pairs = [self.gate(row) for row in mx.split(x, x.shape[1], axis=1)]
            indices, scores = (mx.concatenate(group, axis=1) for group in zip(*pairs))
        else:
            indices, scores = self.gate(x)
        result = self.switch_mlp.routed(x, indices, scores, force_decode=verify)
        if self.shared_experts is not None:
            result = result + self.shared_experts(x, verify=verify)
        return result


def _install(layer, index, config, sidecar=None):
    draft = sidecar is not None
    text = config["text_config"]
    meta = sidecar if draft else config
    spec = config["dspark_config"] if draft else text
    prefix = (
        f"dspark.layers.{index}.mlp.experts."
        if draft
        else f"model.layers.{index}.mlp.switch_mlp."
    )
    quant = meta["quantization"]
    columns = meta["jangt"]["outlier_columns"]
    gate, down = prefix + "gate_proj", prefix + "down_proj"
    if quant[gate] != quant[prefix + "up_proj"] or columns.get(gate, 0) != columns.get(
        prefix + "up_proj", 0
    ):
        raise ValueError(f"Incompatible gate and up projections in {prefix}")
    limit = 0 if draft else text["expert_swiglu_limit_list"][index]
    switch = JTMixedSwitchGLU(
        text["hidden_size"],
        text["moe_intermediate_size"],
        spec["num_experts"],
        quant[gate],
        quant[down],
        columns.get(gate, 0),
        columns.get(down, 0),
        limit,
        "bailing" if limit else "silu",
    )
    layer.mlp = PackedExperts(layer.mlp, switch, draft=draft)


def construct(config):
    model = Model(ModelArgs.from_dict(deepcopy(config)))
    for i in range(config["text_config"]["first_k_dense_replace"], len(model.layers)):
        _install(model.layers[i], i, config)
    affine = {
        k.replace("linear_proj.", "linear_proj.layers."): v
        for k, v in config["quantization"].items()
        if isinstance(v, dict) and v.get("mode") == "affine"
    }
    applied = set()

    def select(name, module):
        if name not in affine:
            return False
        applied.add(name)
        return affine[name]

    nn.quantize(model, group_size=64, bits=8, class_predicate=select)
    if len(affine) != 761 or applied != affine.keys():
        raise ValueError(
            "Scampi affine quantization map does not match the installed model"
        )
    storage = config.get("local_build", {}).get("scampi_storage")
    if storage not in (None, LAYOUT, LAYOUT_V2):
        raise ValueError("Unsupported Scampi storage format")
    model._scampi_compact = storage is not None
    model._scampi_layout = storage
    model._ling_jang = True
    model.eval()
    return model


def remap(model, raw):
    if model._scampi_compact:
        raw = expand(raw, model._scampi_layout)
    weights = model.sanitize(raw)
    # Only the compressed target uses transposed w_kc and w_vc.
    for name in list(weights):
        if name.endswith(
            (".attention.embed_q.weight", ".attention.unembed_out.weight")
        ):
            dest = name.replace(".embed_q.weight", ".w_kc").replace(
                ".unembed_out.weight", ".w_vc"
            )
            if dest in weights:
                raise ValueError(f"Duplicate compressed attention weight: {dest}")
            weights[dest] = mx.contiguous(weights.pop(name).swapaxes(-1, -2))
    return weights


def _load_shard(model, remaining, path):
    weights = remap(model, mx.load(str(path)))
    for name, value in weights.items():
        if remaining.pop(name, None) != tuple(value.shape):
            raise ValueError(
                f"Unexpected, duplicate or wrong-shaped Ling tensor: {name}"
            )
    # strict=False is per shard. We enforce one exact match per parameter globally.
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(weights)
    anchor = max(weights.values(), key=lambda a: a.nbytes)
    mx.eval(mx.sum(anchor.reshape(-1)[:32].astype(mx.float32)))


def load_target(path):
    root = Path(path).resolve(strict=True)
    cfg = target_config(root)
    from ..mlx_lm_mtp import is_mtp_active

    if is_mtp_active():
        draft_config(root)
    model = construct(cfg)
    # Match oMLX's DeepSeek V4.1 resident loader. During the long load,
    # compressed memory can otherwise spike before BatchGenerator starts.
    # MLX-LM restores the previous process limit on success or exception.
    with wired_limit(model):
        _materialize(model, root)
    return model, cfg


def _materialize(model, root):
    remaining = {k: tuple(v.shape) for k, v in tree_flatten(model.parameters())}
    if len(remaining) != 4275:
        raise ValueError("Unexpected native Ling parameter count")
    for i, name in enumerate(TARGET_SHARDS, 1):
        _load_shard(model, remaining, root / name)
        if i % 10 == 0:
            mx.clear_cache()
            log.info(
                "Ling JANGHT loaded %d/%d shards (%.2f GiB active)",
                i,
                len(TARGET_SHARDS),
                mx.get_active_memory() / 2**30,
            )
    if remaining:
        raise ValueError(f"Missing Ling tensor: {next(iter(remaining))}")
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    log.info("Ling JANGHT target ready, 4275 native parameters")


def load_draft(path, model):
    root = Path(path).parent.resolve(strict=True)
    cfg, sidecar = draft_config(root)
    draft = cfg["dspark_config"]
    args = bailing_hybrid.ModelArgs.from_dict(
        {**cfg["text_config"], **draft, "index_compress_ratio": 1}
    )
    raw = mx.load(str(root / DRAFT))
    if len(raw) != 100 or not all(k.startswith("dspark.") for k in raw):
        raise ValueError("Incomplete Ling DSpark JANGT namespace")
    weights = {k.removeprefix("dspark."): v for k, v in raw.items()}

    def load_layer(layer, args, weights, i):
        _install(layer, i, cfg, sidecar)
        prefix = f"layers.{i}."
        params = {
            k[len(prefix) :]
            .replace("mlp.experts.", "mlp.switch_mlp.")
            .replace("mlp.gate.weight", "mlp.gate.gate_proj.weight"): v
            for k, v in weights.items()
            if k.startswith(prefix)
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

    out = dspark._Drafter(model, args, draft, weights, load_layer=load_layer)
    log.info("Ling DSpark JANGT 2-bit ready, 3 draft layers and 100 tensors")
    return out
