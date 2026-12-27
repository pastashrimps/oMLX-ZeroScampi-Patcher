# SPDX-License-Identifier: Apache-2.0
"""Lossless storage for the two catalogued compact Scampi layouts.

The on-disk packed rows omit one all-zero guard word. Metal kernels must
only see the original padded stride. Only verified, inactive outlier arrays
may use a broadcast positive zero. The live columns at 67 and 69 stay intact.
"""

from __future__ import annotations

import re

LAYOUT = "scampi-guard-v1"
LAYOUT_V2 = "scampi-guard-v2"
PAIRS = (
    18,
    21,
    22,
    25,
    27,
    28,
    29,
    30,
    38,
    42,
    43,
    45,
    46,
    49,
    50,
    51,
    52,
    53,
    54,
    56,
    57,
    58,
    61,
    65,
    66,
    67,
    68,
    69,
)
DOWN3 = (18, 27, 43, 56)
# v2 restores layer 45 from the 3.14 checkpoint. These other 15 layers
# already had the desired precision and only change their storage.
_GATE3 = (8, 9, 10, 13, 17, 36)
_GATE25 = (12, 14, 20, 24, 41, 44, 48, 59, 64)
V2_LAYERS = tuple(sorted((*_GATE3, *_GATE25, 45)))
# Five layers use JANGH for the entire stack. Two have live gate/up outliers.
_NO_GATE_FOLD = (23, 31, 39, 47, 67, 69, 70)
_KEY = re.compile(
    r"model\.layers\.([0-9]+)\.mlp\.switch_mlp\.(gate|up|down)_proj\.(jt_packed|jt_wout)"
)


def shapes(key, layout=LAYOUT):
    """Return (disk, kernel) shapes, or None for unmodified tensors.

    Equal shapes identify full-sized inactive corrections folded only at load.
    """
    if layout not in (LAYOUT, LAYOUT_V2):
        raise ValueError(f"Unsupported Scampi layout: {layout}")
    match = _KEY.fullmatch(key)
    if not match:
        return None
    layer, kind, suffix = match.groups()
    layer = int(layer)
    v2 = layout == LAYOUT_V2
    extra = v2 and layer in V2_LAYERS
    if suffix == "jt_wout" and kind != "down":
        if not v2 or not 4 <= layer < 72 or layer in _NO_GATE_FOLD:
            return None
        target = (512, 1280, 1)
        return ((1,) if extra else target), target
    if layer not in PAIRS and not extra:
        return None
    if suffix == "jt_wout":
        return (1,), (512, 4096, 1)
    if kind == "down":
        down3 = layer in DOWN3 or (extra and layer != 45)
        count, width = 4096, 122 if down3 else 102
    elif extra:
        count, width = 1280, 386 if layer in _GATE3 else 322
    else:
        count, width = 1280, 258
    return (512, count, width - 1), (512, count, width)


def expanded_shape(key, dims, layout=LAYOUT):
    spec = shapes(key, layout)
    if spec is None:
        return dims
    if tuple(dims) != spec[0]:
        raise ValueError(f"Unexpected compact shape for {key}: {dims}")
    return spec[1]


def expand(weights, layout=LAYOUT):
    """Restore padding and verified empty corrections in a validated checkpoint."""
    import mlx.core as mx

    if layout not in (LAYOUT, LAYOUT_V2):
        raise ValueError(f"Unsupported Scampi layout: {layout}")
    out = dict(weights)
    for key, value in weights.items():
        if shapes(key, layout) is None:
            continue
        target = expanded_shape(key, value.shape, layout)
        if key.endswith(".jt_packed"):
            if value.dtype != mx.uint32:
                raise ValueError(f"Expected packed uint32: {key}")
            out[key] = mx.concatenate(
                (value, mx.zeros((*target[:-1], 1), dtype=mx.uint32)), axis=-1
            )
        else:
            cols = weights.get(key.removesuffix(".jt_wout") + ".jt_ocol")
            if (
                value.dtype != mx.float16
                or not mx.all(value.view(mx.uint16) == 0).item()
                or cols is None
                or tuple(cols.shape) != (512, 1)
                or cols.dtype != mx.int32
                or not mx.all(cols == -1).item()
            ):
                raise ValueError(f"Invalid inactive correction: {key}")
            # A slice of a large correction keeps its entire allocation alive.
            zero = value if value.shape == (1,) else mx.zeros((1,), dtype=mx.float16)
            out[key] = mx.broadcast_to(zero, target)
    return out
