# Native Ling 3.3 in oMLX

The combined patcher includes a native adapter for Scampi 3.00 L45, Scampi 3.00 and both exact 3.14 configurations. It targets oMLX 0.8.9 build 4515, MLX 0.32.5 and [PR #7096 at ecb187e8](https://github.com/jundot/omlx/pull/7096). See the [resident server results](validation.md) for full-model checks, speed and memory use.

## How it works

Run the patcher once for a qualified oMLX build. Open the verified oMLX app and select the existing Ling model in the usual model list. With **Lightning MTP** off, the target loads alone. With it on, reload the model to attach the local 2-bit draft. Both modes use the ordinary dashboard, API address, authentication and model pool. The patcher's job ends before the server starts.

## Checkpoint selection

The adapter selects one catalog by the complete configuration digest before reading the weights. It accepts the original Option A 3.14 configuration and the distributed 3.14 configuration, which differs only in `local_build.name`. The other 80 catalog entries are identical. The two compact checkpoints each have their own catalog. A mixture of old configuration and new shard headers fails validation. An arbitrary directory with a similar name cannot activate the adapter.

All three targets retain 68 routed layers, the same routing weights and the same three-layer 2-bit DSpark. Each routed layer has a gate, up and down projection. The table counts their 204 expert stacks by precision. Stored bits per parameter (BPW) use target tensor bytes only. The weight file sizes include headers and DSpark.

| Scampi target | 2-bit | 2.5-bit | 3-bit | 4-bit | Stored BPW | Weight files |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.00 L45 | 54 | 44 | 71 | 35 | 2.999965 | 199.303 GiB |
| 3.00 | 56 | 42 | 71 | 35 | 2.999594 | 199.278 GiB |
| 3.14 | 0 | 98 | 71 | 35 | 3.139824 | 208.493 GiB |

## Compact layouts

**Scampi 3.00** uses `scampi-guard-v1`. Its 28 calibrated 2-bit gate/up pairs each have a refitted down projection at its previous precision. The 42 other shards have the original 3.14 SHA-256 hashes. Packed rows in the 28 affected layers omit one zero guard word each. Unused down corrections are stored as a single positive zero. Expanded tensor shapes account for 3.006668 BPW.

**Scampi 3.00 L45** uses `scampi-guard-v2`. It restores the matching 3.14 gate, up and down weights at layer 45 and keeps 27 calibrated pairs. Another 15 layers change storage only. This changes 16 of the 70 target shards relative to 3.00 and adds about 25 MiB on disk. Across 43 compact layers, 129 packed tensors omit a guard word per row. At layer 45 the stored widths of 321, 321 and 101 words expand to 322, 322 and 102 for Metal.

For L45, the loader expands 75 single-value corrections and folds 90 full-sized, inactive gate/up corrections into broadcast views. It requires the exact shapes, positive-zero FP16 bits and only `-1` INT32 column indices before sharing storage. The 90 arrays represent 112.5 MiB of avoidable allocation. The live eight-column gate/up outliers at layers 67 and 69 stay intact. The expanded logical shapes account for 3.011423 BPW. Actual memory use depends on views, padding, caches and allocations.

Both formats restore the padded stride before execution. Only the removal of padding and empty corrections is lossless. The 2-bit recalibration changes the model. Neither compact checkpoint met the strict four-bit quality criterion in its conversion tests.

## Early checks on the original Option A checkpoint

| Check | Observed result | Limit |
| --- | --- | --- |
| Weight mapping | All 4,266 stored target tensors mapped to all 4,275 native parameter slots. All 761 affine declarations matched. | The nine extra slots come from splitting nine attention matrices in two. |
| Expert layers | Layers 4, 7, 67 and 69 repeated a 128-token prefill exactly. Five-position verification matched serial decoding on each. | This includes both mixed-precision and outlier-bearing stacks. |
| Sparse attention | With real layer 7 weights, five-position verification matched serial decoding after 2,048, 2,053 and 2,058 prefix tokens. | Synthetic activations exercised the 2,052-token transition on one layer. |
| Full text stack | Loaded each of 72 layers in turn. All five sets of target logits were exactly equal between verification and serial evaluation. After accepting two of four candidate tokens, the next step matched the reference on all 72 layers. | One 37-token prompt and a prescribed five-token continuation. Each layer's rollback was tested separately. |
| DSpark | All three real draft layers loaded with strict parameter checks. The native draft consumed real hidden states from layers 55, 63 and 71. After the target chose `4`, the draft proposed `2` and the end-of-turn token for 17 + 25. | A single example. It does not measure the acceptance rate or establish general answer quality. |
| Vision | The 493 vision tensors and eight projection tensors loaded strictly. Red and blue test patterns changed exactly the 16 image positions. | Tests preprocessing and embeddings. The later resident test also checked complete visual answers. |

The streamed text check peaked at **5.31 GiB of MLX allocations** because it released each layer. The resident model still has **206.33 GiB** of target weights and a **2.17 GiB** draft. The original developer probes import external reference kernels. The combined app carries its own isolated subset, including updated import paths and the corrected outlier epilogue.

## Implementation

| Component | Where to connect | Required behavior |
| --- | --- | --- |
| Format recognition | `omlx/patches/bailing_moe_v3_vl/__init__.py` and `vlm.py` | Match the Ling architecture, 72-layer schedule, JANG metadata, quantization map and tensor layouts. Detect the format independently of the folder name. Preserve normal Ling 3.2, BF16, FP8 and oQh paths. |
| Packed target | A model-specific reader called by `vlm.load` | Construct oMLX's existing Ling model and install packed expert modules before applying affine quantization. Validate names, shapes, types, byte ranges and complete shard coverage. Load in bounded chunks and release intermediates. |
| Expert computation | A local subclass of the Ling sparse MoE block | Pass oMLX's chosen expert IDs and scores to a weighted JANG operation. Its result already includes the routing weights. Add the shared expert once. Preserve FP32 routing, the trained late-layer clamp and the verification path. |
| Draft | A packed branch beside `omlx/patches/bailing_hybrid/dspark.py` | Use the ordinary oMLX drafter and native verification, rejection and cache handling. Replace the BF16 expert reader only for the recognized 2-bit bundle. Leave the original BF16 path and validation intact. |
| Controls and memory | Shared draft discovery used by `utils/model_loading.py`, `admin/routes.py` and `engine_pool.py` | One detector should drive the toggle, error message, memory estimate and loader. Charge once for the draft when enabled. If the draft is invalid, explain why and allow explicit target-only use. |

### Layout and math

- The original 3.14 model’s 68 routed layers contain **98 × 2.5-bit JANGT, 71 × 3-bit JANGT and 35 × 4-bit JANGH** projection stacks. The existing oMLX FITQ trellis reader uses a different packing scheme. Preserve the JANG signs, scales, down-projection column factors, rotations and outlier columns. Keep the tile-width correction from the Option A loader for layers 67 and 69. Start with BF16 activation tiles.
- Translate `linear_proj.N` to `linear_proj.layers.N`. For the nine compressed attention layers, map the original BF16 `kv_b_proj` to `w_kc` and `w_vc`. The current default sanitizer produces 18 names for a different attention layout. The draft uses that other layout, so a global rename would break it.
- Read `dspark_config` from the target's `config.json` and the packing map from `dspark/dspark_config.json`. The local file `dspark/dspark.safetensors` contains 100 entries. Only the routed expert projections use 2 bits. Keep the other tensors at their stored precision. Share the target embedding and output head.
- Keep the [native Ling DSpark interface](https://github.com/jundot/omlx/blob/ecb187e826b3fb9be23709d9ca8a965928c38dda/omlx/patches/bailing_hybrid/dspark.py), its five-position proposal block, 2,048-token draft window, and per-request caches. Begin with single-request speculation. Concurrent requests must use a tested fallback or be serialized.
- Start with oMLX's native cache. The custom launcher uses Q8 latent KV. The installed oMLX estimator gives **15.75 KiB per token** across the nine attention layers at two bytes per element, or **1.97 GiB at 131,072 tokens**. That excludes recurrent state, draft cache, prefill buffers, vision and allocator overhead. Treat long context as a separate qualification test.
- Isolate the required [JANG implementation](https://github.com/jjang-ai/vmlx/tree/0291a23318619cbccda3336e5a74861caf65ce10) under the patch package. Preserve its license, attribution and notices. Avoid importing the full vMLX runtime, installing global hooks, or requiring the private launcher directory. The diagnostic imports exposed unrelated DeepSeek registration warnings.

## Resident loader

The app checks each shard's exact length and SHA-256 header digest before opening weights through MLX. The catalog was generated from validated contiguous data ranges and a complete, non-overlapping index. During loading, the adapter requires exactly one value with the expected shape for each of 4,275 native parameters. Each shard is evaluated separately. A tiny Metal operation per shard commits residency changes before continuing. The installed helper from mlx-lm temporarily manages residency during loading, following oMLX's existing resident DeepSeek V4.1 loader. It restores the previous process value on exit. No kernel setting changes.

Header validation alone cannot detect a bit flip inside the tensor payload. The optional full validator checks all payload SHA-256 hashes against the build catalog. Run it after moving a checkpoint or when storage integrity is uncertain.

## Updates and rollback

[Maintenance instructions](maintenance.md) describe how to compare interfaces, review the PR and regenerate kernels. A combined receipt is authoritative for the finished app. If the input included an older ZeroPruned receipt, the patcher preserves it as provenance. The standalone ZeroPruned verifier predates the two shared-file changes. Use the combined command's verification mode with the original app.

The patcher has no automatic install, swap or update operation. To go back, quit the patched copy and launch the original. The temporary diagnostic servers use separate profiles. Launching the finished app normally uses the standard oMLX profile.
