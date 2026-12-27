# Native Ling 3.3 in oMLX

**Recommendation** — Add a Ling adapter to the same offline patcher that handles ZeroPruned. Start with the existing Option A files, oMLX 0.8.9 build 4515, MLX 0.32.5, and [PR #7096 at ecb187e8](https://github.com/jundot/omlx/pull/7096). The proof ran in isolated Python processes on the M5 Ultra. It made no changes to the app, model, or server configuration.

## What the user would see

Run the patcher once after an oMLX update. Open the verified oMLX app and select the existing Ling model in the usual model list. With **Lightning MTP** off, the target loads alone. With it on, reload the model to attach the local 2-bit draft. Both modes use the ordinary dashboard, API address, authentication and model pool. The patcher's job ends before the server starts.

## Evidence from the actual checkpoint

| Check | Observed result | Limit |
| --- | --- | --- |
| Weight mapping | All 4,266 stored target tensors mapped to all 4,275 native parameter slots. All 761 affine declarations matched. | The nine extra slots come from splitting nine attention matrices in two. |
| Expert layers | Layers 4, 7, 67 and 69 repeated a 128-token prefill exactly. Five-position verification matched serial decoding on each. | This includes both mixed-precision and outlier-bearing stacks. |
| Sparse attention | With real layer 7 weights, five-position verification matched serial decoding after 2,048, 2,053 and 2,058 prefix tokens. | Synthetic activations exercised the 2,052-token transition on one layer. |
| Full text stack | Loaded each of 72 layers in turn. All five sets of target logits were exactly equal between verification and serial evaluation. After accepting two of four candidate tokens, the next step matched the reference on all 72 layers. | One 37-token prompt and a prescribed five-token continuation. Each layer's rollback was tested separately. |
| DSpark | All three real draft layers loaded with strict parameter checks. The native draft consumed real hidden states from layers 55, 63 and 71. After the target chose `4`, the draft proposed `2` and the end-of-turn token for 17 + 25. | A single example. It does not measure the acceptance rate or establish general answer quality. |
| Vision | The 493 vision tensors and eight projection tensors loaded strictly. Red and blue test patterns changed exactly the 16 image positions. | Tests preprocessing and embeddings. A complete visual answer still needs testing. |

The streamed text check peaked at **5.31 GiB of MLX allocations** because it released each layer. The resident model still has **206.33 GiB** of target weights and a **2.17 GiB** draft. Native server throughput, total resident memory, and sustained generation remain unmeasured. The probes import the previously installed JANG kernels. A finished distribution would bundle its own tested kernel subset.

## Implementation

| Component | Where to connect | Required behavior |
| --- | --- | --- |
| Format recognition | `omlx/patches/bailing_moe_v3_vl/__init__.py` and `vlm.py` | Match the Ling architecture, 72-layer schedule, JANG metadata, quantization map and tensor layouts. Detect the format independently of the folder name. Preserve normal Ling 3.2, BF16, FP8 and oQh paths. |
| Packed target | A model-specific reader called by `vlm.load` | Construct oMLX's existing Ling model and install packed expert modules before applying affine quantization. Validate names, shapes, types, byte ranges and complete shard coverage. Load in bounded chunks and release intermediates. |
| Expert computation | A local subclass of the Ling sparse MoE block | Pass oMLX's chosen expert IDs and scores to a weighted JANG operation. Its result already includes the routing weights. Add the shared expert once. Preserve FP32 routing, the trained late-layer clamp and the verification path. |
| Draft | A packed branch beside `omlx/patches/bailing_hybrid/dspark.py` | Use the ordinary oMLX drafter and native verification, rejection and cache handling. Replace the BF16 expert reader only for the recognized 2-bit bundle. Leave the original BF16 path and validation intact. |
| Controls and memory | Shared draft discovery used by `utils/model_loading.py`, `admin/routes.py` and `engine_pool.py` | One detector should drive the toggle, error message, memory estimate and loader. Charge once for the draft when enabled. If the draft is invalid, explain why and allow explicit target-only use. |

### Details that matter

- The 68 routed layers contain **98 × 2.5-bit JANGT, 71 × 3-bit JANGT and 35 × 4-bit JANGH** projection stacks. The existing oMLX FITQ trellis reader uses a different packing scheme. Preserve the JANG signs, scales, down-projection column factors, rotations and outlier columns. Keep the tile-width correction from the Option A loader for layers 67 and 69. Start with BF16 activation tiles.
- Translate `linear_proj.N` to `linear_proj.layers.N`. For the nine compressed attention layers, map the original BF16 `kv_b_proj` to `w_kc` and `w_vc`. The current default sanitizer produces 18 names for a different attention layout. The draft uses that other layout, so a global rename would break it.
- Read `dspark_config` from the target's `config.json` and the packing map from `dspark/dspark_config.json`. The local file `dspark/dspark.safetensors` contains 100 entries. Only the routed expert projections use 2 bits. Keep the other tensors at their stored precision. Share the target embedding and output head.
- Keep the [native Ling DSpark interface](https://github.com/jundot/omlx/blob/ecb187e826b3fb9be23709d9ca8a965928c38dda/omlx/patches/bailing_hybrid/dspark.py), its five-position proposal block, 2,048-token draft window, and per-request caches. Begin with single-request speculation. Concurrent requests must use a tested fallback or be serialized.
- Start with oMLX's native cache. The custom launcher uses Q8 latent KV. The installed oMLX estimator gives **15.75 KiB per token** across the nine attention layers at two bytes per element, or **1.97 GiB at 131,072 tokens**. That excludes recurrent state, draft cache, prefill buffers, vision and allocator overhead. Treat long context as a separate qualification test.
- Isolate the required [JANG implementation](https://github.com/jjang-ai/vmlx/tree/0291a23318619cbccda3336e5a74861caf65ce10) under the patch package. Preserve its license, attribution and notices. Avoid importing the full vMLX runtime, installing global hooks, or requiring the private launcher directory. The diagnostic imports exposed unrelated DeepSeek registration warnings.

## Handling oMLX updates

Reuse the [ZeroPruned patcher](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher) for offline checks, copying, local signing, verification and rollback. Give the patcher a shared manifest for optional ZeroPruned, Ling architecture and Ling JANG changes.

1. **Inspect before editing.** Identify the app and library builds. Check actual loader, router, attention, cache and MTP interfaces. If equivalent Ling support already exists, skip the PR changes. Apply a pinned backport only on a known compatible base. Stop on an unknown partial implementation.
2. **Verify the existing patch sequence.** The ZeroPruned receipt tracks 29 files. Two hashes changed after #7096, in `engine_pool.py` and `memory_monitor.py`. Both match the recorded transition from ZeroPruned to the verified PR build. Record each before-and-after hash and the final combined state. Reject unexplained changes.
3. **Qualify library combinations.** The current ZeroPruned checker permits MLX 0.32.x. [Upstream #7059](https://github.com/jundot/omlx/pull/7059) moved to 0.33.0. Test MLX, MLX Metal, mlx-lm, mlx-vlm and the Metal kernels together before accepting that series. Version numbers alone cannot establish compatibility.
4. **Build alongside the working app.** Remove stale bytecode only for touched modules. Sign the staged app locally, verify signatures and entitlements, rerun the checks, and confirm a second run makes no changes. Offer a reversible swap only after successful testing. Keep the previous app available.

## Release tests

| Stage | Pass condition |
| --- | --- |
| Target alone | Load the complete checkpoint inside `VLMBatchedEngine`. Run actual text, streaming, image, tool-call and follow-up requests. Verify unload and reload return memory to baseline. |
| Lightning MTP | Compare deterministic token IDs with MTP off and on, including zero, partial and full acceptance. Test cancellation, cache reuse, long prompts, request boundaries, and the transition to sparse attention at 2,052 tokens. Test stochastic decoding separately. |
| Performance and quality | Compare the same warm prompts, lengths and sampling settings with the private launcher. Record prefill speed, first-token latency, decode rate, acceptance, maximum MLX allocation and system pressure. Repeat the held-out quality check because the attention cache and reduction order differ. |
| Regression and distribution | Exercise ordinary Ling, a ZeroPruned model and another non-Ling model. Test a missing draft, corrupt shard metadata, unexpected dependency versions, a second patch run and rollback. Confirm the staged app works with the private runtime unavailable. |

**First milestone** — A separately signed 0.8.9 app that serves Option A through the normal oMLX API with Lightning MTP off, then on. Keep the private launcher available until this build passes the resident tests. Future releases can reuse the adapter as long as their interfaces and kernels pass the same checks.
