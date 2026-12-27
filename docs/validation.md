# Validation on Apple M5 Ultra

Tested December 27, 2026 UTC on a 256 GiB Mac with oMLX 0.8.9 build 4515. The combined app used its own Python 3.11, MLX 0.32.5, MLX Metal 0.32.5, mlx-lm 0.32.3.dev8+g0d4d3d04f and mlx-vlm 0.8.1. The resident runs used the app's own `omlx-cli serve` entry point with no private model launcher or vMLX runtime on the import path. They exercised the native VLM engine and the authenticated HTTP API. Finder and the desktop settings UI were not automated.

## Version 0.2.0

The release supports three weight layouts and four exact configurations. All 32 combined offline tests and the 11 original ZeroPruned tests passed. The checks include catalog selection, mixed-layout rejection, compact tensor dimensions and the inventory of live and inactive corrections. The unchanged ZeroPruned tree, all 78 pinned oMLX backport hunks and the vendored kernel sources passed the [provenance checks](maintenance.md#provenance-checks).

The release command (SHA-256 `de7ee3da422f30d9711efe7e1bc3270fe1cbae3533c13f9e16daf22ae8183f69`) built a separate app from the installed oMLX 0.8.9 (4515). Signature, resource and entitlement checks passed. In that app, all four Ling configurations mapped the 4,266 stored target tensors to 4,275 native parameters and passed a deterministic fresh-cache probe with the real 2-bit DSpark. These small probes peaked at 3.49 GiB of MLX allocations. The ZeroPruned oQ4e probe checked 43 shards and 2,128 tensors.

### Scampi 3.00 L45

The target has 211,672,045,558 tensor bytes across 70 shards. The target and draft files occupy 199.303 GiB, including headers. SHA-256 checks covered all 81 catalog files, including all 71 complete weight files. An independent reconstruction of the 16 newly packed shards reproduced their original 3.14 SHA-256 hashes. The loader rejected invalid scalar and full-size corrections, including negative zero, nonzero values, wrong types, active indices and incorrect index shapes. See the [layout details](ling.md#compact-layouts) for the layer 45 change and handling of empty corrections.

The isolated server ran with prefix caching off, one scheduler slot and a 240 GiB process ceiling. The table compares separate sessions with the same short warm-up. The estimate includes an allowance for the target. The system peak is sampled and includes other processes and macOS.

| Measure | Target only | 2-bit DSpark, adaptive depth 3 |
| --- | ---: | ---: |
| Load time | 19.70 s | 21.19 s |
| oMLX model pool estimate | 206.99 GiB | 209.16 GiB |
| oMLX reported at load | 197.98 GiB | 200.18 GiB |
| Peak sampled system use | 233.34 GiB | 236.98 GiB |
| Number sequence | 30.32 tok/s | 55.86 tok/s |
| Python code | 30.27 tok/s | 49.00 tok/s |
| Prose | 30.25 tok/s | 32.03 tok/s |

Each generation rate is the mean of two 128-token trials using the API's decode rates. Both sessions passed text, streaming, follow-up, red and blue image, structured tool call, sparse attention, cancellation recovery and unload checks. All 14 shared greedy outputs matched, counting repeated prompts and comparing the tool name and arguments. Prose used sampling. The session with DSpark accepted 623 of 735 proposed tokens (84.8%). These numbers depend on the prompts and hardware. Matching the same target with DSpark enabled does not establish equivalence to a four-bit model.

### L45 cache and context checks

With DSpark at adaptive depth 3 and the 240 GiB process ceiling in place, all three prompts returned the correct marker. Each reused zero tokens. The process ceiling applies to the server. System peaks include macOS and other processes.

| Prefix caching | Prompt tokens | Marker | Request time | Peak system use for the session |
| --- | ---: | --- | ---: | ---: |
| Off | 41,005 | CEDAR | 50.52 s | 239.10 GiB |
| Off | 32,816 | ORCHID | 38.55 s | 239.10 GiB |
| On | 32,816 | ORCHID | 43.50 s | 240.10 GiB |

The cache-off session ran 41,005 tokens first and reached the first token in 50.23 s. It then ran the shorter prompt. This differs from the optional [40K-after-32K check](maintenance.md#hardware-checks). These tests used repetitive filler, one long prompt at a time and short answers. They do not qualify a maximum context or guarantee a long response will fit.

In a separate short cache test, the repeated 490-token request and a 516-token continuation each reused 482 tokens. The repeated request dropped from 1.41 s to 0.23 s. Two overlapping short requests returned their own expected replies. The model unloaded cleanly.

## Earlier Scampi 3.00 measurements

These results used the original 3.00 checkpoint and an earlier native build before L45 support. They describe the 28-pair version. They do not establish L45 performance or four-bit equivalence.

| Measure | 3.14 | 3.00 |
| --- | ---: | ---: |
| Weight files including draft | 208.493 GiB | 199.278 GiB |
| Active memory after loading target shards | 206.33 GiB | 197.47 GiB |
| oMLX reported at load with draft | 208.68 GiB | 200.07 GiB |

The model pool's estimate of 209.13 GiB for 3.00 with DSpark includes an extra 5% on target file sizes. Measured memory at load dropped by 8.61 GiB. The process ceiling stayed at 240 GiB and the prefill sizing target was 228 GiB. Text, streaming, red and blue images, a structured tool call, recovery after cancellation and unload passed. The cache test reused 482 tokens and two concurrent short requests returned distinct correct replies.

### Long prompts with DSpark

| Prompt tokens | Prefix caching | Correct recall | Request time | Peak sampled system use |
| ---: | --- | --- | ---: | ---: |
| 32,816 | Off | ORCHID | 46.3 s | 244.4 GiB |
| 32,816 | On | ORCHID | 65.8 s | — |
| 41,005 | Off | CEDAR | 50.1 s | 239.2 GiB |
| 41,005 | On | CEDAR | 55.1 s | 238.6 GiB |

The first two sessions lacked 27 GiB of host headroom for a second large request after 32K. Each 41,005-token result came from a separate fresh session with that request first and zero reused tokens. Each test used repetitive filler, one long request at a time and a short answer. These are admission and retrieval checks. They do not validate long-form generation, concurrency at that length or the model's 1,048,576-token configured window. The system totals include macOS and other activity. See the [test instructions](maintenance.md#hardware-checks) for the memory guard and the optional 40K attempt after 32K.

### Short generation trials

Each rate is the mean of two 128-token trials in tokens per second, excluding prefill. The target and draft sessions used the same short warm-up. Prefix caching was off. DSpark used adaptive depth up to three. The last column is a separate run with 32K prefill before timing.

| Workload | Target only | DSpark | DSpark after 32K |
| --- | ---: | ---: | ---: |
| Number sequence | 30.0 | 57.4 | 32.0 |
| Python code | 30.0 | 54.1 | 27.4 |
| Prose | 30.0 | 36.0 | 17.4 |

All 14 shared greedy responses matched the target in both draft runs, including repetitions. The tool check compared the function name and arguments. Prose used sampling. The different rates after the large request illustrate variability across sessions. These measurements do not isolate its cause.

## Previous native Ling Option A 3.14 tests

The target has 70 shards totaling 206.33 GiB. Lightning MTP adds a 2.17 GiB draft. All catalogued target and draft file hashes matched the local build checksums, including the actual tensor payloads. The adapter mapped 4,266 stored tensors to 4,275 native parameter slots, and the app's manual MTP compatibility check recognized the draft. The header and draft probe peaked at 3.49 GiB of MLX allocations.

| Test | Result |
| --- | --- |
| Load, default MTP on | 21.61 s in the benchmark run. oMLX reported a model footprint of about 209 GiB. The estimate rose from 216.64 GiB to 218.81 GiB, charging the draft once. |
| Load, MTP off | 21.49 s. No draft selection or speculative cycles in the log. |
| Text and streaming | The arithmetic response was 42. The full stream returned all ten even numbers through 20. A subsequent turn recalled TANGERINE. |
| Vision and tools | Correctly identified solid red and blue images. Returned one structured call to `get_temperature` with city Paris. The test did not invoke a weather service. |
| Sparse attention | A 2,224-token prompt crossed the 2,052-token boundary and recovered APRICOT in all modes. This is a short correctness test. It does not qualify maximum context. |
| Cancellation and unload | The next request after closing a stream returned 108 for 12 × 9. The test accepted a queued HTTP 202 and then verified that model status changed to unloaded and system memory returned near baseline. |
| Cache and overlapping requests | With caching enabled, the repeated 490-token prompt and a 516-token continuation each reused 482 tokens. The repeated request went from 1.02 s to 0.23 s. Two simultaneous requests each repeated their own marker ten times without mixing responses. This does not establish batched speculation. |
| Standard Ling regression | A separate synthetic 72-layer BF16 model with the ordinary draft layout passed text, streaming and image requests with MTP off and on. The synthetic test checks routing and protocol behavior. |

### Decode speed

Two 128-token repetitions per benchmark and setting, with prefix caching disabled. Rates below pool the oMLX API's generation timings, excluding prompt processing. The same synthetic prompts ran as separate resident sessions. Counting and Python used greedy sampling. Prose used temperature 1. The prompt, limits and sampler are in `tools/resident_check.py`. Results are short local measurements.

| Workload | Target only | Default adaptive MTP | Adaptive ceiling 5 | Default speedup |
| --- | ---: | ---: | ---: | ---: |
| Even numbers, 1,202 prompt tokens | 28.12 tok/s | 52.00 tok/s | 60.76 tok/s | 1.85× |
| Python merge sort, 49 prompt tokens | 28.05 tok/s | 49.41 tok/s | 46.71 tok/s | 1.76× |
| Garden plan, 58 prompt tokens | 27.94 tok/s | 37.79 tok/s | 35.32 tok/s | 1.35× |

Default adaptive depth 3 is a good starting point for mixed work. Ceiling 5 helped repetitive counting in this sample. Both MTP settings produced the exact same visible greedy completions as the target-only runs for counting and Python. The sampled prose varied. This is not a general quality or losslessness claim. A previous dedicated launcher benchmark was faster. Different inference stacks and timing procedures limit comparisons.

### Memory behavior

The first prototype hit a macOS pressure warning after loading and the guard stopped its temporary process. The final loader uses the same scoped MLX-LM residency helper as the oMLX DeepSeek V4.1 resident loader. It restores the previous process limit after loading. The benchmark runs used temporary profiles, a 240 GiB process ceiling, one scheduler slot, native KV and an 8,192-token configured context. The cache test used eight available scheduler slots and a private 3 GB SSD cache.

Across the three benchmark sessions, the peak sampled **whole-system** use was 242.52–244.84 GiB, including macOS and other processes. The sampler sums wired, anonymous and compressor pages. It does not measure instantaneous allocation peaks. The macOS pressure monitor stayed normal through those runs. oMLX sometimes entered its own soft limit and reclaimed buffers during long prefill. The 2,224-token test took 3.2–11.6 s. Keep other large models unloaded. Larger batches, longer contexts and other busy applications need separate testing.

## Historical v0.1.0 patcher and regressions

Both a pre-ZeroPruned and pre-7096 oMLX fixture and a source with both patches already installed yielded identical final SHA-256 maps across all 71 tracked resources. Both inputs were local builds. The older fixture included unrelated prior patches. The installer validated the original and output signatures, preserved entitlements, compared sealed resources and removed stale bytecode for touched modules. A second run verified the original output without modifying it.

The frozen ZeroPruned v1.0.1 tree matched Git tree `499bb47a18f8637c493e3765954add7047bebf9e`. Its standalone command rebuilt byte-for-byte. All 11 original tests and all 21 combined offline tests passed. The ZeroPruned oQ4e reader checked 43 real shards, 2,128 tensors and the packed scale streams. The full 186.10 GiB oQ4e release then loaded through the combined app from an isolated APFS clone in 32.85 seconds. Its native MTP path accepted real proposals. Arithmetic, streaming, follow-up, red and blue image requests and confirmed unload all passed. A 64-token streaming limit initially truncated the answer. With a 384-token limit the model completed its list in 88 tokens, including 58 reasoning tokens. The P64 template maps disabled thinking to low reasoning effort.

The other two ZeroPruned layouts retain the original reader. They were not resident-tested in this release.

The staged app passed 1,000 selected tests from the pinned oMLX revision on the GPU, with two warnings in the pytest summary. This selection is a subset of the oMLX suite.

| File | Passed |
| --- | ---: |
| `test_bailing_hybrid_dspark.py` | 3 |
| `test_bailing_hybrid_patch.py` | 45 |
| `test_bailing_moe_v3_vl.py` | 30 |
| `test_engine_pool.py` | 235 |
| `test_m5_gather_qmm_nax.py` | 537 |
| `test_memory_monitor_vlm_config.py` | 33 |
| `test_oqh.py` | 117 |

For repeatable commands and update qualification, see [maintenance](maintenance.md).
