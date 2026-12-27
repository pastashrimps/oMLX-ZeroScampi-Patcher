# Validation on Apple M5 Ultra

Tested December 27, 2026 UTC on a 256 GiB Mac with oMLX 0.8.9 build 4515. The combined app used its own Python 3.11, MLX 0.32.5, MLX Metal 0.32.5, mlx-lm 0.32.3.dev8+g0d4d3d04f and mlx-vlm 0.8.1. The resident runs used the app's own `omlx-cli serve` entry point with no private model launcher or vMLX runtime on the import path. They exercised the native VLM engine and the authenticated HTTP API. Finder and the desktop settings UI were not automated.

## Native Ling Option A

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

## Patcher and regressions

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
