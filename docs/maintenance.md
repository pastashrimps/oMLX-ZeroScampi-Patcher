# Qualifying a new oMLX build

Keep the upstream app and the previous patched copy. The patcher targets one tested combination of oMLX, MLX, MLX Metal, mlx-lm and mlx-vlm. New app builds need qualification even when the visible feature names match.

## Read-only audit

Build a command with `python3 -B build.py --output dist`. Inspect the candidate app without importing it.

```sh
./"dist/oMLX Model Patcher.command" --source /Applications/oMLX.app --audit
./"dist/oMLX Model Patcher.command" --source /Applications/oMLX.app --check
```

The audit groups the 15 PR files into the known pre-backport state, the known post-backport state and files needing review. For the two shared files it also accounts for a recognized ZeroPruned transition. A changed count is a review queue. The audit is informational. Only a passing preflight qualifies a source for the installer.

| File | Purpose |
| --- | --- |
| `src/compatibility.json` | Tested versions, six related interfaces, ZeroPruned hashes and PR provenance |
| `backports/7096/changes.json` | Exact old and new context for 78 runtime hunks with per-file input and result hashes |
| `src/ling_edits.json` | Four integration points after the architecture support is present |
| `adapters/ling_jang/option_a.json`, `scampi300.json`, `scampi300l45.json` | Metadata, lengths, header hashes and full SHA-256 digests for 3.14, 3.00 and 3.00 L45 |
| `adapters/ling_jang/__init__.py` | Exact configuration selection, including the second 3.14 configuration digest, and file checks |
| `adapters/ling_jang/compact.py` | Compact row widths, inactive correction checks and expansion for both storage versions |
| `tools/vendor_kernels.py` | Recreate the bounded kernel subset from the pinned vMLX commit after checking every input Git blob |
| `build.py` and `src/combined.py.in` | Standalone command builder, preflight, copy, signing and verification |

## Update procedure

1. Review the updated app's model routing, memory estimator, VLM loading, attention/verification cache and MTP control paths. Review Metal headers and kernels whenever the MLX series changes. The original ZeroPruned checks also guard MLX 0.32.x. A 0.33.x upgrade requires validating those helpers in the combined layer.
2. If equivalent Ling architecture support is present upstream, omit the old backport for that qualified build. Check the exact loader and draft APIs before adapting the four hooks. Preserve any unrelated fixes. A partial backport or signatures that cannot be explained should stop the build.
3. Add a separately reviewed compatibility record for the new app and select it by build and dependency tuple. Derive pre/post hashes on a disposable clone. Keep older records and regression tests. Never replace the expected hashes solely to silence a mismatch.
4. Keep the frozen `zeropruned/` directory intact. Apply any new integration changes outside it. Recheck both starting states, a clean app and an app with the existing reader and PR. Compare the final `after` maps in the combined receipts. Run the patcher twice and verify again with the original as `--source`.
5. Rebuild from a clean checkout, compare the two output hashes, inspect the ZIP and rerun hardware tests before distributing a new version. Keep app bundles, model files, reader logs, personal profiles and credentials out of Git.

## Provenance checks

The [PR](https://github.com/jundot/omlx/pull/7096) is pinned at `ecb187e826b3fb9be23709d9ca8a965928c38dda` with merge base `396847114fd1b39a91ce0d2ccf8a07c5283b6a6a`. The [vMLX source](https://github.com/jjang-ai/vmlx/tree/0291a23318619cbccda3336e5a74861caf65ce10) is pinned at `0291a23318619cbccda3336e5a74861caf65ce10`. These commands use local Git checkouts already containing those objects.

```sh
python3 -B tools/check_baseline.py
python3 -B tools/check_backport.py /path/to/omlx-checkout
python3 -B tools/vendor_kernels.py /path/to/pinned-vmlx-checkout
git diff --exit-code -- adapters/ling_jang/kernels
```

The kernel refresh rewrites the checked-in subset. The normal package build uses the existing source and requires no checkout or network. Keep all vMLX attribution and usage notices with derivatives.

## Hardware checks

Define `APP` as the verified app copy and `MODEL` as a matching Scampi 3.00 L45, 3.00 or 3.14 directory. Set `ZERO` to a restored ZeroPruned release for the separate P64 check. The header probe checks the model without importing MLX. The optional full check reads 199–209 GiB. Add `--target-only` if checking a target without the draft. The small app probes import only the local app runtime, with a private test home.

```sh
python3 -B tools/verify_option_a.py "$MODEL"
python3 -B tools/verify_option_a.py --full "$MODEL"
tools/probe.zsh ling "$APP" "$MODEL"
tools/probe.zsh zero "$APP" "$ZERO"
```

The following commands load the entire Ling model, one run at a time. They bind an authenticated temporary server to loopback, create an isolated model list and profile, and stop only that server. They check macOS pressure before loading and while running. Leave the normal server idle and unload other large models first. The harness can temporarily consume most of a 256 GiB Mac. Do not use these as startup commands.

```sh
python3 -B tools/resident_check.py --app "$APP" --model "$MODEL" --benchmark
python3 -B tools/resident_check.py --app "$APP" --model "$MODEL" --mtp --benchmark
python3 -B tools/resident_check.py --app "$APP" --model "$MODEL" --mtp --depth 5 --benchmark
python3 -B tools/resident_check.py --app "$APP" --model "$MODEL" --mtp --cache
python3 -B tools/resident_check.py --app "$APP" --model "$MODEL" --mtp --long-prompt --extra-prompt
```

The last command checks a fresh 32K prompt under a 240 GiB process ceiling. It attempts a 40K prompt next only if host pressure is normal and over 27 GiB remains free. Inspect `samples.extra-outcome` for success, a wrong answer, a prefill refusal or insufficient headroom. A successful exit alone does not establish 40K recall. Keep the memory guard enabled. The checker reserves 476 MiB for 3.00 or 771 MiB for L45 beyond the weight file sizes, plus a host margin of 13 GiB for short checks or 22 GiB for long ones.

Optional `--results /path/to/new-file.json` saves synthetic answers and timing data locally. The cache test requires positive cached-token counts on repeated and continued prompts. The default test crosses the sparse-attention boundary. A queue response to an unload request is followed by polling model status and system memory.

For the upstream suite use the pinned oMLX tests and the staged app's `Contents/MacOS/omlx-cluster-python`. Verify the imported `omlx.__file__` belongs to the clone. Keep the checkout's own `omlx` package off the import path. Supply test dependencies separately, disable automatic pytest plugins and use a temporary HOME, TMPDIR, HF_HOME and OMLX_BASE_PATH. Run the files listed in [validation](validation.md).
