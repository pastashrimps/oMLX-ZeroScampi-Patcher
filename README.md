# oMLX Model Patcher

[Download v0.2.0 for macOS](https://github.com/pastashrimps/oMLX-ZeroScampi-Patcher/releases/download/v0.2.0/oMLX-Model-Patcher-v0.2.0.zip) · [SHA-256](https://github.com/pastashrimps/oMLX-ZeroScampi-Patcher/releases/download/v0.2.0/SHA256SUMS) · [Release notes](https://github.com/pastashrimps/oMLX-ZeroScampi-Patcher/releases/tag/v0.2.0)

Open Ling 3.3 Flash Scampi and ZeroPruned NemoChonk in the normal oMLX app. The offline patcher builds a second, locally signed app on the same APFS volume. The original stays available for rollback. Model files and oMLX settings stay in place.

**Tested on Apple M5 Ultra, 256 GiB** with oMLX **0.8.9 (4515)**, MLX and MLX Metal **0.32.5**, mlx-lm **0.32.3.dev8+g0d4d3d04f** and mlx-vlm **0.8.1**. The patcher requires macOS on Apple Silicon, an available `/usr/bin/python3`, and `codesign`. Run as your usual user. It needs no downloads, pip packages, model conversion or custom server launcher.

## Run the patcher once

1. Download the release ZIP and `SHA256SUMS` into the same folder. Run `shasum -a 256 -c SHA256SUMS` there, then extract the ZIP into a writable folder outside the app bundle and your model directories. Repeat the check inside the extracted folder to verify the patcher and documents.
2. Double-click **oMLX Model Patcher.command**. It checks the installed `/Applications/oMLX.app`, then creates and verifies a copy in **Patched** next to the command. Running it again verifies the same output.
3. Quit the running oMLX app and its server before opening the **exact oMLX.app printed in Terminal**. The Dock can reopen the installed copy. Both copies use the normal profile, port, model list and authentication.
4. Select the existing model. Use **MLX VLM** with vision enabled. Leave **Trust Remote Code**, **Force mlx-lm**, expert offload and separate sidecar engines off. For the bundled Scampi draft, enable **Lightning MTP** manually and reload. Leave **DFlash** off.

**Upgrading from v0.1.0?** Run the new command against the original oMLX app. The patcher checks for ZeroPruned and the pinned Ling backport before applying any missing components. It refuses a combined app as input. Keep the previous patched app until the new copy works. Launch the path printed by the new command.

To roll back, quit the patched app and reopen the previous working copy with a checkpoint it supports. Leave the original in place for verification. A patched copy has an ad hoc local signature. An app update needs a new compatibility check.

## Model support

| Checkpoint | Behavior |
| --- | --- |
| Ling 3.3 Flash Scampi 3.00 L45 | Restores all three projections at layer 45 to the 3.14 checkpoint's 2.5-bit weights. Keeps 27 calibrated 2-bit gate/up pairs. Validates empty corrections before sharing their storage. |
| Ling 3.3 Flash Scampi 3.00 | 70 target shards with 28 calibrated 2-bit gate/up pairs. The loader restores the exact trellis row width for Metal. |
| Ling 3.3 Flash Scampi 3.14 | The original Option A and distributed Scampi configurations use the same 70 target shards and draft. Both exact configurations are supported. |
| All listed Ling checkpoints, bundled 2-bit DSpark | Lightning MTP on attaches the three draft layers in `dspark/`. Off loads only the target. Start with adaptive depth 3. |
| ZeroPruned NemoChonk Flash 422B A24B | Includes the v1.0.1 P64 v3 reader for oQ4e, MXFP4-8bit and MXFP4-BF16 Vision-MTP. Use the original, restored directory without symlinks. |

Scampi 3.00 L45 stores **199.30 GiB including the 2.17 GiB draft**. With DSpark enabled, oMLX reported **200.18 GiB at load** on the test Mac. The earlier 3.00 and 3.14 versions store 199.28 GiB and 208.49 GiB respectively, each including the same draft. Allow extra memory for guard words, runtime buffers, caches and requests. Use one large model at a time and check memory pressure. The configured context cap does not guarantee that a full-length prompt will fit. See [measured memory and context checks](docs/validation.md) before sizing a workload.

The patcher recognizes a verified ZeroPruned installation and the pinned [Ling PR #7096](https://github.com/jundot/omlx/pull/7096). A partial PR, unrecognized receipt, changed adapter file, unsupported runtime or existing unrelated output stops the operation. Checkpoint matching uses the configuration digest, metadata, file sizes and tensor headers, independent of the folder name. Keep each checkpoint's configuration, index and shards together as regular files. For full weight checksums, use the [optional validator](docs/maintenance.md#hardware-checks). The command does not download or convert models.

## Command line

Run these from the extracted folder. The default source is the installed copy. Replace the example paths when working with a different original or output.

```sh
./"oMLX Model Patcher.command" --check
./"oMLX Model Patcher.command" --audit
./"oMLX Model Patcher.command" --source /Applications/oMLX.app --output "$PWD/Patched/oMLX.app"
./"oMLX Model Patcher.command" --source /Applications/oMLX.app --verify "$PWD/Patched/oMLX.app"
```

`--audit` compares libraries and known interfaces for a future build without executing its Python. `--check` performs the full source preflight. `--verify` compares the new app with the exact original, including signatures, entitlements, the combined receipt and sealed resources. Keep a separate copy when the original or adapter changes.

## Building from the repository

```sh
python3 -B tools/check_baseline.py
(cd zeropruned && python3 -B -m unittest discover -s tests -v)
python3 -B -m unittest discover -s tests -v
python3 -B build.py --output dist
```

Build the [v0.2.0 tag](https://github.com/pastashrimps/oMLX-ZeroScampi-Patcher/tree/v0.2.0) in a clean checkout to reproduce the release. The release build uses macOS `/usr/bin/python3` 3.9.6 and zlib 1.2.12. The [v0.1.0 tag](https://github.com/pastashrimps/oMLX-ZeroScampi-Patcher/tree/v0.1.0) remains available for the original Option A package. Use a fresh output directory. The build produces an executable command, a ZIP with notices and a checksum file. Run `shasum -a 256 -c SHA256SUMS` inside the output directory.

The [original ZeroPruned repository](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher) is independent. The copy under `zeropruned/` preserves [v1.0.1](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/tree/596652a42add610556a868ea0a34a99ecb7f1644) unchanged, including its separate builder and tests. Combined changes live outside that snapshot.

The source repository includes [validation results](docs/validation.md), [adapter notes](docs/ling.md), [maintenance instructions](docs/maintenance.md) and optional hardware tests. The command and ZIP contain no app, weights, tokenizer, user profile or credentials. See `NOTICE` and the accompanying third-party licenses and notices.
