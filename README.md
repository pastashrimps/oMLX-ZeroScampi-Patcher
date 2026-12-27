# oMLX Model Patcher

[Download v0.1.0 for macOS](https://github.com/pastashrimps/oMLX-Model-Patcher/releases/download/v0.1.0/oMLX-Model-Patcher-v0.1.0.zip) · [SHA-256](https://github.com/pastashrimps/oMLX-Model-Patcher/releases/download/v0.1.0/SHA256SUMS) · [Release notes](https://github.com/pastashrimps/oMLX-Model-Patcher/releases/tag/v0.1.0)

Open Ling 3.3 Flash Option A and ZeroPruned NemoChonk in the normal oMLX app. The offline patcher builds a second, locally signed app on the same APFS volume. The original stays available for rollback. Model files and oMLX settings stay in place.

**Tested on Apple M5 Ultra, 256 GiB** with oMLX **0.8.9 (4515)**, MLX and MLX Metal **0.32.5**, mlx-lm **0.32.3.dev8+g0d4d3d04f** and mlx-vlm **0.8.1**. The patcher requires macOS on Apple Silicon, an available `/usr/bin/python3`, and `codesign`. Run as your usual user. It needs no downloads, pip packages, model conversion or custom server launcher.

## Run the patcher once

1. Extract the ZIP into a writable folder outside the app bundle and your model directories.
2. Double-click **oMLX Model Patcher.command**. It checks the installed `/Applications/oMLX.app`, then creates and verifies a copy in **Patched** next to the command. Running it again verifies the same output.
3. Quit the running oMLX app and its server before opening the **exact oMLX.app printed in Terminal**. The Dock can reopen the installed copy. Both copies use the normal profile, port, model list and authentication.
4. Select the existing model. Use **MLX VLM** with vision enabled. Leave **Trust Remote Code**, **Force mlx-lm**, expert offload and separate sidecar engines off. Use **Lightning MTP** for the bundled draft. Reload the model after changing this toggle.

To roll back, quit the patched app and reopen the original. Leave the original in place for verification. A patched copy has an ad hoc local signature. An app update replaces patched code and needs a new compatibility check.

## Model support

| Checkpoint | Behavior |
| --- | --- |
| Ling 3.3 Flash Option A JANGHT3.14 | 70 target shards, 72 text layers, mixed JANGT and JANGH experts, image encoder and projection. Only the catalogued Option A layout is qualified. |
| Option A bundled 2-bit DSpark | Lightning MTP on attaches the three draft layers in `dspark/`. Off loads only the target. The default adaptive depth works well for general use. Depth 5 helped repetitive counting. |
| ZeroPruned NemoChonk Flash 422B A24B | Includes the v1.0.1 P64 v3 reader for oQ4e, MXFP4-8bit and MXFP4-BF16 Vision-MTP. Use the original, restored directory without symlinks. |

Ling needs **206.33 GiB for its target weights and 2.17 GiB for its optional draft**. The app needs additional memory for caches and working buffers. Unload other large models first. The 256 GiB tests used a 240 GiB oMLX process ceiling, native KV, an 8,192-token context setting and short requests. Start with one request at a time. A larger context setting does not guarantee that a full-length prompt will fit.

The patcher identifies a verified ZeroPruned installation and the pinned [Ling PR #7096](https://github.com/jundot/omlx/pull/7096). It applies only missing components. A partial PR, unrecognized receipt, changed adapter file, unsupported runtime or existing unrelated output stops the operation. Checkpoint matching uses file content and layout, independent of the folder name.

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

To reproduce the published ZIP exactly, build the [v0.1.0 tag](https://github.com/pastashrimps/oMLX-Model-Patcher/tree/v0.1.0). The ZIP includes the README from that tag. Use a fresh output directory. The build produces an executable command, a ZIP with notices and a checksum file. Run `shasum -a 256 -c SHA256SUMS` inside the output directory.

The [original ZeroPruned repository](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher) is independent. The copy under `zeropruned/` preserves [v1.0.1](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/tree/596652a42add610556a868ea0a34a99ecb7f1644) unchanged, including its separate builder and tests. Combined changes live outside that snapshot.

The source repository includes [validation results](docs/validation.md), [adapter notes](docs/ling.md), [maintenance instructions](docs/maintenance.md) and optional hardware tests. The command and ZIP contain no app, weights, tokenizer, user profile or credentials. See `NOTICE` and the accompanying third-party licenses and notices.
