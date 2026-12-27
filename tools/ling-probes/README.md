# Ling 3.3 native feasibility probes

These are offline development checks. They do not install the adapter, start a server, change oMLX, or write model files. The tests create temporary logs and in-memory model objects. The use of an in-process test hook for DSpark keeps the experiment separate from the installed application.

## Tested environment

- Apple M5 Ultra with 256 GiB memory
- oMLX 0.8.9 build 4515 with [#7096](https://github.com/jundot/omlx/pull/7096) at `ecb187e8`, Python 3.11 and MLX 0.32.5
- The original Option A 3.14 target, tokenizer and DSpark sidecar
- The JANG modules from [vMLX](https://github.com/jjang-ai/vmlx/tree/0291a23318619cbccda3336e5a74861caf65ce10). These reference checks use the original external kernels for comparison. Model files and local runtime directories stay outside Git.

## Reproducing a check

For current checks with Scampi 3.00 L45, 3.00 or 3.14 in a patched app, see [hardware checks](../../docs/maintenance.md#hardware-checks). These earlier probes require the original Option A checkpoint and its separate reference runtime.

From the repository root, replace the example paths with the corresponding local directories. `OPTION_A_MODEL` contains `config.json` and `dspark/`. `OPTION_A_RUNTIME` contains `vmlx_engine/`.

```sh
cd tools/ling-probes
export OPTION_A_MODEL="/path/to/option-a-3.14"
export OPTION_A_RUNTIME="/path/to/reference-runtime"
zsh -f run.zsh headers
```

The shell script leaves each run's output in a unique temporary directory whose path it prints. It uses oMLX's bundled interpreter and sets offline mode and a temporary home.

| Command | Scope |
| --- | --- |
| `zsh -f run.zsh headers` | Compare the main index, safetensor headers, native parameter names and shapes. The initial 18 missing and 18 extra names demonstrate the issue. The remapped comparison must end at zero mismatches. |
| `zsh -f run.zsh draft` | Load the actual quantized draft and target vocabulary. Check a five-position pass, committed offsets and a second fresh cache. |
| `zsh -f run.zsh blocks` | Compare the native decoder and verification paths with four real layers, including calibrated outlier columns. |
| `zsh -f run.zsh boundary` | Exercise the first compressed-attention layer near 2,052 tokens. |
| `zsh -f run.zsh vision` | Test the processor, vision tower, projector and image placeholder positions. |
| `zsh -f run.zsh stream` | Read approximately 206 GiB of local weights in succession and check all 72 text layers. This check is I/O intensive. It took about 109 seconds on the test machine. |

Each test requests a 12 GiB MLX limit in its process. This is separate from total system memory. Importing the local kernel package can log warnings about unavailable DeepSeek registrations and the Torch compatibility stub. Neither is used for the Ling probes.

## Interpreting the text-stack test

This test uses the prompt in `streamproof.py`. It supplies a fixed five-token continuation to both target paths, compares logits, and tests a partial rejection at each layer. It uses real hidden taps to exercise the actual three-layer draft. Only the predictions through the end-of-turn token are part of the arithmetic check. The artificial tokens after the end marker serve to fill the verification block.

The reported times measure a diagnostic that repeatedly reads weights. See [resident server results](../../docs/validation.md) for measured generation rates.
