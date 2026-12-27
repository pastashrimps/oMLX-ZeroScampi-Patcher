# oMLX Model Patcher

Private development repository for an offline macOS patcher. The goal is one standard oMLX app that can open both ZeroPruned NemoChonk and Ling 3.3 Flash JANGHT checkpoints.

| Component | Current status |
| --- | --- |
| [ZeroPruned](zeropruned/) | Complete, unchanged v1.0.1 source, release builder and 11 tests |
| [Ling 3.3 JANGHT and 2-bit DSpark](docs/ling.md) | Native loader and inference feasibility checks on Apple M5 Ultra |
| [Developer probes](tools/ling-probes/) | Offline checks for the real checkpoint. The probes require the reference JANG libraries. |

## ZeroPruned baseline

The original [ZeroPruned project](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher) stays independent. The source under `zeropruned/` is a copy of [v1.0.1](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/tree/596652a42add610556a868ea0a34a99ecb7f1644), including its notices, reader kernels, schemas and build tests. No submodule or external checkout is required.

Run these from the project root to check the snapshot and build the original standalone command into a fresh directory.

```sh
python3 -B tools/check_baseline.py
(cd zeropruned && python3 -B -m unittest discover -s tests -v)
python3 -B zeropruned/build.py --out dist/zeropruned
```

## Development

Keep combined changes outside the pinned snapshot. Test against a separate app copy with an isolated profile. The native Ling work targets the [#7096 implementation](https://github.com/jundot/omlx/pull/7096) on oMLX 0.8.9 with MLX 0.32.5. New runtime versions need independent testing.

Use the [Ling engineering notes](docs/ling.md) for the format, cache and rollback checks. Model weights, app bundles, local profiles, tokens and generated releases stay out of Git.

See [LICENSE](LICENSE), [NOTICE](NOTICE), and the [original attribution](zeropruned/NOTICE).
