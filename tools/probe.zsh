#!/bin/zsh -f
# Run a low-memory, read-only probe against an already verified app.
set -euo pipefail
if (( $# != 3 )); then
  print -u2 'Usage: tools/probe.zsh {ling|zero} /path/to/oMLX.app /path/to/model'
  exit 2
fi
case "$1" in
  ling) probe=native_probe.py ;;
  zero) probe=zero_probe.py ;;
  *) print -u2 'Expected ling or zero'; exit 2 ;;
esac
repo="${0:A:h:h}"
app="${2:A}"
model="${3:a}"
[[ -f "$app/Contents/Resources/oMLX-Model-Patcher.json" && -f "$model/config.json" ]] || exit 2
/usr/bin/codesign --verify --deep --strict "$app"
scratch="$(/usr/bin/mktemp -d "$TMPDIR/omlx-model-probe.XXXXXX")"
cd "$scratch"
mkdir home tmp
/usr/bin/env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin LANG=en_US.UTF-8 \
  HOME="$scratch/home" OMLX_BASE_PATH="$scratch/home/profile" TMPDIR="$scratch/tmp/" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false \
  "$app/Contents/MacOS/omlx-cluster-python" -u "$repo/tests/$probe" "$app" "$model"
