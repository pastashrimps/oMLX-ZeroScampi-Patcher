#!/bin/zsh -f
# Offline developer checks for this specific Option A build on the M5 Ultra.
# These diagnostics use the original 3.14 checkpoint and reference runtime.
set -euo pipefail
here="${0:A:h}"
app="/Applications/oMLX.app"
bin="$app/Contents/MacOS/omlx-cluster-python"
case "${1:-headers}" in
  headers) code=probe.py ;;
  draft) code=draftproof.py ;;
  blocks) code=blockproof.py ;;
  boundary) code=boundary.py ;;
  vision) code=visionproof.py ;;
  stream) code=streamproof.py ;;
  *) print -u2 'Usage: zsh -f run.zsh [headers|draft|blocks|boundary|vision|stream]'; exit 2 ;;
esac
model="${OPTION_A_MODEL:?Set OPTION_A_MODEL to the original 3.14 model directory}"
runtime="${OPTION_A_RUNTIME:?Set OPTION_A_RUNTIME to the directory containing vmlx_engine}"
# Resolve relative paths before switching to the isolated test directory.
model="${model:A}"
runtime="${runtime:A}"
[[ "$runtime" != *:* ]] || { print -u2 'The runtime must be a single PYTHONPATH entry.'; exit 1; }
[[ -x "$bin" && -e "$runtime/vmlx_engine/jangt/switch.py" && -e "$model/dspark/dspark_config.json" ]] || { print -u2 'Requires the installed oMLX app, Option A test runtime and original Ling bundle.'; exit 1; }
[[ -f "$app/Contents/Resources/omlx/patches/bailing_hybrid/dspark.py" ]] || { print -u2 'Missing the native Ling 3.3 DSpark implementation.'; exit 1; }
scratch="$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/ling-probe.XXXXXX")"
print "Results directory  $scratch"
cd "$scratch"
mkdir -p home
/usr/bin/env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin LANG=en_US.UTF-8 HOME="$scratch/home" OMLX_BASE_PATH="$scratch/home/profile" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$runtime" VMLX_AFFINE_PREFILL_INT8=0 VMLX_JANGT_PREFILL_INT8=0 VMLX_JANGH_PREFILL_INT8=0 "$bin" -u "$here/$code" "$model" 2>&1 | /usr/bin/tee "$scratch/$code.log"
