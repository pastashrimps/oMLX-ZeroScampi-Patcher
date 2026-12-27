"""Real ZeroPruned release validation using the reader installed in an app copy."""

import json
import sys
from pathlib import Path

from omlx._torch_stub import install

install()
from omlx.patches.mistral_large5.p64 import policy
from omlx.patches.mistral_large5.p64.format import inspect

app = Path(sys.argv[1]).resolve(strict=True)
root = Path(sys.argv[2]).absolute()
assert Path(policy.__file__).resolve().is_relative_to(app)
config = json.loads((root / "config.json").read_bytes())
label, stamps = policy.metadata(root, config)
shards = inspect(root, config, scales=True)
policy.stable(root, stamps)
print(
    "Verified",
    label,
    len(shards),
    "shards",
    sum(map(len, shards.values())),
    "tensors including packed scales",
)
