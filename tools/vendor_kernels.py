"""Rebuild the checked-in kernel subset from a local, pinned vMLX checkout."""

import argparse
import subprocess
from pathlib import Path

PIN = "0291a23318619cbccda3336e5a74861caf65ce10"
OUT = Path(__file__).resolve().parents[1] / "adapters/ling_jang/kernels"
FILES = [
    "jangt/switch",
    "jangt/prefill",
    "jangt/v2core",
    "jangt/v2l",
    "jangt/fast_decode",
    "jangt/grouped_decode",
    "jangt/moe_kernels",
    "jangh/switch",
    "jangh/kernels",
    "jangh/format",
    "jangh/contract",
    "jangh/runtime_identity",
    "metal/affine_moe_expert_tiles",
    "metal/moe_combine",
]


def subset(name, raw):
    # Line selections refer only to PIN. Input must match the upstream Git blob.
    lines = raw.splitlines()
    if name == "jangt/switch":

        def remove(first, last, replacement=""):
            lines[first - 1 : last] = [replacement] + [""] * (last - first)

        remove(768, len(lines))
        remove(184, 284)
        remove(345, 346)
        remove(398, 399)
        remove(
            466,
            483,
            '        # BF16 activation prefill only.\n        bm = 32 if (not use_nax or (self.gu_fmt == "jangt" and self.dn_fmt == "jangt" and M < 40 * self.E)) else 64',
        )
        for a, b in [(513, 539), (595, 620), (654, 660), (673, 678)]:
            remove(a, b)
        for n in (540, 621):
            lines[n - 1] = lines[n - 1].replace("elif ", "if ")
        raw = "\n".join(line for line in lines if line != "")
        # Both JANGH and JANGT occur in all three projection roles.
        raw = (
            raw[: raw.index("# native projection groups:")]
            + """
def group_format(entry: dict) -> str:
    mode = entry.get("mode")
    if mode not in ("jangt", "jangtq2"):
        raise ValueError(f"Unsupported Ling expert format {mode!r}")
    return mode

"""
            + raw[raw.index("def nax_prefill(") :]
        )
        for start, end, replacement in [
            ('        elif self.gu_fmt == "native":', "        else:", ""),
            ('        elif self.dn_fmt == "native":', "        else:", ""),
            (
                '        if self.gu_fmt == "native":',
                '        elif self.gu_fmt == "jangt":',
                '        if self.gu_fmt == "jangt":',
            ),
            (
                '        if self.dn_fmt == "native":',
                '        elif self.dn_fmt == "jangt":',
                '        if self.dn_fmt == "jangt":',
            ),
        ]:
            pos = raw.index(start)
            tail = raw.index(end, pos) + (len(end) if replacement else 0)
            raw = raw[:pos] + replacement + raw[tail:]
        raw = raw.replace("\n    def ", "\n\n    def ").replace(
            "\nclass ", "\n\n\nclass "
        )
        raw = raw.replace(
            '            ro_jh = (use_nax and plan is not None and self.dn_fmt == "jangtq2" and self.I % 64 == 0)\n',
            "",
        )
    elif name == "jangt/prefill":
        # One threadgroup iterates the tile, including the two-SG outlier tile.
        raw = raw.replace("idx_x += 128u", "idx_x += uint(WM * WN * 32)", 1)
    elif name == "jangh/switch":
        raw = raw[: raw.index("def rotate_rows(")]
    elif name == "jangh/kernels":
        raw = (
            raw[: raw.index("def _dedup_down_enabled(")]
            + raw[raw.index("def gather_qmv_weighted_down(h,") :]
        )
        raw = (
            raw[: raw.index("    min_t = int(os.environ.get('VMLX_JANGH_DEDUP_MIN_T'")]
            + raw[
                raw.index(
                    "    yz = bool(slot_fastest)",
                    raw.index("def gather_qmv_weighted_down(h,"),
                ) :
            ]
        )
    elif name == "metal/affine_moe_expert_tiles":
        raw = "\n".join(lines[:41] + ["", ""] + lines[2100:2284])
    raw = raw.replace("from vmlx_engine.", "from omlx.patches.ling_jang.kernels.")
    raw = "\n".join(line.rstrip() for line in raw.splitlines()).rstrip() + "\n"
    compile(raw, name, "exec")
    return (
        f"# Modified for oMLX Model Patcher. Derived from jjang-ai/vmlx @ {PIN}.\n"
        + raw
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument(
        "--engine",
        type=Path,
        help="Alternative local mirror of vmlx_engine, checked against Git",
    )
    args = parser.parse_args()
    engine = args.engine or args.checkout / "vmlx_engine"

    def read(path, filename):
        def git(*argv):
            return subprocess.check_output(
                ["git", "-C", str(args.checkout), *argv]
            ).strip()

        if git("hash-object", str(path.resolve())) != git(
            "rev-parse", f"{PIN}:{filename}"
        ):
            raise ValueError(f"Wrong vMLX blob for {filename}")
        return path.read_text()

    files = {
        name + ".py": subset(
            name, read(engine / (name + ".py"), f"vmlx_engine/{name}.py")
        )
        for name in FILES
    }
    for doc in ("LICENSE", "NOTICE"):
        source = (
            args.checkout / doc if not args.engine else engine.parent / ("vMLX-" + doc)
        )
        files[doc] = read(source, doc)
    for name, value in files.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        (path.parent / "__init__.py").write_text("")
        path.write_text(value)


if __name__ == "__main__":
    main()
