"""Build the optional BF16 H3 gated residual for Hygon."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import ninetoothed as nt
import ninetoothed.language as ntl

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "InfiniCore/src/infinicore/ops/multi_head_attention/ninetoothed"))
import build_hygon as aot


def arrangement(residual, gate, branch, out):
    return tuple(x.tile((1, 1, 1, 2048)) for x in (residual, gate, branch, out))


def application(residual, gate, branch, out):
    # 九齿按赋值识别输出张量；先舍入乘积，再累加，与原 BF16 两算子一致。
    product = ntl.cast(ntl.cast(gate, ntl.float32) * ntl.cast(branch, ntl.float32), ntl.bfloat16)
    out = ntl.cast(residual, ntl.float32) + ntl.cast(product, ntl.float32)  # noqa: F841


def adaln(normalized, scale, shift, out):
    # The original three BF16 operators each round their output.
    factor = ntl.cast(1.0 + ntl.cast(scale, ntl.float32), ntl.bfloat16)
    scaled = ntl.cast(ntl.cast(normalized, ntl.float32) * ntl.cast(factor, ntl.float32), ntl.bfloat16)
    out = ntl.cast(scaled, ntl.float32) + ntl.cast(shift, ntl.float32)  # noqa: F841


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operator", choices=("gated", "adaln"), default="gated")
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    aot.generation.CACHE_DIR = dest
    tensors = [nt.Tensor(shape=(1, 1, None, None), dtype=nt.bfloat16) for _ in range(4)]
    kernel = adaln if args.operator == "adaln" else application
    name, manifest = aot.compile_variant(dest, f"h3_nt_{args.operator}_bf16", arrangement, kernel,
                                         tensors, ("q", "k", "v", "out"))
    (dest / "h3_nt_attention.h").write_text(aot.HEADER)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    dtk = Path(os.environ["DTK_ROOT"])
    adapter = Path(__file__).with_name("adaln.cc" if args.operator == "adaln" else "gated-residual.cc")
    subprocess.run(["c++", "-std=c++17", "-fPIC", "-shared", "-O2", "-D__HIP_PLATFORM_AMD__",
                    f"-I{dtk}/include", f"-I{dest}", str(dest / f"{name}.cpp"), str(adapter),
                    f"-L{dtk}/lib", "-lamdhip64", "-o", str(dest / f"libh3_nt_{args.operator}.so")], check=True)


if __name__ == "__main__":
    main()
