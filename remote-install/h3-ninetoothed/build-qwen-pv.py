"""Compile the shipped ntops fixed-order GEMM through the project's Hygon AOT shim."""

import argparse
from pathlib import Path
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from unittest.mock import patch
from types import SimpleNamespace
from triton.backends.compiler import GPUTarget
import ninetoothed as nt


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--source", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    a = arg.parse_args()
    sys.path.insert(0, str(a.source / "InfiniCore/src/infinicore/ops/multi_head_attention/ninetoothed"))
    import build_hygon as aot

    mm_file = importlib.metadata.distribution("ntops").locate_file("ntops/kernels/mm.py")
    spec = importlib.util.spec_from_file_location("h3_ntops_mm", mm_file)
    mm = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mm
    spec.loader.exec_module(mm)
    dest = a.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    aot.generation.CACHE_DIR = dest
    nt_args = mm.premake(
        input_precision=2, dtype=nt.bfloat16, block_size_m=32, block_size_n=32, block_size_k=32
    )
    # K=708 不能被 32 整除。末块越界的 P、V 必须补零，否则会污染归约结果。
    for operand in nt_args[2][:2]:
        operand.other = 0
    # Compilation explicitly targets the worker ISA, requiring no active GPU.
    driver = SimpleNamespace(
        active=SimpleNamespace(
            get_current_device=lambda: 0,
            utils=SimpleNamespace(get_device_properties=lambda device: {}),
            get_current_target=lambda: GPUTarget("hip", "gfx936", 64),
        )
    )
    with patch.object(aot.triton.runtime, "driver", driver):
        name, record = aot.compile_variant(dest, "h3_nt_qwen_pv", *nt_args, ("q", "k", "out", "precision"))
    (dest / "manifest.json").write_text(json.dumps(record, indent=2))
    (dest / "h3_nt_attention.h").write_text(aot.HEADER)
    dtk = Path(os.environ["DTK_ROOT"])
    subprocess.run(
        [
            "c++",
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-D__HIP_PLATFORM_AMD__",
            f"-I{dest}",
            f"-I{dtk}/include",
            str(dest / (name + ".cpp")),
            str(Path(__file__).with_name("qwen-pv.cc")),
            f"-L{dtk}/lib",
            "-lamdhip64",
            "-o",
            str(dest / "libh3_qwen_pv.so"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
