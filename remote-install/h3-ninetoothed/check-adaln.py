"""Compare the H3 BF16 AdaLN kernel to the three InfiniCore operations."""
import argparse
import ctypes
import json
from pathlib import Path
import statistics
import time

import infinicore as ic
import torch


def wrap(tensor):
    return ic.from_torch(tensor).as_strided(list(tensor.shape), list(tensor.stride()))


def check(kernel, rows, width, scale_pitch, shift_pitch, capture=None):
    shape = (1, rows, width)

    def load(name):
        if capture is None:
            return torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        path = capture / (name + ".bf16")
        assert path.stat().st_size == rows * width * 2
        return torch.from_file(str(path), size=rows * width, dtype=torch.bfloat16).reshape(shape).cuda()

    x = load("normalized")
    # In the H3 block, scale and shift are adjacent slices of the same table.
    if scale_pitch == shift_pitch and scale_pitch >= 2 * width:
        table = torch.empty((rows, scale_pitch), dtype=x.dtype, device=x.device)
        shift = table[:, :width].unsqueeze(0)
        scale = table[:, width:2 * width].unsqueeze(0)
    else:
        scale = torch.empty_strided(shape, (0, scale_pitch, 1), dtype=x.dtype, device=x.device)
        shift = torch.empty_strided(shape, (0, shift_pitch, 1), dtype=x.dtype, device=x.device)
    scale.copy_(load("scale"))
    shift.copy_(load("shift"))
    expected, fused, first, second = [torch.empty_like(x) for _ in range(4)]
    normalized, gain, bias, out, factor, product = map(wrap, (x, scale, shift, expected, first, second))
    scalar = torch.ones(1, dtype=x.dtype, device=x.device)
    one = ic.from_torch(scalar).as_strided(list(shape), [0, 0, 0])

    def original():
        ic.add(gain, one, out=factor)
        ic.mul(normalized, factor, out=product)
        ic.add(product, bias, out=out)

    args = (torch.cuda.current_stream().cuda_stream, x.data_ptr(), scale.data_ptr(), shift.data_ptr(),
            fused.data_ptr(), rows, width, scale_pitch, shift_pitch)

    def merged():
        status = kernel(*args)
        if status != 0:
            raise RuntimeError(f"AdaLN launch failed: {status}")

    times = {"original": [], "fused": []}
    calls = [("original", original), ("fused", merged)]
    torch.cuda.synchronize()
    for iteration in range(13):
        for name, call in (calls if iteration % 2 == 0 else reversed(calls)):
            start = time.perf_counter()
            call()
            torch.cuda.synchronize()
            if iteration >= 2:
                times[name].append((time.perf_counter() - start) * 1000)
    finite = bool(torch.isfinite(fused).all())
    equal = torch.equal(expected.view(torch.int16), fused.view(torch.int16))
    assert finite and equal, (shape, (fused.float()-expected.float()).abs().max().item())
    return dict(shape=shape, scale_stride=scale_pitch, shift_stride=shift_pitch, finite=finite,
                bitwise_equal=equal, median_ms={k: statistics.median(t) for k, t in times.items()}, samples_ms=times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lib = ctypes.CDLL(str(args.library.resolve()))
    kernel = lib.h3_nt_adaln
    kernel.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_int64] * 2
    ic.set_device(ic.device("cuda", 0))
    torch.manual_seed(42)
    results = [check(kernel, 3, 259, 6*259, 6*259), check(kernel, 7, 517, 1039, 1041)]
    if args.capture:
        dimensions = list(map(int, (args.capture / "shape.txt").read_text().split()))
        results.append(check(kernel, *dimensions, capture=args.capture))
    args.output.write_text(json.dumps(results, indent=2))
    print([r["median_ms"] for r in results])


if __name__ == "__main__":
    main()
