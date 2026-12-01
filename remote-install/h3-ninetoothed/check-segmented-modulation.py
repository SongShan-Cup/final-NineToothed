"""Measure the four modulation consumers on the frozen first-step run layout."""

import argparse
import ctypes
import json
from pathlib import Path
import statistics
import time
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--project", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--library-dir", type=Path, help="Directory of the two fusion libraries under test")
args = parser.parse_args()
a = args.project / "audit"
cap = a / "20261130-adaln/capture"
gcap = a / "20261130-gated/capture"
libs = args.library_dir or a / "20261130-adaln/clean-install/lib"
args_in = torch.load(a / "20261102-fix/native-first-input.pt", map_location="cpu", weights_only=False)[
    "kwargs"
]
idx = (args_in["timestep_indices"] * 3 + args_in["token_tags"]).flatten()
rows = len(idx)
width = int((cap / "shape.txt").read_text().split()[1])
runs = []
for i in range(rows):
    ix = int(idx[i])
    if not runs or ix != runs[-1][2]:
        runs.append([i, 1, ix])
    else:
        runs[-1][1] += 1


def mapped(path):
    return torch.from_file(str(path), size=rows * width, dtype=torch.bfloat16).view(rows, width)


def bind(lib, name, trailing):
    fn = getattr(ctypes.CDLL(str(libs / lib)), name)
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_int64] * trailing
    return fn


ada = bind("libh3_nt_adaln.so", "h3_nt_adaln", 2)
gate = bind("libh3_nt_gated.so", "h3_nt_gated_residual", 1)
table = torch.zeros(int(idx.max()) + 1, 6, width, dtype=torch.bfloat16)
for slot, path in enumerate((cap / "shift.bf16", cap / "scale.bf16", gcap / "gate.bf16")):
    vals = mapped(path)
    for first, count, ix in runs:
        table[ix, slot] = vals[first]
    for first, count, ix in runs:
        assert torch.equal(vals[first : first + count], table[ix, slot].expand(count, width))
table[:, 3:] = table[:, :3]
table = table.cuda()
x = mapped(cap / "normalized.bf16").cuda()
branch = mapped(gcap / "branch.bf16").cuda()
res = mapped(gcap / "residual.bf16").cuda()
indices = idx.cuda()


def outputs():
    return [torch.empty_like(x) for _ in range(4)]


baseline = outputs()
segmented = outputs()
stream = torch.cuda.current_stream().cuda_stream


def apply(buf, first, count, entry, stride, targets):
    offs = first * width * 2
    for phase in (0, 1):
        shift = buf.data_ptr() + (entry * 6 + 3 * phase) * width * 2
        status = ada(
            stream,
            x.data_ptr() + offs,
            shift + width * 2,
            shift,
            targets[2 * phase].data_ptr() + offs,
            count,
            width,
            stride,
            stride,
        )
        if status != 0:
            raise RuntimeError(f"ada launch failed: {status}")
        status = gate(
            stream,
            res.data_ptr() + offs,
            shift + width * 4,
            branch.data_ptr() + offs,
            targets[2 * phase + 1].data_ptr() + offs,
            count,
            width,
            stride,
        )
        if status != 0:
            raise RuntimeError(f"gate launch failed: {status}")


def base():
    expanded = torch.index_select(table, 0, indices)
    apply(expanded, 0, rows, 0, 6 * width, baseline)


def candidate():
    for first, count, ix in runs:
        apply(table, first, count, ix, 0, segmented)


torch.cuda.synchronize()
samples = {"expanded": [], "segmented": []}
allocated = {}
for it in range(11):
    cases = [("expanded", base), ("segmented", candidate)]
    for name, fn in cases if it % 2 == 0 else reversed(cases):
        torch.cuda.reset_peak_memory_stats()
        m = torch.cuda.memory_allocated()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1e3
        allocated[name] = torch.cuda.max_memory_allocated() - m
        if it >= 2:
            samples[name].append(ms)
equal = [torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(baseline, segmented)]
assert all(equal)
args.output.write_text(
    json.dumps(
        dict(
            shape=[rows, width],
            runs=runs,
            bitwise_equal=equal,
            samples_ms=samples,
            medians_ms={k: statistics.median(v) for k, v in samples.items()},
            extra_peak_bytes=allocated,
            inputs="Frozen first-step indices, captured first AdaLN and gate rows repeated for second phase; baseline uses torch.index_select.",
        ),
        indent=2,
    )
)
