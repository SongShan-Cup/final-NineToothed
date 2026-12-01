"""Evaluate the captured Qwen P x V against CPU FP64 and InfiniCore on one GPU."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
import infinicore as ic

parser = argparse.ArgumentParser()
parser.add_argument("--capture", type=Path, required=True)
parser.add_argument("--library", type=Path, required=True)
parser.add_argument("--result", type=Path, required=True)
a = parser.parse_args()


def read(name, shape):
    path = a.capture / (name + ".bf16")
    dims, strides = [
        list(map(int, l.split())) for l in path.with_suffix(".bf16.info").read_text().splitlines()
    ]
    assert dims == list(shape) and strides[-2:] == [shape[2], 1]
    assert path.stat().st_size == 2 * shape[1] * shape[2]
    cpu = torch.from_file(str(path), size=shape[1] * shape[2], dtype=torch.bfloat16).view(shape)
    return cpu, strides


p, ps = read("P", (1, 5664, 708))
v, vs = read("V", (1, 708, 128))
y, ys = read("Y", (1, 5664, 128))
ref = p.double() @ v.double()
torch.cuda.set_device(0)
ic.set_device(ic.device("cuda", 0))


def upload(t, strides):
    g = torch.empty_strided(t.shape, strides, device="cuda", dtype=t.dtype)
    return g.copy_(t)


pg, vg = upload(p, ps), upload(v, vs)
ntout = torch.empty_like(y, device="cuda")
native = torch.empty_like(ntout)


def wrap(t):
    return ic.from_torch(t).as_strided(list(t.shape), list(t.stride()))


pi, vi, yi = map(wrap, [pg, vg, native])
fn = ctypes.CDLL(str(a.library)).h3_nt_qwen_pv
fn.argtypes = [ctypes.c_void_p] * 4
args = (torch.cuda.current_stream().cuda_stream, pg.data_ptr(), vg.data_ptr(), ntout.data_ptr())


def launch_nt():
    status = fn(*args)
    if status != 0:
        raise RuntimeError(f"Qwen P×V launch failed: {status}")


def launch_ic():
    ic.matmul(pi, vi, out=yi)


cases = {"nine": (launch_nt, ntout), "native": (launch_ic, native)}
times = {k: [] for k in cases}
hashes = {k: set() for k in cases}
last = {}
for it in range(25):
    for name, (call, output) in list(cases.items())[:: 1 if it % 2 == 0 else -1]:
        output.fill_(float("nan"))
        torch.cuda.synchronize()
        t = time.perf_counter()
        call()
        torch.cuda.synchronize()
        if it >= 4:
            times[name].append((time.perf_counter() - t) * 1e3)
        cpu = output.cpu().contiguous()
        h = hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
        hashes[name].add(h)
        last[name] = cpu


def metrics(x, r):
    diff = x.double() - r.double()
    return dict(
        max_abs=diff.abs().max().item(),
        relative_rmse=(diff.norm() / r.double().norm()).item(),
        different=int((diff != 0).sum()),
    )


r = dict(
    capture=str(a.capture),
    strides=dict(P=ps, V=vs, Y=ys),
    dtype="BF16",
    cpu_reference="FP64 matmul",
    library_sha256=hashlib.sha256(a.library.read_bytes()).hexdigest(),
    medians_ms={k: statistics.median(v) for k, v in times.items()},
    samples_ms=times,
    output_hashes={k: sorted(v) for k, v in hashes.items()},
    capture_vs_fp64=metrics(y, ref),
    versus_fp64={k: metrics(x, ref) for k, x in last.items()},
    versus_capture={k: metrics(x, y) for k, x in last.items()},
)
a.result.write_text(json.dumps(r, indent=2))
# 哈希检查重复性；独立 FP64 参考另检数值，避免稳定地给出错误答案。
if len(hashes["nine"]) != 1 or not torch.isfinite(last["nine"]).all():
    raise AssertionError("Qwen P×V output changed or contains a non-finite value")
if not r["versus_fp64"]["nine"]["relative_rmse"] <= 0.004:
    raise AssertionError("Qwen P×V exceeded the BF16 relative-RMSE tolerance")
