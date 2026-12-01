"""Time the split and fused kernels on one card, preserving the gate row pitch."""
import argparse
import ctypes as c
import json
from pathlib import Path
import statistics
import time

import torch
import infinicore as ic

parser = argparse.ArgumentParser()
parser.add_argument("--library", type=Path, required=True)
parser.add_argument("--capture", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
fn = c.CDLL(str(args.library.resolve())).h3_nt_gated_residual
fn.argtypes = [c.c_void_p]*5 + [c.c_int, c.c_int, c.c_int64]
ic.set_device(ic.device("cuda", 0))
torch.manual_seed(13)

def check(rows, width, stride, offset, capture=None):
    # The H3 gate is a narrow view into a tensor with six hidden-width slices.
    shape = (1, rows, width)
    storage = torch.empty((rows, stride),device="cuda",dtype=torch.bfloat16)
    gate = storage[:,offset:offset+width].unsqueeze(0)
    def load(name):
        if capture:
            return torch.from_file(str(capture/(name+".bf16")),size=rows*width,dtype=torch.bfloat16).reshape(shape).cuda()
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    residual, branch = load("residual"), load("branch")
    gate.copy_(load("gate"))
    tmp, ref, fused = [torch.empty_like(residual) for _ in range(3)]
    def wrap(t):
        return ic.from_torch(t).as_strided(list(t.shape), list(t.stride()))
    r,g,b,m,y = map(wrap,(residual,gate,branch,tmp,ref))
    params=(torch.cuda.current_stream().cuda_stream, residual.data_ptr(),gate.data_ptr(),
            branch.data_ptr(),fused.data_ptr(),rows,width,stride)
    def split():
        ic.mul(g,b,out=m)
        ic.add(r,m,out=y)
    def merged():
        status = fn(*params)
        if status != 0:
            raise RuntimeError(f"Gated residual launch failed: {status}")
    times = {"split":[],"fused":[]}
    torch.cuda.synchronize()
    for i in range(13):
        for key,call in ([("split",split),("fused",merged)] if i%2 == 0 else [("fused",merged),("split",split)]):
            start=time.perf_counter()
            call()
            torch.cuda.synchronize()
            if i >= 2:
                times[key].append((time.perf_counter()-start)*1000)
    equal=torch.equal(ref.view(torch.int16), fused.view(torch.int16))
    result = dict(shape=shape,gate_stride=stride,offset=offset,bitwise_equal=equal,
                  finite=bool(torch.isfinite(fused).all()),median_ms={k:statistics.median(v) for k,v in times.items()},
                  samples_ms=times)
    assert result["finite"] and equal,result
    return result

cases=[check(3,259,6*259,2*259),check(1,511,6*511,5*511)]
if args.capture:
    rows,width,stride=map(int,(args.capture/"shape.txt").read_text().split())
    cases.append(check(rows,width,stride,2*width,args.capture))
args.output.write_text(json.dumps(cases,indent=2))
print([(r["shape"],r["median_ms"]) for r in cases])
