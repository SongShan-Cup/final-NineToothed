"""Replay a frozen H3 first step on eight cards and compare the two output streams."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch

source = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(source / "remote-install/lib"))
from h3_config import require


def to_device(value):
    if isinstance(value, torch.Tensor):
        return value.to("cuda:0")
    if isinstance(value, dict):
        return {key: to_device(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(to_device(item) for item in value)
    return value


def metrics(value, reference):
    if value.shape != reference.shape:
        raise ValueError(f"Shape mismatch: {value.shape} versus {reference.shape}")
    actual = value.double().flatten()
    expected = reference.double().flatten()
    diff = actual - expected
    return {
        "finite": bool(torch.isfinite(actual).all()),
        "max_abs_error": diff.abs().max().item(),
        "relative_rmse": (diff.norm() / expected.norm()).item(),
        "cosine": torch.nn.functional.cosine_similarity(actual, expected, dim=0).item(),
    }


def synchronize(devices):
    # 八卡分别结束后才读主机时钟，避免遗漏仍在执行的分片或集合通信。
    for device in devices:
        torch.cuda.synchronize(device)


def main():
    baseline = Path("audit/20261102-fix")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=baseline / "native-first-input.pt")
    parser.add_argument("--reference", type=Path, default=baseline / "native-first-output.pt")
    parser.add_argument("--output-dir", type=Path, default=Path("audit/20261103-ninetoothed"))
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be nonnegative and --repeat must be positive")

    # 独立安装前缀优先于可编辑安装，防止测试误用旧扩展。
    if directory := os.environ.get("H3_EXTENSION_DIR"):
        expected_dir = Path(directory).resolve()
        sys.path.insert(0, str(expected_dir))
        import _infinilm

        if Path(_infinilm.__file__).resolve().parent != expected_dir:
            raise RuntimeError(f"Loaded unexpected InfiniLM extension: {_infinilm.__file__}")
    sys.path.insert(0, str(source / "InfiniLM/examples"))
    import minimax_h3 as entry
    from infinilm.multimodal.minimax_h3 import MiniMaxH3DiffusersAdapter, MiniMaxH3TransformerRunner

    devices = list(range(8))
    paths = entry.resolve_model_paths(require("H3_MODEL_ROOT"), "fl2va")
    runner = MiniMaxH3TransformerRunner(paths.transformer_dir, device="nvidia", tp_device_ids=devices)
    model = MiniMaxH3DiffusersAdapter(runner, dtype=entry.DTYPE).eval()
    library = Path(os.environ["INFINI_ROOT"]) / "lib/libh3_ninetoothed.so"
    count = ctypes.CDLL(str(library)).h3_nt_launch_count
    count.argtypes = [ctypes.c_int] * 3
    count.restype = ctypes.c_uint64

    batch = torch.load(args.input, map_location="cpu", weights_only=False)
    reference = torch.load(args.reference, map_location="cpu", weights_only=True)
    samples = []
    with torch.inference_mode():
        positional, keywords = to_device(batch["args"]), to_device(batch["kwargs"])
        synchronize(devices)
        counts_before = [count(i, 128, 0) for i in devices]
        for _ in range(args.warmup + args.repeat):
            start = time.perf_counter()
            out = model(*positional, **keywords)
            synchronize(devices)
            samples.append(time.perf_counter() - start)
        video, audio = out if isinstance(out, tuple) else (out.sample, out.audio_sample)
        values = (video.detach().cpu(), audio.detach().cpu())

    measured = samples[args.warmup :]
    reference_video, reference_audio = reference
    report = {"video": metrics(values[0], reference_video), "audio": metrics(values[1], reference_audio)}
    report["calls_by_device"] = {str(i): count(i, 128, 0) - counts_before[i] for i in devices}
    report["loaded_libraries"] = sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "libinfinicore_cpp_api" in line or "libh3_ninetoothed" in line
        }
    )
    with args.input.open("rb") as stream:
        report["input_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    report.update(warmup_s=samples[: args.warmup], times_s=measured, median_s=statistics.median(measured))
    report["pass"] = all(
        report[key]["finite"] and report[key]["relative_rmse"] < 0.05 and report[key]["cosine"] > 0.998
        for key in ("video", "audio")
    ) and all(report["calls_by_device"].values())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(values, args.output_dir / "ninetoothed-first-output.pt")
    result = json.dumps(report, indent=2)
    (args.output_dir / "first-step-comparison.json").write_text(result)
    print(result, flush=True)
    if not report["pass"]:
        raise RuntimeError("Frozen H3 first-step validation failed")


if __name__ == "__main__":
    main()
