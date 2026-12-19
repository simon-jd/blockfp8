"""Replay real block-scaled Qwen3-8B weights, one TP shard at a time."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import blockfp8

REVISION = "220b46e3b2180893580a4454f21f22d3ebb187d3"


def layer(root, index, layer_id, shard, tensor_parallel):
    prefix = f"model.layers.{layer_id}.self_attn."

    def packed(tail):
        tensors = []
        for key in ("q_proj", "k_proj", "v_proj"):
            name = prefix + key + "." + tail
            with safe_open(root / index[name], framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
                tensors.append(tensor.chunk(tensor_parallel, dim=0)[shard])
        return torch.cat(tensors).contiguous().cuda()

    # Widen BF16 checkpoint scales exactly to the FP32 kernel format.
    return packed("weight"), packed("weight_scale_inv").float()


def replay(weights, m, seed, profile):
    # 16 layers x 12 MiB or more exceeds the 4090 L2. No weight reordering
    # in the hot path. Inputs, outputs and scales retain their true layouts.
    gen = torch.Generator(device="cuda").manual_seed(seed)
    activations = [torch.randn(m, w.shape[1], device="cuda", dtype=torch.bfloat16,
                               generator=gen) for w, _ in weights]

    def call(i):
        return blockfp8.linear(activations[i], *weights[i])

    def sweep(count):
        for _ in range(count):
            for i in range(len(weights)):
                call(i)
        torch.cuda.synchronize()

    sweep(3)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = []
    for j in range(256):
        begin = perf_counter_ns()
        start.record()
        call(j % len(weights))
        end.record()
        end.synchronize()
        samples.append([(perf_counter_ns() - begin) / 1000, start.elapsed_time(end) * 1000])
    begin = perf_counter_ns()
    sweep(32)
    calls_s = 32 * len(weights) * 1e9 / (perf_counter_ns() - begin)
    sweep(2)
    digest = hashlib.sha256()
    for i in range(len(weights)):
        result = call(i)
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite output")
        digest.update(result.cpu().view(torch.uint8).numpy().tobytes())
    kernels = defaultdict(float)
    if profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            sweep(2)
        for event in prof.events():
            if event.device_type.name == "CUDA":
                kernels[event.name] += event.device_time_total / (2 * len(weights))
        if not kernels:
            raise RuntimeError("missing CUDA activities")
    n, k = weights[0][0].shape
    print(m, n, k, round(calls_s), sorted(kernels.values(), reverse=True)[:4], flush=True)
    return dict(m=m, n=n, k=k, calls_s=calls_s, samples_us=samples, kernels_us=kernels,
                output_sha256=digest.hexdigest(), peak_bytes=torch.cuda.max_memory_allocated())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    rows = []
    for tp in (2, 1):
        weights = [layer(args.model, index, i, args.seed % tp, tp) for i in range(16)]
        for m in (96, 128, 192, 256, 384, 512, 768):
            torch.cuda.reset_peak_memory_stats()
            rows.append(replay(weights, m, args.seed, args.profile))
        del weights
    info = dict(git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                python=platform.python_version(), platform=platform.platform(), seed=args.seed,
                revision=REVISION if args.model.name == REVISION else "local", rows=rows)
    args.output.write_text(json.dumps(info, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
