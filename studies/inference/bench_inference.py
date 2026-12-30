"""Single-GPU forward-pass benchmark of the affinity model: batch size, torch.compile, attention backend.

Times only the network on random 256^3 inputs (bf16 autocast, as in liconn_seg/inference.py), after warm-up,
and checks that each variant reproduces the batch-1 eager logits.

Usage: CUDA_VISIBLE_DEVICES=0 python studies/inference/bench_inference.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from liconn_seg.common import rel  # noqa: E402
from liconn_seg.common import load_model  # noqa: E402


def bench(fn, x, reps=5):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(2):
            out = fn(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            out = fn(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps / x.shape[0], out


def main():
    torch.manual_seed(0)
    net, _ = load_model("cuda")
    x1 = torch.rand(1, 1, 256, 256, 256, device="cuda")
    res = {}
    ref = None
    for bs in (1, 2, 4):
        x = x1.expand(bs, -1, -1, -1, -1).contiguous()
        torch.cuda.reset_peak_memory_stats()
        try:
            dt, out = bench(net, x)
        except torch.OutOfMemoryError:
            print(f"eager bs{bs}: out of memory", flush=True)
            torch.cuda.empty_cache()
            break
        if ref is None:
            ref = out[:1].float()
        err = (out[:1].float() - ref).abs().max().item()
        res[f"eager_bs{bs}"] = {"s_per_window": dt, "peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                                "max_abs_logit_diff": err}
        print(f"eager bs{bs}: {dt:.3f} s/window, peak {res[f'eager_bs{bs}']['peak_GB']:.1f} GB, diff {err:.3g}",
              flush=True)
    t0 = time.perf_counter()
    cnet = torch.compile(net)
    for bs in (1, 2):
        x = x1.expand(bs, -1, -1, -1, -1).contiguous()
        torch.cuda.reset_peak_memory_stats()
        try:
            dt, out = bench(cnet, x)
        except torch.OutOfMemoryError:
            print(f"compiled bs{bs}: out of memory", flush=True)
            torch.cuda.empty_cache()
            break
        err = (out[:1].float() - ref).abs().max().item()
        res[f"compiled_bs{bs}"] = {"s_per_window": dt, "peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                                   "max_abs_logit_diff": err, "compile_plus_bench_s": time.perf_counter() - t0}
        print(f"compiled bs{bs}: {dt:.3f} s/window, diff {err:.3g} (incl. compile {time.perf_counter() - t0:.0f} s)",
              flush=True)
    out = ROOT / "outputs/bench_inference.json"
    out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), **res}, indent=1))
    print("wrote", rel(out))


if __name__ == "__main__":
    main()
