"""Step 2: blockwise affinity prediction over the whole 8 nm volume with Volara.

Usage: CUDA_VISIBLE_DEVICES=0 python pipeline/02_predict.py [--container outputs/liconn10f.zarr] [--roi z0 y0 x0 dz dy dx]
       [--context 64] [--out other.zarr] [--blend [--block 512]] [--fast [--batch 2] [--no-compile] [--gpus 0 1 2 3]]
--gpus: block-parallel multi-GPU inference, one daisy worker per listed GPU (same blocks and output).
--roi (nm) restricts the run, e.g. for a quick test. --context: voxels of the 256^3 window discarded on each side
(written block = 256 - 2 * context). --blend uses the model card's tiling instead: 256^3 tiles at stride 128 on a
lattice anchored at the volume origin, overlapping tiles averaged with mia-train's ramp weights (--block sets the
daisy block, which changes only the cost, not the values). --out writes the affinities to another container (raw is read from --container). Re-running resumes: finished blocks are skipped
(Volara's blocks_done cache); use --fresh to start over.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import zarr
from funlib.geometry import Roi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liconn_seg.common import MODEL_DIR, OFFSETS_ZYX, ROOT, git_commit, rel, write_ome_group  # noqa: E402
from liconn_seg.inference import AffinityPredict, BlendedAffinityPredict, FastAffinityPredict  # noqa: E402
from volara.datasets import Affs, Raw  # noqa: E402
from volara.logging import set_log_basedir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", default=str(ROOT / "outputs/liconn10f.zarr"))
    ap.add_argument("--roi", type=int, nargs=6, default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--context", type=int, default=64, help="per side; the window is always 256^3")
    ap.add_argument("--out", default=None, help="container for the affinities (default: --container)")
    ap.add_argument("--blend", action="store_true", help="linearly blended overlapping tiles (model card recipe)")
    ap.add_argument("--block", type=int, default=512, help="--blend: daisy block edge in voxels")
    ap.add_argument("--fast", action="store_true", help="single-GPU fast path (same windows and output): 256^3 "
                    "blocks read once, GPU normalisation, batched + compiled model, one zarr write per block")
    ap.add_argument("--batch", type=int, default=2, help="--fast: windows per forward pass")
    ap.add_argument("--no-compile", action="store_true", help="--fast: skip torch.compile")
    ap.add_argument("--gpus", type=int, nargs="+", default=None,
                    help="--fast: run one daisy worker per listed GPU (block-parallel multi-GPU inference); "
                         "default: one process on the current GPU")
    args = ap.parse_args()
    src = Path(args.container)
    c = Path(args.out) if args.out else src
    window = 256
    block = window - 2 * args.context
    assert block > 0 and block % 8 == 0, f"context {args.context} gives a {block}^3 block"
    set_log_basedir(c.parent / f"{c.stem}_volara_logs")
    norm = zarr.open_array(str(src / "raw_8nm/s0"), mode="r").attrs["norm_bounds"]
    timing = c.parent / f"{c.stem}_predict_timing.jsonl"
    common = dict(raw=Raw(store=src / "raw_8nm/s0"), affs=Affs(store=c / "affs/s0", neighborhood=OFFSETS_ZYX),
                  norm_bounds=tuple(norm), roi=Roi(args.roi[:3], args.roi[3:]) if args.roi else None,
                  timing_file=timing)
    if args.blend:
        task = BlendedAffinityPredict(**common, block_size=(args.block,) * 3)
        tiling = (f"{window}^3 tiles at stride 128 on a lattice anchored at the volume origin (last tile flush with "
                  "the far face, no padding), sigmoid(0.2 * logit) of overlapping tiles averaged with mia-train's "
                  f"chessboard-distance ramp weights; daisy blocks of {args.block}^3, bf16 autocast")
    elif args.fast:
        task = FastAffinityPredict(**common, block_size=(2 * block,) * 3, context=(args.context,) * 3,
                                   batch=args.batch, compile=not args.no_compile, gpus=args.gpus,
                                   num_workers=len(args.gpus) if args.gpus else 1)
        tiling = (f"{window}^3 windows, central {block}^3 kept ({args.context} voxels context per side), "
                  f"mirror padding at volume edges, bf16 autocast; fast path: {2 * block}^3 daisy blocks, "
                  f"batch {args.batch}, torch.compile {not args.no_compile}"
                  + (f", {len(args.gpus)} GPU workers {args.gpus}" if args.gpus else ""))
    else:
        task = AffinityPredict(**common, block_size=(block,) * 3, context=(args.context,) * 3)
        tiling = (f"{window}^3 windows, central {block}^3 kept ({args.context} voxels context per side), "
                  "mirror padding at volume edges, bf16 autocast")
    if args.fresh:
        task.drop()
        timing.unlink(missing_ok=True)
    t0 = time.perf_counter()
    assert not args.gpus or args.fast, "--gpus needs --fast"
    task.run_blockwise(multiprocessing=bool(args.gpus))
    wall = time.perf_counter() - t0

    # ---- throughput report -----------------------------------------------------------------------------
    rows = [json.loads(line) for line in open(timing)] if timing.exists() else []
    vox = sum(r["voxels"] for r in rows)
    rd, cp, wr = (sum(r[k] for r in rows) for k in ("read_s", "compute_s", "write_s"))
    report = {
        "blocks": len(rows), "voxels_written": vox,
        "compute_only_vox_per_s": vox / cp if cp else None,
        "compute_plus_io_vox_per_s": vox / (rd + cp + wr) if rows else None,
        "seconds": {"read": rd, "compute": cp, "write": wr, "wall_this_run": wall},
        "note": "compute = normalise + pad + H2D + model (bf16) + sigmoid (+ blending) + D2H; " + tiling,
        "context_per_side": None if args.blend else args.context, "tiles_run": sum(r.get("tiles", 0) for r in rows),
    }
    print(json.dumps(report, indent=1))
    (c.parent / f"{c.stem}_predict_throughput.json").write_text(json.dumps(report, indent=1))

    # ---- metadata --------------------------------------------------------------------------------------
    arr = zarr.open_array(str(c / "affs/s0"), mode="r")
    write_ome_group(c / "affs", arr.attrs["voxel_size"], arr.attrs["offset"], channel_axis=True, extra={
        "model": "ai-hhmi/lmd-vitl-p8-affinity-lvd", "model_config": json.loads((MODEL_DIR / "config.json").read_text())["source"],
        "offsets_zyx_voxels": OFFSETS_ZYX, "offsets_note": "channel c at v: P(v and v + offset_c in the same object)",
        "encoding": "uint8 = round(255 * sigmoid(0.2 * logit))",
        "tiling": tiling,
        "input": rel(src / "raw_8nm/s0"), "norm_bounds": norm, "throughput": report, "git_commit": git_commit()})
    zarr.open_group(str(c), mode="a")  # make the container itself an explicit zarr v3 group
    print(f"affs {arr.shape} {arr.dtype} written; mean value {np.asarray(arr[:, ::8, ::8, ::8]).mean():.1f}")


if __name__ == "__main__":
    main()
