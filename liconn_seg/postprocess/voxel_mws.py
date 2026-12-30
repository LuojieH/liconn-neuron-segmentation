"""Voxel-level (block-free, fragment-free) mutex watershed: the exact reference for the blockwise methods.

mia-evals' streamed implementation (postprocess.mws_stream.segment_streaming, commit bba3598): every voxel edge is
written to disk in priority buckets, then one global union-find pass runs in exact canonical order. Same priorities
as the blockwise methods (short-range attract with a, long-range repel with 1 - a, stride 1), then segments
< `min_size` voxels deleted (mia-evals drop_small_components).

It does not scale: the kernel stores 2.4-4.6 mutex pairs per voxel, ~300-365 bytes a voxel in all, so the whole
1.53-gigavoxel volume (~450 GB) does not fit in 251 GB of RAM. It runs on a sub-volume; the default CROP
(z 22-865, y 300-1000, x 330-1000 at 8 nm, 395 M voxels, ~125 GB) holds the whole GT box.
"""
from __future__ import annotations

import resource
import shutil
import time
from pathlib import Path

import numpy as np
import zarr

CROP = ((22, 865), (300, 1000), (330, 1000))  # 8 nm voxels (z, y, x); contains the GT box


def run_voxel_mws(affs_store: Path, out: Path, crop=CROP, min_size: int = 20000) -> tuple[Path, dict]:
    """Exact mutex watershed on `crop` of the affinities. Writes <out>/segmentation/s0; returns (path, meta)."""
    from ..common import git_commit, rel, write_ome_group
    from .stitch import _mia

    _, order = _mia()  # adds mia-evals to sys.path; channel order of its offsets
    from postprocess.mws_stream import segment_streaming
    from postprocess.size_filter import drop_small_components

    out = Path(out)
    affs = zarr.open_array(str(affs_store), mode="r")
    vs = [int(v) for v in affs.attrs.get("voxel_size", [8, 8, 8])][-3:]
    lo = [c[0] for c in crop]
    shape = tuple(c[1] - c[0] for c in crop)

    def read_block(origin, size):
        sl = tuple(slice(lo[a] + origin[a], lo[a] + origin[a] + size[a]) for a in range(3))
        return affs[(slice(None),) + sl][order].astype(np.float32) / 255.0

    work = out.parent / f"{out.stem}_work"
    shutil.rmtree(work, ignore_errors=True)
    t0 = time.perf_counter()
    labels, stats = segment_streaming(read_block, shape, work, block=256)
    t_mws = time.perf_counter() - t0
    shutil.rmtree(work, ignore_errors=True)
    seg = drop_small_components(labels, min_size)
    del labels
    g = zarr.open_group(str(out), mode="w")
    arr = g.create_array(name="segmentation/s0", shape=seg.shape, dtype=seg.dtype, chunks=(128, 128, 128))
    arr[:] = seg
    off = [x * v for x, v in zip(lo, vs)]
    arr.attrs.update({"offset": off, "voxel_size": vs, "axis_names": ["z", "y", "x"], "units": ["nm"] * 3})
    meta = {"stage": "final segmentation", "method": "exact mutex watershed (mia-evals mws_stream), no blocks",
            "affinities": rel(affs_store), "crop_voxels_zyx": [list(c) for c in crop], "min_size": min_size,
            "steps": ["mia-evals segment_streaming: all voxel edges, priority buckets on disk, one global pass "
                      "(short attract with a, long repel with 1 - a, stride 1, canonical tie order)",
                      f"delete segments < {min_size} voxels (mia-evals drop_small_components)"],
            "stats": stats, "seconds": {"mws": t_mws, "total": time.perf_counter() - t0},
            "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "git_commit": git_commit()}
    write_ome_group(out / "segmentation", vs, off, extra=meta)
    return out / "segmentation/s0", meta
