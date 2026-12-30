"""The default segmentation: split consensus of two block layouts (FFN-style, Januszewski et al., Nat. Methods 2018).

Blockwise post-processing makes some of its errors at block faces, and where they happen depends on where the faces
are. The fragment-graph mutex watershed (liconn_seg/fast_post.run_fragment_graph) mostly makes false *merges* there.
So the volume is segmented twice with the same pipeline and parameters, once on the block grid anchored at the
volume origin and once on a grid shifted by half a fragment block (64 voxels: the affinities are prepended with 64
voxels of zeros on each axis -- no attractive edge reaches into the volume, since our affinity at p is the pair
(p, p + e) -- and the result cropped back). The two are combined with FFN's own split consensus
(third_party/ffn ffn.inference.segmentation.split_segmentation_by_intersection, commit e0e4846, which FFN uses to
cancel merges made by only one of two inference passes): every (id1, id2) overlap becomes its own object, pieces
smaller than 20,000 voxels are removed (the pipeline's own size rule). A merge survives only if both layouts make it.

Nothing is set on the GT: the mutex watershed priorities (short attract with a, long repel with 1 - a), the 20k size
rule (model card) and the half-block shift are fixed by design. Measured on the GT box against the single-layout
pipeline: held-out merged GT pairs 169 -> 113, tune 351 -> 198; held-out ERL 2.50 -> 2.53 um
(studies/comparative).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import zarr

from ..common import ROOT, rel

SHIFT = 64


def shifted_affs(src_store: Path, dst_store: Path, shift: int = SHIFT) -> Path:
    """Copy of the affinities with `shift` voxels of zeros prepended on each spatial axis."""
    src = zarr.open_array(str(src_store), mode="r")
    C, Z, Y, X = src.shape
    dst = zarr.create_array(str(dst_store), shape=(C, Z + shift, Y + shift, X + shift), chunks=(C, 128, 128, 128),
                            dtype=src.dtype, fill_value=0, overwrite=True)
    for z0 in range(0, Z, 128):
        dst[:, shift + z0:shift + min(z0 + 128, Z), shift:, shift:] = src[:, z0:z0 + 128]
    dst.attrs.update(dict(src.attrs))
    dst.attrs["offset"] = [0, 0, 0]
    return dst_store


def split_consensus(a_store: Path, b_store: Path, b_shift: int, min_size: int) -> np.ndarray:
    for d in ("third_party/connectomics", "third_party/ffn"):
        if str(ROOT / d) not in sys.path:
            sys.path.insert(0, str(ROOT / d))
    from ffn.inference import segmentation as ffn_seg

    a = zarr.open_array(str(a_store), mode="r")[:].astype(np.uint64)
    b = zarr.open_array(str(b_store), mode="r")[b_shift:, b_shift:, b_shift:]
    b = np.ascontiguousarray(b).astype(np.uint64)
    assert a.shape == b.shape, (a.shape, b.shape)
    ffn_seg.split_segmentation_by_intersection(a, b, min_size)  # a is modified in place
    return a


def run_consensus(affs_store: Path, out: Path, workers: int = 32, min_size: int = 20000,
                  keep_intermediates: bool = True, block: int = 128) -> tuple[Path, dict]:
    """block: fragment block size (128 default); the second layout is shifted by half a block."""
    from ..common import git_commit, write_ome_group
    from .fragments import run_fragment_graph

    out = Path(out)
    work = out.parent / f"{out.stem}_work"
    work.mkdir(parents=True, exist_ok=True)
    secs = {}
    t0 = time.perf_counter()
    shift = SHIFT if block == 128 else block // 2
    seg_a = run_fragment_graph(Path(affs_store), work / "grid0.zarr", workers, score=False, block=block)
    secs["layout_0"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    sh = shifted_affs(Path(affs_store), work / "affs_shift.zarr/affs/s0", shift)
    seg_b = run_fragment_graph(sh, work / f"grid{shift}.zarr", workers, score=False, block=block)
    shutil.rmtree(work / "affs_shift.zarr")  # 7 GB, only needed for layout 2
    secs["layout_shifted"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    seg = split_consensus(seg_a, seg_b, shift, min_size)
    secs["consensus"] = time.perf_counter() - t2
    src = zarr.open_array(str(affs_store), mode="r").attrs
    g = zarr.open_group(str(out), mode="w")
    s0 = g.create_array(name="segmentation/s0", shape=seg.shape, chunks=(128, 128, 128), dtype=np.uint64)
    s0[:] = seg
    s0.attrs.update({"offset": list(src["offset"]), "voxel_size": list(src["voxel_size"]),
                     "axis_names": ["z", "y", "x"], "units": ["nm"] * 3})
    secs["total"] = time.perf_counter() - t0
    meta = {"stage": "final segmentation", "method": "split consensus of two block layouts (FFN-style)",
            "affinities": rel(affs_store), "shift_voxels": shift, "block": block, "min_size": min_size,
            "steps": [f"layout 1: fragment-graph mutex watershed (Volara ExtractFrags, biases 0 / -1, {block}^3 blocks, "
                      "context 16 -> EdgeTables -> graph MWS -> delete < 20k -> Volara Relabel), grid at the origin",
                      f"layout 2: the same on a grid shifted by {shift} voxels (zero-padded affinities, cropped back)",
                      f"FFN split_segmentation_by_intersection (ffn e0e4846), min size {min_size}"],
            "no_parameter_tuned_on_gt": True, "seconds": secs, "git_commit": git_commit(),
            "intermediates": [rel(work / "grid0.zarr"), rel(work / f"grid{shift}.zarr")]}
    write_ome_group(out / "segmentation", src["voxel_size"], src["offset"], extra=meta)
    if not keep_intermediates:
        shutil.rmtree(work)
    return out / "segmentation/s0", meta
