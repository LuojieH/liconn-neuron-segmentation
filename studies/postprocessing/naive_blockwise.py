"""Naive blockwise baseline: the mutex watershed in each block, with nothing joined across block faces.

Every scalable mutex-watershed pipeline here starts with a per-block voxel mutex watershed; they differ in how the
pieces are joined across faces. This baseline joins nothing, so it shows what the joining step (and then the
consensus) adds. Both versions reuse saved per-block results, so nothing is re-segmented:

  128^3  the default's first-layout fragments (outputs/consensus10f_work/grid0.zarr/fragments/s0): Volara
         ExtractFrags, mutex watershed in 128^3 blocks with 16 voxels of context, biases 0 / -1, each block's
         pieces kept as they are. Sizes from the fragment graph db.
  512^3  mia-evals' blockwise run before its stitch (outputs/stitch10f.zarr/local/s0 + stitch10f_work/seg_*.npz):
         exact mutex watershed per 512^3 block, no context. Global ids = local id + the block's cumulative cluster
         count (C order, as mia-evals); sizes from the per-block cluster sizes.

Then the same size rule as everywhere: segments < 20,000 voxels deleted. A block's pieces never leave it, so the
sizes are exact. Written on the GT box + 64 voxels (the scoring region).
Outputs: outputs/naive_blockwise.zarr/{b128,b512}/s0 (crops with offset); rows naive_b128, naive_b512 in crop_segs.py.
Usage (env liconn-seg): python studies/postprocessing/naive_blockwise.py
"""
from __future__ import annotations

import itertools
import json
import sqlite3
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/naive_blockwise.zarr"
MIN_SIZE = 20000
MARGIN = 64
LO = np.maximum(np.array([54, 364, 364]) - MARGIN, 0)
HI = np.minimum(np.array([54 + 605, 364 + 602, 364 + 602]) + MARGIN, [865, 1330, 1330])
SL = tuple(slice(int(a), int(b)) for a, b in zip(LO, HI))


def write(arr: np.ndarray, name: str, meta: dict) -> None:
    g = zarr.open_group(str(OUT), mode="a")
    a = g.create_array(name=f"{name}/s0", shape=arr.shape, chunks=(128, 128, 128), dtype=np.uint64, overwrite=True)
    a[:] = arr
    a.attrs.update({"offset": (LO * 8).tolist(), "voxel_size": [8, 8, 8], "axis_names": ["z", "y", "x"],
                    "units": ["nm"] * 3, **meta})


def keep_large(ids: np.ndarray, sizes: dict | np.ndarray, lookup_ids: np.ndarray | None = None) -> np.ndarray:
    if lookup_ids is None:  # sizes indexed by id
        big = sizes[ids] >= MIN_SIZE
    else:  # sorted id array + matching size array
        i = np.clip(np.searchsorted(lookup_ids, ids), 0, len(lookup_ids) - 1)
        big = (lookup_ids[i] == ids) & (sizes[i] >= MIN_SIZE)
    return np.where(big & (ids > 0), ids, 0).astype(np.uint64)


def b128() -> dict:
    w = ROOT / "outputs/consensus10f_work"
    con = sqlite3.connect(str(w / "grid0_graph.db"))
    nodes = np.array(con.execute("select id, size from nodes").fetchall(), dtype=np.int64)
    con.close()
    o = np.argsort(nodes[:, 0])
    frag = zarr.open_array(str(w / "grid0.zarr/fragments/s0"), mode="r")[SL].astype(np.int64)
    seg = keep_large(frag, nodes[o, 1], nodes[o, 0])
    write(seg, "b128", {"rule": "per-block mutex watershed (ExtractFrags 128^3, context 16), nothing joined, delete < 20k"})
    return {"fragments_in_crop": int(len(np.unique(frag))), "segments_kept": int(len(np.unique(seg)) - 1),
            "labelled_frac": float((seg > 0).mean())}


def b512() -> dict:
    w = ROOT / "outputs/stitch10f_work"
    local = zarr.open_array(str(ROOT / "outputs/stitch10f.zarr/local/s0"), mode="r")
    block = 512
    counts = [-(-s // block) for s in local.shape]
    grid = list(itertools.product(*[range(c) for c in counts]))  # C order, as mia-evals
    n, sizes = [], []
    for g in grid:
        with np.load(w / ("seg_" + "_".join(map(str, g)) + ".npz")) as r:
            n.append(int(r["clusters"]))
            sizes.append(r["sizes"][1:])
    base = dict(zip(grid, np.concatenate([[0], np.cumsum(n)[:-1]]).tolist()))
    size = np.concatenate([[0], np.concatenate(sizes)]).astype(np.int64)
    lab = np.asarray(local[SL]).astype(np.int64)
    zz, yy, xx = np.meshgrid(*[np.arange(a, b) // block for a, b in zip(LO, HI)], indexing="ij", sparse=True)
    offs = np.zeros(lab.shape, np.int64)
    for g in grid:
        m = (zz == g[0]) & (yy == g[1]) & (xx == g[2])
        offs[np.broadcast_to(m, lab.shape)] = base[g]
    gid = np.where(lab > 0, lab + offs, 0)
    seg = keep_large(gid, size)
    write(seg, "b512", {"rule": "per-block exact mutex watershed (mia-evals, 512^3, no context), nothing joined, delete < 20k"})
    return {"clusters_total": int(size.size - 1), "segments_kept": int(len(np.unique(seg)) - 1),
            "labelled_frac": float((seg > 0).mean())}


def main():
    meta = {"crop_lo": LO.tolist(), "crop_hi": HI.tolist(), "b128": b128(), "b512": b512()}
    (ROOT / "outputs/naive_blockwise_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
