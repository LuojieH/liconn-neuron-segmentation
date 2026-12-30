"""Design 4 -- multicut with domain decomposition (Pape et al., ICCVW 2017; Beier et al., Nat. Methods 2017), with
Pape's elf 0.9.3 / nifty 1.2.4 (conda-forge, env mc-repl), on the default affinities (outputs/liconn10f.zarr).

The cluster_tools pipeline structure with elf's functions, defaults kept:
  1. boundary map = 1 - affinity (elf reads "affinities" as boundary probabilities), the 3 nearest-neighbour channels,
     offsets +1 along z, y, x (our convention: channel at p = pair (p, p + e));
  2. fragments: elf.segmentation.watershed.blockwise_two_pass_watershed over the max boundary channel (elf's
     simple workflow uses max over channels), distance-transform watershed with elf's DEFAULT_WS_KWARGS
     (threshold 0.25, sigma_seeds 2, sigma_weights 2, min_size 100, alpha 0.9), blocks 256^3 with a 32-voxel halo;
  3. region adjacency graph (compute_rag) and edge features = mean boundary value over each fragment pair's
     voxel pairs (compute_affinity_features with the offsets above);
  4. costs = compute_edge_costs(probs, edge sizes, beta 0.5, no size weighting) -- the workflow's defaults;
  5. multicut solved by elf's blockwise (domain decomposition) solver, Kernighan-Lin inside, blocks 256^3, 1 level;
  6. no size filter (the pipeline has none); fragments -> segments.
Writes outputs/designs/d4_multicut/segmentation.zarr (+ timings).

Usage (env mc-repl): python studies/comparative/d4_multicut.py --threads 32
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/designs/d4_multicut"
AFFS = ROOT / "outputs/liconn10f.zarr/affs/s0"
OFFSETS_ZYX = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, 10), (0, 10, 0), (10, 0, 0)]  # liconn_seg.common


def main():
    import elf.segmentation.features as ft
    import elf.segmentation.multicut as mc
    import elf.segmentation.watershed as ws
    from elf.segmentation.workflows import DEFAULT_WS_KWARGS

    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--ws-threads", type=int, default=12, help="watershed threads (each holds a block's working set)")
    ap.add_argument("--halo", type=int, default=32)
    ap.add_argument("--crop", type=int, nargs=6, default=None, help="z0 z1 y0 y1 x0 x1 (test only)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    crop = tuple(slice(a.crop[2 * i], a.crop[2 * i + 1]) for i in range(3)) if a.crop else (slice(None),) * 3
    secs = {}
    t0 = time.perf_counter()
    A = zarr.open_array(str(AFFS), mode="r")
    offsets = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # z, y, x
    chans = [OFFSETS_ZYX.index(off) for off in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]]
    shape = A[(0,) + crop].shape if a.crop else A.shape[1:]

    def boundaries():
        bnd = np.empty((3,) + shape, np.float32)
        for i, c in enumerate(chans):
            bnd[i] = 1.0 - A[(c,) + crop].astype(np.float32) / 255.0
        return bnd

    # boundary map for the watershed: max over channels of (1 - a) = 1 - min a, built without holding all channels
    amin = A[(chans[0],) + crop]
    for c in chans[1:]:
        amin = np.minimum(amin, A[(c,) + crop])
    bmap = 1.0 - amin.astype(np.float32) / 255.0
    del amin
    secs["read"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    ws_kwargs = {k: v for k, v in DEFAULT_WS_KWARGS.items()}
    # elf's two-pass watershed splits the blocks into a checkerboard and asserts an even block count; when the count
    # is odd (128^3 blocks on 865 x 1330 x 1330 = 7 x 11 x 11), pad z by one block of walls (boundary 1) and crop the
    # fragments back afterwards (the padding is outside the GT box)
    n_blocks = int(np.prod([-(-s // a.block) for s in shape]))
    pad = a.block if n_blocks % 2 else 0
    if pad:
        bmap = np.concatenate([bmap, np.ones((pad,) + bmap.shape[1:], np.float32)], axis=0)
    frags = np.zeros(bmap.shape, np.uint64)
    frags, max_id = ws.blockwise_two_pass_watershed(bmap, block_shape=(a.block,) * 3, halo=(a.halo,) * 3,
                                                    n_threads=a.ws_threads, output=frags, **ws_kwargs)
    if pad:
        frags = np.ascontiguousarray(frags[:shape[0]])
    del bmap
    secs["watershed"] = time.perf_counter() - t1
    print(f"watershed: {int(max_id)} fragments, {secs['watershed']:.0f} s", flush=True)
    bnd = boundaries()

    t2 = time.perf_counter()
    rag = ft.compute_rag(frags, n_threads=a.threads)
    feats = ft.compute_affinity_features(rag, frags, bnd, offsets, n_threads=a.threads)
    probs, sizes = feats[:, 0], feats[:, -1]
    costs = mc.compute_edge_costs(probs, edge_sizes=sizes, beta=0.5, weighting_scheme=None)
    del bnd
    secs["graph_and_costs"] = time.perf_counter() - t2
    print(f"graph: {rag.numberOfNodes} nodes, {rag.numberOfEdges} edges, {secs['graph_and_costs']:.0f} s", flush=True)

    t3 = time.perf_counter()
    node_labels = mc.blockwise_multicut(rag, costs, frags, internal_solver="kernighan-lin",
                                        block_shape=(a.block,) * 3, n_threads=a.threads, n_levels=1)
    secs["multicut"] = time.perf_counter() - t3
    print(f"multicut: {len(np.unique(node_labels))} segments, {secs['multicut']:.0f} s", flush=True)

    t4 = time.perf_counter()
    import nifty.tools as nt
    seg = nt.take(node_labels.astype(np.uint64), frags.astype(np.uint64))
    g = zarr.open_group(str(out / "segmentation.zarr"), mode="w")
    s0 = g.create_array(name="segmentation/s0", shape=seg.shape, chunks=(128, 128, 128), dtype=np.uint64)
    s0[:] = seg
    s0.attrs.update({"offset": [0, 0, 0], "voxel_size": [8, 8, 8], "axis_names": ["z", "y", "x"],
                     "units": ["nm"] * 3})
    secs["write"] = time.perf_counter() - t4
    secs["total"] = time.perf_counter() - t0
    meta = {"design": "multicut with domain decomposition (elf 0.9.3 / nifty 1.2.4)", "ws_kwargs": ws_kwargs,
            "block": a.block, "halo": a.halo, "z_pad_walls": pad, "beta": 0.5, "internal_solver": "kernighan-lin", "n_levels": 1,
            "fragments": int(max_id), "nodes": int(rag.numberOfNodes), "edges": int(rag.numberOfEdges),
            "seconds": secs}
    (out / "final.json").write_text(json.dumps(meta, indent=1, default=str))
    print("done", json.dumps({k: round(v) for k, v in secs.items()}), flush=True)


if __name__ == "__main__":
    main()
