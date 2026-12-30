"""Design 1 -- MALA / LSD blockwise post-processing (Funke et al. 2019; Sheridan et al., Nat. Methods 2023), replicated
with the funkelab/lsd code (third_party/lsd, commit 9f48ef9) and waterz 0.10.1, on this repo's default affinities
(outputs/liconn10f.zarr, Fourier resampling).

Settings are the lsd README's example configs (in nm, here 8 nm voxels): block 1000 nm (125 voxels), context 248 nm
(31 voxels), fragments_in_xy false, epsilon_agglomerate 0, no mask, no fragment filter, merge function hist_quant_75
(plus the paper's other common choices, hist_quant_50 and mean), thresholds 0..1 step 0.02; no size filter.
(merge function, threshold) is picked on the tune half by VOI, as lsd's 05_evaluate scripts rank by VOI; the
held-out half is only reported.

Per block, exactly lsd.post's parallel_fragments.watershed_in_block and parallel_aff_agglomerate.agglomerate_in_block,
with their daisy-0.x driver replaced by a process pool (the functions they call are used unchanged):
  fragments  read affs (3 short-range channels, converted to waterz' convention: aff[d][p] = edge (p - e_d, p), z/y/x
             order) in write box + context; lsd.post.fragments.watershed_from_affinities (seeded watershed on the
             distance transform of mean affinity > 0.5, min_seed_distance 10); crop to the write box; ids bumped by
             block_id * voxels_per_block; node centers.
  agglomerate  read affs + fragments in write box + context; waterz.agglomerate(thresholds=[0, 1], scoring=<merge
             function>, discretize_queue=256, merge history + region graph); lsd's MergeTree gives every RAG edge its
             merge score; an edge is written by the block holding the center of its lower-id fragment (daisy's
             write_edges(block.write_roi)).
  find_segments  connected components of the edges with merge score <= threshold (lsd 04_find_segments /
             funlib.segment connected_components semantics), per threshold.

--filter-fragments F (outputs/designs/d1_lsd_filt): lsd's own fragment filter (parallel_fragments.watershed_in_block,
filter_fragments): after the watershed, fragments whose mean short-range affinity is below F are set to 0, before the
crop to the write box. Without it lsd's seeded watershed gives every voxel -- boundaries and extracellular space
included -- to some fragment, and those boundary fragments can link the cells on both sides during agglomeration.
F = 0.5 is the model's own boundary point (logit 0; 0.5 on both the compressed and the probability scale).

Usage (env mia-repl): python studies/comparative/d1_lsd.py all --workers 32 [--filter-fragments 0.5]
       [--pick filled] [--block 128]; "sweep" re-picks from the saved graphs and rewrites segmentation.zarr
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# set through the environment so spawned workers see it (--filter-fragments sets it)
FILTER = float(os.environ.get("D1_FILTER_FRAGMENTS", "0"))
# write block (voxels); --block sets it (125 = lsd's example 1000 nm; 128 = the common block of the fair comparison)
BLOCK = int(os.environ.get("D1_BLOCK", "125"))


def _out(f: float) -> Path:
    suffix = "" if BLOCK == 125 else f"_b{BLOCK}"
    if f <= 0:
        return ROOT / f"outputs/designs/d1_lsd{suffix}"
    return ROOT / ("outputs/designs/d1_lsd_filt" + suffix if f == 0.5 else f"outputs/designs/d1_lsd_filt{f:g}{suffix}")


OUT = _out(FILTER)
AFFS = ROOT / "outputs/liconn10f.zarr/affs/s0"
LSD_POST = ROOT / "third_party/lsd/lsd/post"
CTX = 31
MERGE_FUNCTIONS = {
    "hist_quant_75": "OneMinus<HistogramQuantileAffinity<RegionGraphType, 75, ScoreValue, 256, false>>",
    "hist_quant_50": "OneMinus<HistogramQuantileAffinity<RegionGraphType, 50, ScoreValue, 256, false>>",
    "mean": "OneMinus<MeanAffinity<RegionGraphType, ScoreValue>>",
}
GT_OFF_NM, GT_SHAPE = (432, 2912, 2912), (605, 602, 602)


def _lsd():
    spec = importlib.util.spec_from_file_location("lsd_fragments", LSD_POST / "fragments.py")
    frag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frag)
    import pyximport
    pyximport.install(language_level=3)
    if str(LSD_POST) not in sys.path:
        sys.path.insert(0, str(LSD_POST))
    import merge_tree
    # lsd's MergeTree (a networkx DiGraph) reads `self.node[...]`, removed in networkx 2.4 in favour of the identical
    # `self.nodes[...]`: alias it so their code runs unchanged
    if not hasattr(merge_tree.MergeTree, "node"):
        merge_tree.MergeTree.node = property(lambda self: self.nodes)
    return frag, merge_tree


def waterz_affs(a: np.ndarray) -> np.ndarray:
    """Our (6, z, y, x) uint8, channel c at p = edge (p, p + e_c), channels (x, y, z) -> waterz' (3, z, y, x) float32
    with aff[d][p] = edge (p - e_d, p), d in z, y, x."""
    from liconn_seg.common import OFFSETS_ZYX
    out = np.zeros((3,) + a.shape[1:], np.float32)
    for d, off in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
        c = OFFSETS_ZYX.index(off)
        src = tuple(slice(0, s - 1) if o else slice(None) for s, o in zip(a.shape[1:], off))
        dst = tuple(slice(1, None) if o else slice(None) for o in off)
        out[d][dst] = a[c][src] / 255.0
    return out


def _boxes(shape):
    counts = [-(-s // BLOCK) for s in shape]
    grid = list(itertools.product(*[range(c) for c in counts]))
    return grid, counts


def _read(arr, lo, hi, shape, channels=None):
    """Read [lo, hi) with zero fill outside the volume (daisy to_ndarray(fill_value=0))."""
    lo_c = [max(l, 0) for l in lo]
    hi_c = [min(h, s) for h, s in zip(hi, shape)]
    out_shape = tuple(h - l for l, h in zip(lo, hi))
    if channels is not None:
        out = np.zeros((channels,) + out_shape, arr.dtype)
        out[(slice(None),) + tuple(slice(a - l, b - l) for a, b, l in zip(lo_c, hi_c, lo))] = \
            arr[(slice(None),) + tuple(slice(a, b) for a, b in zip(lo_c, hi_c))]
    else:
        out = np.zeros(out_shape, arr.dtype)
        out[tuple(slice(a - l, b - l) for a, b, l in zip(lo_c, hi_c, lo))] = \
            arr[tuple(slice(a, b) for a, b in zip(lo_c, hi_c))]
    return out


def fragments_job(idx):
    frag, _ = _lsd()
    A = zarr.open_array(str(AFFS), mode="r")
    F = zarr.open_array(str(OUT / "fragments.zarr"), mode="r+")
    shape = A.shape[1:]
    grid, counts = _boxes(shape)
    block_id = grid.index(idx)
    wlo = [i * BLOCK for i in idx]
    whi = [min(l + BLOCK, s) for l, s in zip(wlo, shape)]
    rlo, rhi = [l - CTX for l in wlo], [h + CTX for h in whi]
    affs = waterz_affs(_read(A, rlo, rhi, shape, channels=6))
    fragments, _ = frag.watershed_from_affinities(affs, 1.0, fragments_in_xy=False, min_seed_distance=10)
    if FILTER > 0:  # lsd parallel_fragments.watershed_in_block, filter_fragments (fragments_in_xy False)
        from scipy.ndimage import mean as label_mean
        average_affs = np.mean(affs, axis=0)
        fragment_ids = np.unique(fragments)
        means = label_mean(average_affs, fragments, fragment_ids)
        drop = fragment_ids[(np.asarray(means) < FILTER) & (fragment_ids > 0)]
        fragments[np.isin(fragments, drop)] = 0
    crop = tuple(slice(CTX, CTX + (h - l)) for l, h in zip(wlo, whi))
    fr = fragments[crop].astype(np.uint64)
    n_vox = BLOCK ** 3
    if fr.max() > n_vox:
        from skimage.segmentation import relabel_sequential
        fr = relabel_sequential(fr)[0].astype(np.uint64)
    fr[fr > 0] += np.uint64(block_id * n_vox)
    F[tuple(slice(l, h) for l, h in zip(wlo, whi))] = fr
    ids, inv = np.unique(fr, return_inverse=True)
    coords = np.indices(fr.shape).reshape(3, -1)
    cnt = np.bincount(inv.ravel())
    centers = np.stack([np.bincount(inv.ravel(), coords[a]) / cnt for a in range(3)], 1) + np.array(wlo)
    keep = ids > 0
    np.savez(OUT / "nodes" / f"n_{block_id}.npz", ids=ids[keep], centers=centers[keep], sizes=cnt[keep])
    return block_id


def agglomerate_job(args):
    idx, mf = args
    import waterz
    _, mt = _lsd()
    A = zarr.open_array(str(AFFS), mode="r")
    F = zarr.open_array(str(OUT / "fragments.zarr"), mode="r")
    shape = A.shape[1:]
    grid, _ = _boxes(shape)
    block_id = grid.index(idx)
    wlo = [i * BLOCK for i in idx]
    whi = [min(l + BLOCK, s) for l, s in zip(wlo, shape)]
    rlo, rhi = [l - CTX for l in wlo], [h + CTX for h in whi]
    fr = _read(F, rlo, rhi, shape)
    affs = waterz_affs(_read(A, rlo, rhi, shape, channels=6))
    ids = np.unique(fr)
    ids = ids[ids > 0]
    if len(ids) < 2:
        np.savez(OUT / mf / f"e_{block_id}.npz", u=np.zeros(0, np.uint64), v=np.zeros(0, np.uint64),
                 score=np.zeros(0))
        return block_id
    # lsd relabels to consecutive ids for waterz' memory; fragment_relabel_map[k] = original id of k
    relabelled = np.where(fr > 0, np.searchsorted(ids, fr) + 1, 0).astype(np.uint64)
    back = np.concatenate([[0], ids]).astype(np.uint64)
    gen = waterz.agglomerate(affs=affs, thresholds=[0, 1.0], fragments=relabelled, scoring_function=MERGE_FUNCTIONS[mf],
                             discretize_queue=256, return_merge_history=True, return_region_graph=True)
    _, _, initial_rag = next(gen)
    edges = [(int(back[e["u"]]), int(back[e["v"]])) for e in initial_rag]
    _, merge_history, _ = next(gen)
    for _ in gen:
        pass
    tree = mt.MergeTree(back)
    for m in merge_history:
        tree.merge(back[m["a"]], back[m["b"]], back[m["c"]], m["score"])
    # write only edges owned by this block: the lower-id fragment's center lies in the write box
    U, V, S = [], [], []
    for u, v in edges:
        a, b = min(u, v), max(u, v)
        bid = int((a - 1) // BLOCK ** 3)  # fragments carry their block id in the id bump
        if bid != block_id:
            continue
        s = tree.find_merge(a, b)
        U.append(a)
        V.append(b)
        S.append(np.nan if s is None else float(s))
    np.savez(OUT / mf / f"e_{block_id}.npz", u=np.array(U, np.uint64), v=np.array(V, np.uint64),
             score=np.array(S, np.float64))
    return block_id


def run_fragments(workers):
    A = zarr.open_array(str(AFFS), mode="r")
    shape = A.shape[1:]
    (OUT / "nodes").mkdir(parents=True, exist_ok=True)
    z = zarr.create_array(str(OUT / "fragments.zarr"), shape=shape, chunks=(BLOCK, BLOCK, BLOCK), dtype=np.uint64,
                          overwrite=True)
    z.attrs.update({"offset": A.attrs["offset"], "voxel_size": A.attrs["voxel_size"]})
    grid, _ = _boxes(shape)
    with get_context("spawn").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(fragments_job, grid), 1):
            if i % 100 == 0:
                print(f"fragments {i}/{len(grid)}", flush=True)


def run_agglomerate(workers):
    shape = zarr.open_array(str(AFFS), mode="r").shape[1:]
    grid, _ = _boxes(shape)
    for mf in MERGE_FUNCTIONS:
        (OUT / mf).mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        with get_context("spawn").Pool(workers) as pool:
            list(pool.imap_unordered(agglomerate_job, [(idx, mf) for idx in grid]))
        print(f"agglomerate {mf}: {time.perf_counter() - t:.0f} s", flush=True)


def load_graph(mf):
    nodes = [np.load(f) for f in (OUT / "nodes").glob("n_*.npz")]
    ids = np.concatenate([n["ids"] for n in nodes])
    o = np.argsort(ids)
    ids = ids[o]
    edges = [np.load(f) for f in (OUT / mf).glob("e_*.npz")]
    u = np.concatenate([e["u"] for e in edges]).astype(np.int64)
    v = np.concatenate([e["v"] for e in edges]).astype(np.int64)
    s = np.concatenate([e["score"] for e in edges])
    return ids.astype(np.int64), u, v, s


def lut_at(ids, u, v, s, t):
    """lsd find_segments: connected components of the edges whose merge score <= t (unmerged edges never join)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = np.isfinite(s) & (s <= t)
    iu, iv = np.searchsorted(ids, u[m]), np.searchsorted(ids, v[m])
    _, comp = connected_components(coo_matrix((np.ones(m.sum()), (iu, iv)), shape=(len(ids),) * 2), directed=False)
    return np.stack([ids, comp + 1]).astype(np.int64)


def _fill(seg):
    """score_designs.fill: every unlabelled voxel of the GT box takes its nearest label (native grid)."""
    from scipy import ndimage as ndi
    from liconn_seg.common import NATIVE_VOXEL_NM
    if not (seg == 0).any():
        return seg
    idx = ndi.distance_transform_edt(seg == 0, sampling=NATIVE_VOXEL_NM, return_distances=False, return_indices=True)
    return seg[tuple(idx)]


def run_sweep(pick="as_is"):
    """pick "as_is": rank by tune VOI as lsd's 05_evaluate does. pick "filled": rank by tune VOI after filling
    unlabelled voxels -- the background policy of the design comparison (score_designs.py); needed once the fragment
    filter leaves boundary voxels at 0 (as-is VOI counts them as one merged object). Both are recorded."""
    import fastremap
    from liconn_seg.evaluate import load_gt, sample_on_gt_grid, score_regions
    F = zarr.open_array(str(OUT / "fragments.zarr"), mode="r")
    o = [a // 8 for a in GT_OFF_NM]
    crop = F[tuple(slice(a, a + s) for a, s in zip(o, GT_SHAPE))]
    present = np.unique(crop)
    gt = load_gt()
    res = []
    for mf in MERGE_FUNCTIONS:
        ids, u, v, s = load_graph(mf)
        for t in [round(x, 2) for x in np.arange(0.0, 1.0001, 0.02)]:
            lut = lut_at(ids, u, v, s, t)
            sel = np.isin(lut[0], present)
            seg = fastremap.remap(crop, dict(zip(lut[0][sel].tolist(), lut[1][sel].tolist())),
                                  preserve_missing_labels=True)
            native = sample_on_gt_grid(seg, GT_OFF_NM, (8, 8, 8))
            r = score_regions(gt, native)
            rf = score_regions(gt, _fill(native))
            res.append({"merge_function": mf, "threshold": t, **r, "filled": rf})
        print(f"swept {mf}", flush=True)
    key = (lambda r: r["tune"]["voi_total"]) if pick == "as_is" else (lambda r: r["filled"]["tune"]["voi_total"])
    best = min(res, key=key)
    (OUT / "sweep.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"tune pick ({pick}):", best["merge_function"], best["threshold"], "| filled tune VOI",
          round(best["filled"]["tune"]["voi_total"], 3), "| tune VOI", round(best["tune"]["voi_total"], 3),
          "| held-out VOI", round(best["held_out"]["voi_total"], 3), "ARAND", round(best["held_out"]["arand"], 3),
          "PQ", round(best["held_out"]["pq"], 3), flush=True)
    return best


def run_write(mf, t):
    """Whole-volume segmentation at the picked setting -> outputs/designs/d1_lsd/segmentation.zarr."""
    import fastremap
    from liconn_seg.common import write_ome_group
    ids, u, v, s = load_graph(mf)
    lut = lut_at(ids, u, v, s, t)
    F = zarr.open_array(str(OUT / "fragments.zarr"), mode="r")
    m = dict(zip(lut[0].tolist(), lut[1].tolist()))
    g = zarr.open_group(str(OUT / "segmentation.zarr"), mode="w")
    out = g.create_array(name="segmentation/s0", shape=F.shape, chunks=(128, 128, 128), dtype=np.uint64)
    for z0 in range(0, F.shape[0], 125):
        out[z0:z0 + 125] = fastremap.remap(F[z0:z0 + 125], m, preserve_missing_labels=True)
    A = zarr.open_array(str(AFFS), mode="r")
    out.attrs.update({"offset": A.attrs["offset"], "voxel_size": A.attrs["voxel_size"],
                      "axis_names": ["z", "y", "x"], "units": ["nm"] * 3})
    write_ome_group(OUT / "segmentation.zarr/segmentation", A.attrs["voxel_size"], A.attrs["offset"],
                    extra={"design": "MALA/LSD blockwise (funkelab/lsd 9f48ef9 + waterz 0.10.1)", "merge_function": mf,
                           "threshold": t, "block_nm": BLOCK * 8, "context_nm": CTX * 8, "size_filter": None,
                           "filter_fragments": FILTER})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fragments", "agglomerate", "sweep", "write", "all"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--mf", default=None)
    ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--filter-fragments", type=float, default=0.0)
    ap.add_argument("--block", type=int, default=125, help="write block in voxels (context stays 31)")
    ap.add_argument("--pick", choices=["as_is", "filled"], default="as_is",
                    help="sweep criterion: tune VOI as is (lsd) or after filling unlabelled voxels")
    a = ap.parse_args()
    if a.block != 125:
        os.environ["D1_BLOCK"] = str(a.block)
        BLOCK = a.block
        OUT = _out(FILTER)
    if a.filter_fragments > 0:
        os.environ["D1_FILTER_FRAGMENTS"] = str(a.filter_fragments)
        FILTER = a.filter_fragments
        OUT = _out(a.filter_fragments)
    t0 = time.perf_counter()
    secs = {}
    if a.cmd in ("fragments", "all"):
        run_fragments(a.workers)
        secs["fragments"] = time.perf_counter() - t0
    if a.cmd in ("agglomerate", "all"):
        t1 = time.perf_counter()
        run_agglomerate(a.workers)
        secs["agglomerate_all_merge_functions"] = time.perf_counter() - t1
    if a.cmd in ("sweep", "all"):
        best = run_sweep(a.pick)
        run_write(best["merge_function"], best["threshold"])
    if a.cmd == "write":
        run_write(a.mf, a.t)
    if secs:
        (OUT / "seconds.json").write_text(json.dumps(secs, indent=1))
        print("seconds", json.dumps({k: round(v) for k, v in secs.items()}), flush=True)
