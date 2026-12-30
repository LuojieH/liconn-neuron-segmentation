"""Scoring on the GT box: the provided metrics.py (task metrics) and skeleton metrics (supplementary).

Voxel metrics. An 8 nm segmentation is brought onto the native GT grid: native GT voxel (i, j, k) has centre
gt_offset + (idx + 0.5) * native_voxel and takes the label of the 8 nm voxel containing that point (nearest
neighbour, same voxel-centre convention as the resampling in step 1). metrics.py is used unmodified;
`score` only fixes the argument order and refuses pq_iou < 0.5, where metrics.pq_from_table no longer matches one to
one (tests/test_metrics.py). Regions: the whole box ("full", reported) and its two halves along x ("tune" x < 241, "held_out"),
kept for the parameter-search studies.

Skeleton metrics (XPRESS protocol, ISBI 2023): kimimaro skeletons of the GT objects, the segmentation's label at
every node, then ERL, merged GT pairs, split edges and node VOI (funlib.evaluate). Their imports (kimimaro, networkx,
funlib.evaluate) are loaded only when used; funlib.evaluate is installed by setup/setup_envs.sh.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import zarr

from .common import DATA_ZARR, GT_BOX_NATIVE, NATIVE_VOXEL_NM, ROOT

sys.path.insert(0, str(ROOT))  # first, so the provided metrics.py wins over mia-evals' `metrics` package
import metrics  # noqa: E402  (the provided file, unmodified)

X_SPLIT = 241  # native x index (box is 482 wide)
TEASAR = {"scale": 1.5, "const": 300}  # nm; invalidation sphere radius = 1.5 * DBF + 300 nm


def score(gt: np.ndarray, pred: np.ndarray, pq_iou: float = 0.5) -> dict:
    if not 0.5 <= pq_iou <= 1.0:
        raise ValueError(f"pq_iou must be in [0.5, 1]; got {pq_iou}. Below that, PQ matching in metrics.py "
                         "is not one-to-one and true positives can be double counted.")
    if gt.shape != pred.shape:
        raise ValueError(f"GT {gt.shape} and prediction {pred.shape} must be on the same (native) grid")
    return metrics.score_segmentation(gt, pred, pq_iou=pq_iou)


def load_gt() -> np.ndarray:
    return zarr.open_array(str(DATA_ZARR / "labels/gt/s0"), mode="r")[:]


def sample_on_gt_grid(seg, offset_nm, voxel_nm) -> np.ndarray:
    """Nearest-neighbour sample of an (in-memory or zarr) 8 nm label array onto the native GT grid."""
    off, vs = np.asarray(offset_nm, float), np.asarray(voxel_nm, float)
    idx = []
    for a in range(3):
        n = GT_BOX_NATIVE[a, 1] - GT_BOX_NATIVE[a, 0]
        centres = (GT_BOX_NATIVE[a, 0] + np.arange(n) + 0.5) * NATIVE_VOXEL_NM[a]
        i = np.floor((centres - off[a]) / vs[a]).astype(int)
        if i.min() < 0 or i.max() >= seg.shape[a]:
            raise ValueError(f"segmentation does not cover the GT box along axis {a}")
        idx.append(i)
    lo = [i.min() for i in idx]
    block = np.asarray(seg[tuple(slice(i.min(), i.max() + 1) for i in idx)])
    return block[np.ix_(*(i - l for i, l in zip(idx, lo)))]


def seg_on_gt_grid(seg_store: Path | str) -> np.ndarray:
    seg = zarr.open_array(str(seg_store), mode="r")
    return sample_on_gt_grid(seg, seg.attrs["offset"], seg.attrs["voxel_size"])


def fill(seg: np.ndarray) -> np.ndarray:
    """Filled VOI's background policy: every unlabelled voxel takes the nearest label (native grid, nm distances).
    Applied at scoring time only, to compare methods that leave gaps with methods that label every voxel."""
    from scipy import ndimage as ndi

    if not (seg == 0).any():
        return seg
    idx = ndi.distance_transform_edt(seg == 0, sampling=NATIVE_VOXEL_NM, return_distances=False, return_indices=True)
    return seg[tuple(idx)]


def score_regions(gt: np.ndarray, pred: np.ndarray) -> dict:
    return {"full": score(gt, pred),
            "tune": score(gt[..., :X_SPLIT], pred[..., :X_SPLIT]),
            "held_out": score(gt[..., X_SPLIT:], pred[..., X_SPLIT:])}


# --- skeleton metrics ---

def skeletonise(gt: np.ndarray, parallel: int = 16, cache: Path | None = None) -> dict:
    """kimimaro TEASAR skeletons of every GT object on the native grid (cached in `cache` if given)."""
    import kimimaro

    if cache is not None and Path(cache).exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    t = time.time()
    skels = kimimaro.skeletonize(np.ascontiguousarray(gt), teasar_params=TEASAR,
                                 anisotropy=tuple(float(v) for v in NATIVE_VOXEL_NM),
                                 dust_threshold=0, fix_branching=True, progress=True, parallel=parallel)
    verts, edges, vlab, off = [], [], [], 0
    for lab, s in skels.items():
        v = np.round(s.vertices / np.asarray(NATIVE_VOXEL_NM)).astype(np.int64)
        v = np.clip(v, 0, np.array(gt.shape) - 1)
        verts.append(v), edges.append(s.edges.astype(np.int64) + off), vlab.append(np.full(len(v), lab, np.uint64))
        off += len(v)
    d = {"vertices": np.concatenate(verts), "edges": np.concatenate(edges), "labels": np.concatenate(vlab),
         "teasar": np.array(json.dumps(TEASAR)), "seconds": np.array(time.time() - t)}
    # every node must sit inside its own GT object
    v = d["vertices"]
    inside = gt[v[:, 0], v[:, 1], v[:, 2]] == d["labels"]
    d["inside_fraction"] = np.array(inside.mean())
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **d)
    return d


def region_graph(sk: dict, region: str):
    """Skeleton graph of one region (full / tune / held_out); edges crossing the split are cut."""
    import networkx as nx

    v, e, lab = sk["vertices"], sk["edges"], sk["labels"]
    keep = {"full": np.ones(len(v), bool), "tune": v[:, 2] < X_SPLIT, "held_out": v[:, 2] >= X_SPLIT}[region]
    g = nx.Graph()
    for i in np.flatnonzero(keep):
        g.add_node(int(i), z=float(v[i, 0] * NATIVE_VOXEL_NM[0]), y=float(v[i, 1] * NATIVE_VOXEL_NM[1]),
                   x=float(v[i, 2] * NATIVE_VOXEL_NM[2]), skeleton_id=int(lab[i]))
    for a, b in e:
        if keep[a] and keep[b]:
            g.add_edge(int(a), int(b))
    return g


def score_graph(g, node_label: dict) -> dict:
    """ERL, split / merge counts and node VOI for one region (XPRESS protocol, see skeleton_scores.py)."""
    from math import comb

    import funlib.evaluate as fe

    nodes = list(g.nodes)
    seg = np.array([node_label[n] for n in nodes], np.uint64)
    missed = seg == 0
    seg[missed] = seg.max() + 1 + np.arange(missed.sum(), dtype=np.uint64)  # XPRESS: unlabelled node = own segment
    lut = dict(zip(nodes, seg.tolist()))
    sid = np.array([g.nodes[n]["skeleton_id"] for n in nodes], np.uint64)

    erl = fe.expected_run_length(skeletons=g, skeleton_id_attribute="skeleton_id", edge_length_attribute="length",
                                 node_segment_lut=lut, skeleton_position_attributes=["z", "y", "x"])
    lengths = fe.run_length.get_skeleton_lengths(g, ["z", "y", "x"], "skeleton_id")
    lengths = np.array([l for l in lengths.values() if l > 0])
    perfect = float((lengths ** 2).sum() / lengths.sum())

    split_edges = sum(lut[a] != lut[b] for a, b in g.edges)
    pairs = np.unique(np.stack([seg, sid]), axis=1)
    k = np.unique(pairs[0], return_counts=True)[1]
    rv = fe.rand_voi(sid.reshape(1, 1, -1) + 1, seg.reshape(1, 1, -1))
    xpress_voi = 1 - 0.5 * (rv["nvi_split"] + rv["nvi_merge"])
    return {"erl_um": erl / 1000, "perfect_erl_um": perfect / 1000, "erl_fraction": erl / perfect,
            "erl_norm_xpress": erl / lengths.mean(), "skeletons": int(len(lengths)),
            "skeleton_length_um": float(lengths.sum() / 1000), "nodes": len(nodes), "edges": g.number_of_edges(),
            "split_edges": int(split_edges), "missed_nodes": int(missed.sum()),
            "merged_segments": int((k > 1).sum()), "merge_pairs": int(sum(comb(int(x), 2) for x in k)),
            "node_voi_split": float(rv["voi_split"]), "node_voi_merge": float(rv["voi_merge"]),
            "node_rand": float(0.5 * (rv["rand_split"] + rv["rand_merge"])),
            "xpress_score": float(0.5 * xpress_voi + 0.5 * erl / lengths.mean())}
