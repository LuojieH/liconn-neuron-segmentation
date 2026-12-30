"""The fragment-graph mutex watershed: one block layout of the default pipeline (consensus.py runs it twice).

Volara ExtractFrags -> EdgeTables -> graph mutex watershed -> delete < 20k -> Volara Relabel. EdgeTables and graph_mws
replace the bookkeeping of Volara's AffAgglom and GraphMWS with numpy (same graph and rule, 18x faster): AffAgglom adds every fragment pair
to a networkx graph and writes it to SQLite (23 min on the 1.5 GVx volume), and GraphMWS reads the whole graph
back through networkx and sorts 20 M Python tuples. Here:

  EdgeTables  Volara BlockwiseTask on the fragment block grid (128^3, context 16 >= the longest offset 10). For
              every fragment pair it computes, with numpy, the SUM and COUNT of short-range and of long-range
              voxel-pair affinities (pairs (p, p + o) in different nonzero fragments, uint8 / 255 as in
              AffAgglom), and writes them to one .npz per block. An edge is written by the block that holds its
              lower-id fragment; since fragments never cross their 128^3 block and the context covers the
              longest offset, its statistics are complete there (checked against AffAgglom's SQLite graph).
  graph_mws   Volara GraphMWS's rule on arrays: attractive edge = mean short-range affinity, repulsive edge =
              mean long-range affinity - 1, sorted by |weight| (descending, ties by edge order), clustered with
              mwatershed.cluster, the same Rust routine Volara calls.

Fragments (SeededExtractFrags), the delete-small rule and Relabel are the existing Volara steps.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from funlib.geometry import Coordinate, Roi

from volara.blockwise import BlockwiseTask
from volara.datasets import Affs, Labels
from volara.utils import PydanticCoordinate

from ..common import OFFSETS_ZYX, rel

# log-odds of each stored uint8 value (stored = round(255 * sigmoid(0.2 * logit)), so the sign is the model's own:
# positive = "same object" (> 0.5)); 0 and 255 clipped half a step inside (0, 1)
_P = np.clip(np.arange(256) / 255.0, 0.5 / 255, 1 - 0.5 / 255)
LOG_ODDS = np.log(_P / (1 - _P))


def block_edge_tables(frags: np.ndarray, affs: np.ndarray, owned: np.ndarray, offsets=OFFSETS_ZYX) -> dict:
    """Edge statistics of one block: frags (z, y, x) uint64, affs (C, z, y, x) uint8, owned = fragment ids whose
    edges this block writes. Returns u < v (global ids) and sum / count of short- and long-range affinities."""
    ids = np.unique(frags)
    ids = ids[ids != 0]
    empty = {k: np.zeros(0, np.int64 if k in ("u", "v") else np.float64)
             for k in ("u", "v", "s_sum", "s_n", "l_sum", "l_n", "s_lsum", "l_lsum")}
    if len(ids) < 2:
        return empty
    seq = np.where(frags > 0, np.searchsorted(ids, frags) + 1, 0).astype(np.int64)
    n = len(ids) + 1
    keys, vals, longr = [], [], []
    for off_affs, off in zip(affs, offsets):
        base = tuple(slice(-m if m < 0 else None, -m if m > 0 else None) for m in off)
        other = tuple(slice(m if m > 0 else None, m if m < 0 else None) for m in off)
        a, b = seq[base], seq[other]
        m = (a != b) & (a > 0) & (b > 0)
        keys.append(np.minimum(a[m], b[m]) * n + np.maximum(a[m], b[m]))
        vals.append(off_affs[base][m].astype(np.int64))
        longr.append(np.full(m.sum(), max(off) > 1))
    keys, vals, longr = np.concatenate(keys), np.concatenate(vals), np.concatenate(longr)
    if keys.size == 0:
        return empty
    uniq, inv = np.unique(keys, return_inverse=True)
    inv = inv.ravel()
    E = len(uniq)
    out = {"s_sum": np.bincount(inv[~longr], vals[~longr], E) / 255.0,
           "s_n": np.bincount(inv[~longr], minlength=E).astype(np.float64),
           "l_sum": np.bincount(inv[longr], vals[longr], E) / 255.0,
           "l_n": np.bincount(inv[longr], minlength=E).astype(np.float64),
           "s_lsum": np.bincount(inv[~longr], LOG_ODDS[vals[~longr]], E),
           "l_lsum": np.bincount(inv[longr], LOG_ODDS[vals[longr]], E)}
    u, v = ids[uniq // n - 1].astype(np.int64), ids[uniq % n - 1].astype(np.int64)
    keep = np.isin(u, owned)
    return {"u": u[keep], "v": v[keep], **{k: x[keep] for k, x in out.items()}}


class EdgeTables(BlockwiseTask):
    """Per-block fragment-pair affinity sums and counts -> `out_dir/edges_<block id>.npz` (see module doc)."""

    task_type: Literal["edge-tables"] = "edge-tables"
    affs_data: Affs
    frags_data: Labels
    out_dir: Path
    block_size: PydanticCoordinate = Coordinate(128, 128, 128)
    context: PydanticCoordinate = Coordinate(16, 16, 16)
    fit: Literal["shrink"] = "shrink"
    read_write_conflict: Literal[False] = False

    @property
    def task_name(self) -> str:
        return f"{self.out_dir.name}-{self.task_type}"

    @property
    def voxel_size(self) -> Coordinate:
        return self.frags_data.array("r").voxel_size

    @property
    def write_roi(self) -> Roi:
        roi = self.frags_data.array("r").roi
        return roi.intersect(self.roi) if self.roi is not None else roi

    @property
    def write_size(self) -> Coordinate:
        return self.block_size * self.voxel_size

    @property
    def context_size(self) -> Coordinate:
        return self.context * self.voxel_size

    def drop_artifacts(self):
        for f in self.out_dir.glob("edges_*.npz"):
            f.unlink()

    def init(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def process_block_func(self):
        affs = self.affs_data.array("r")
        frags = self.frags_data.array("r")
        offsets = [tuple(o) for o in self.affs_data.neighborhood]

        def process_block(block):
            fr = frags.to_ndarray(block.read_roi, fill_value=0)
            af = affs.to_ndarray(block.read_roi, fill_value=0)
            local = (block.write_roi - block.read_roi.offset) / self.voxel_size
            owned = np.unique(fr[local.to_slices()])
            owned = owned[owned != 0]
            t = block_edge_tables(fr, af, owned, offsets)
            np.savez(self.out_dir / f"edges_{int(block.block_id[1])}.npz", **t)

        yield process_block


def load_tables(out_dir: Path) -> dict:
    parts = [np.load(f) for f in sorted(out_dir.glob("edges_*.npz"))]
    keys = [k for k in ("u", "v", "s_sum", "s_n", "l_sum", "l_n", "s_lsum", "l_lsum") if k in parts[0].files]
    t = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    o = np.lexsort((t["v"], t["u"]))  # ids reach ~7e9: no packed int64 key
    u, v = t["u"][o], t["v"][o]
    assert not ((np.diff(u) == 0) & (np.diff(v) == 0)).any(), "an edge was written by two blocks"
    return {k: x[o] for k, x in t.items()}


def gasp_log_odds(t: dict, nodes: np.ndarray) -> np.ndarray:
    """Average linkage (GASP HC-Avg) with log-odds weights: every voxel edge, short- and long-range, weighs
    log(a / (1 - a)); two touching clusters merge, best first, while the mean weight over ALL voxel edges between
    them is positive (recomputed after each merge). The model's own 0.5 is the only cut-off. -> Volara LUT."""
    from .average_linkage import average_linkage

    return average_linkage(nodes, t["u"], t["v"], t["s_lsum"], t["s_n"], t["l_lsum"], t["l_n"], beta=0.0)


def graph_mws(t: dict) -> np.ndarray:
    """Threshold-free GraphMWS on edge tables -> fragment -> segment LUT (2 x N, Volara format)."""
    import mwatershed as mws

    s, l_ = t["s_n"] > 0, t["l_n"] > 0
    w = np.concatenate([t["s_sum"][s] / t["s_n"][s], t["l_sum"][l_] / t["l_n"][l_] - 1.0])
    u = np.concatenate([t["u"][s], t["u"][l_]])
    v = np.concatenate([t["v"][s], t["v"][l_]])
    o = np.argsort(-np.abs(w), kind="stable")
    lut = mws.cluster(list(zip((w[o] > 0).tolist(), u[o].tolist(), v[o].tolist())))
    return np.array(lut, dtype=np.int64).T if lut else np.zeros((2, 0), np.int64)


def run_fragment_graph(affs_store: Path, out: Path, workers: int, sigma: float | None = None,
                       method: str = "graph_mws", gt_roi: bool = False, score: bool = True,
                       block: int = 128) -> Path:
    """The fragment-graph mutex watershed (ExtractFrags with mia-evals priorities -> EdgeTables -> graph_mws ->
    delete < 20k -> Relabel), whole volume; method "gasp" = log-odds average linkage. Returns segmentation/s0."""
    import json
    import time

    from funlib.geometry import Coordinate
    from volara.datasets import Affs, Labels
    from volara.dbs import SQLite
    from volara.logging import set_log_basedir
    from volara.lut import LUT

    from liconn_seg.common import OFFSETS_ZYX, git_commit, write_ome_group
    from liconn_seg.evaluate import load_gt, score_regions, seg_on_gt_grid
    from liconn_seg.postprocess.fragments import EdgeTables, gasp_log_odds, graph_mws, load_tables
    from liconn_seg.postprocess.graph import SeededExtractFrags, run_cleanup

    out.mkdir(parents=True, exist_ok=True)
    db_path = out.parent / f"{out.stem}_graph.db"
    for f in (db_path, out.parent / f"{out.stem}_graph-meta.json"):
        f.unlink(missing_ok=True)
    set_log_basedir(out.parent / f"{out.stem}_volara_logs")
    secs = {}
    t0 = time.perf_counter()
    affs = Affs(store=affs_store)
    assert [tuple(o) for o in affs.neighborhood] == OFFSETS_ZYX
    roi = affs.array("r").roi
    if gt_roi:  # GT box + 256 nm margin, as pipeline/03_postprocess.py --gt-roi
        from funlib.geometry import Roi
        roi = Roi((432 - 256, 2912 - 256, 2912 - 256), (605 * 8 + 512, 602 * 8 + 512, 602 * 8 + 512))
    frags = Labels(store=out / "fragments/s0")
    db = SQLite(path=db_path, edge_attrs={})
    # graph_mws: mia-evals / Wolf priorities (short attract with a, long repel with 1 - a);
    # gasp: the sign of the log-odds for every edge (attract iff a > 0.5), i.e. bias -0.5 on all six channels
    bias = [-0.5] * 6 if method == "gasp" else [0.0 if max(o) == 1 else -1.0 for o in OFFSETS_ZYX]
    bs, ctx = Coordinate(block, block, block), Coordinate(16, 16, 16)  # block: 128 default; 256 / 512 fair-block rounds
    extract = SeededExtractFrags(db=db, affs_data=affs, frags_data=frags, block_size=bs, context=ctx, bias=bias,
                                 sigma=Coordinate((sigma,) * 3) if sigma else None, noise_eps=0.001, remove_debris=100, roi=roi, num_workers=workers)
    tables = EdgeTables(affs_data=affs, frags_data=frags, out_dir=out.parent / f"{out.stem}_edge_tables",
                        block_size=bs, context=ctx, roi=roi, num_workers=workers)
    (extract + tables).run_blockwise(multiprocessing=workers > 1)
    secs["fragments_plus_edge_tables"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    t = load_tables(out.parent / f"{out.stem}_edge_tables")
    if method == "gasp":
        import sqlite3
        con = sqlite3.connect(str(db_path))
        nodes = np.array([r[0] for r in con.execute("select id from nodes")], dtype=np.int64)
        con.close()
        lut = gasp_log_odds(t, nodes)
    else:
        lut = graph_mws(t)
    LUT(path=out.parent / f"{out.stem}_lut_mws.npz").save(lut)  # the threshold-free name run_cleanup reads
    secs["graph"] = time.perf_counter() - t1
    steps = [("volara ExtractFrags (blockwise mutex watershed; bias -0.5 on all six channels = sign of the log-odds, "
              if method == "gasp" else
              "volara ExtractFrags (blockwise mutex watershed; biases 0 short / -1 long, ") + f"{block}^3 blocks, context 16, "
             "seeded tie noise 0.001, debris < 100"
             + (f"; processing order from Gaussian-smoothed affinities, sigma {sigma} voxels)" if sigma else ")"),
             "EdgeTables (Volara BlockwiseTask, numpy): per fragment pair sum + count of short- and long-range "
             "affinities, one .npz per block"]
    meta = {"stage": "fragments", "affinities": rel(affs_store), "roi_nm": [list(roi.offset), list(roi.shape)],
            "steps": steps, "git_commit": git_commit(), "num_workers": workers}
    write_ome_group(out / "fragments", affs.array("r").voxel_size, roi.offset, extra=meta)
    (out.parent / f"{out.stem}_fragments.json").write_text(json.dumps(meta, indent=1, default=str))
    t2 = time.perf_counter()
    run_cleanup(out, None, 20000, 0, roi, num_workers=workers, size_rule="delete")
    secs["delete_small_plus_relabel"] = time.perf_counter() - t2
    secs["total"] = time.perf_counter() - t0
    graph_step = ("GASP average linkage on log-odds: every voxel edge weighs log(a / (1 - a)); touching clusters merge, "
                  "best first, while the mean over all voxel edges between them is > 0 (no GT-set parameter)"
                  if method == "gasp" else None)
    fmeta = {**meta, "stage": "final segmentation", "seconds": secs, "method": method, "steps": steps + [
        graph_step or "graph MWS on the edge tables (attract = mean short-range aff, repel = mean long-range aff - 1, "
        "|weight| order, mwatershed.cluster)", "delete segments < 20000 voxels", "volara Relabel"]}
    write_ome_group(out / "segmentation", affs.array("r").voxel_size, roi.offset, extra=fmeta)
    (out.parent / f"{out.stem}_final.json").write_text(json.dumps(fmeta, indent=1, default=str))
    print("seconds", json.dumps({k: round(v, 1) for k, v in secs.items()}), flush=True)
    if not score:
        return out / "segmentation/s0"
    gt = load_gt()
    res = score_regions(gt, seg_on_gt_grid(out / "segmentation/s0"))
    for region, s in res.items():
        print(f"FINAL {region:8s}: VOI {s['voi_total']:.3f} (split {s['voi_over']:.3f}, merge {s['voi_under']:.3f}) "
              f"ARAND {s['arand']:.3f} PQ {s['pq']:.3f}", flush=True)
    (out.parent / f"{out.stem}_scores.json").write_text(json.dumps({"final": res, "seconds": secs}, indent=1,
                                                                    default=float))
    return out / "segmentation/s0"
