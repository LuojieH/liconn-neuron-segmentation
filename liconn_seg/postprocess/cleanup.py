"""Two cleanup steps after GraphMWS, both avoiding label 0 (metrics.py treats predicted 0 as one merged object for VOI,
ARAND and ARI, but as no object for PQ).

5. merge_small_lut  Segments smaller than `min_size` voxels (8 nm) are absorbed, smallest first, into the
                    neighbouring segment they share the strongest affinity edge with (region graph from
                    AffAgglom). Small isolated islands (no graph neighbour) are deleted and refilled by step 6. The model card instead *deletes* segments < 20k voxels (sets them to 0), which
                    VOI/ARAND then score as one giant merged object.
6. ExpandLabels     Volara blockwise task: every unlabelled voxel within `distance` voxels of a segment takes the
                    label of the nearest one (skimage.segmentation.expand_labels). The model predicts thicker
                    boundaries than the GT draws (13.6% of GT-labelled voxels were left at 0); the reach is
                    capped so large extracellular gaps stay unlabelled. Context = distance, so the blockwise result
                    equals the whole-volume result.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from funlib.geometry import Coordinate, Roi
from skimage.segmentation import expand_labels

from volara.blockwise import BlockwiseTask
from volara.datasets import Labels
from volara.utils import PydanticCoordinate


def merge_small_lut(db_path: Path, lut: np.ndarray, min_size: int) -> np.ndarray:
    """Return a new fragment -> segment LUT (2 x N, Volara format) with small segments merged away."""
    con = sqlite3.connect(str(db_path))
    nodes = np.array(con.execute("select id, size from nodes").fetchall(), dtype=np.int64).reshape(-1, 2)
    edges = np.array(con.execute("select u, v, aff from edges where aff is not null").fetchall(),
                     dtype=np.float64).reshape(-1, 3)
    con.close()
    frag2seg = dict(zip(lut[0].tolist(), lut[1].tolist()))
    seg_of = lambda f: frag2seg.get(f, f)  # fragments without edges are their own segment
    size: dict[int, int] = {}
    for f, s in nodes.tolist():
        size[seg_of(f)] = size.get(seg_of(f), 0) + s
    adj: dict[int, dict[int, float]] = {s: {} for s in size}
    for u, v, a in edges.tolist():
        su, sv = seg_of(int(u)), seg_of(int(v))
        if su != sv:
            adj.setdefault(su, {})
            adj.setdefault(sv, {})
            adj[su][sv] = max(a, adj[su].get(sv, -1.0))
            adj[sv][su] = adj[su][sv]
    parent = {s: s for s in adj}

    def root(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for s in sorted(size, key=size.get):
        r = root(s)
        if r != s or size.get(r, 0) >= min_size or not adj.get(r):
            continue
        t = max(adj[r], key=adj[r].get)  # strongest neighbour (already a root: adjacency is kept on roots)
        parent[r] = t
        size[t] = size.get(t, 0) + size.pop(r, 0)
        for n, a in adj.pop(r).items():  # move r's edges to t, keeping the max affinity
            adj[n].pop(r, None)
            if n != t:
                adj[t][n] = max(a, adj[t].get(n, -1.0))
                adj[n][t] = adj[t][n]
    # what is still small has no neighbour in the graph (isolated islands): delete it; the following
    # ExpandLabels step fills those voxels from the surrounding segments instead of leaving label 0.
    frags = nodes[:, 0]
    final = [root(seg_of(int(f))) for f in frags]
    final = [r if size.get(r, 0) >= min_size else 0 for r in final]
    return np.array([frags, final], dtype=np.int64)


def delete_small_lut(db_path: Path, lut: np.ndarray, min_size: int) -> np.ndarray:
    """Return a new fragment -> segment LUT with every segment smaller than `min_size` voxels (8 nm) mapped to 0.

    The model card's and mia-evals' size rule (`postprocess.size_filter.drop_small_components`, which counts
    voxels per label, not per connected component), done on the region graph: a segment's size is the sum of
    its fragments' voxel counts, so the Volara Relabel that applies this LUT writes the filtered labelling.
    """
    con = sqlite3.connect(str(db_path))
    nodes = np.array(con.execute("select id, size from nodes").fetchall(), dtype=np.int64).reshape(-1, 2)
    con.close()
    frag2seg = dict(zip(lut[0].tolist(), lut[1].tolist()))
    seg = np.array([frag2seg.get(int(f), int(f)) for f in nodes[:, 0]], dtype=np.int64)
    uniq, inv = np.unique(seg, return_inverse=True)
    seg_size = np.bincount(inv, weights=nodes[:, 1])
    return np.array([nodes[:, 0], np.where(seg_size[inv] >= min_size, seg, 0)], dtype=np.int64)


class ExpandLabels(BlockwiseTask):
    task_type: Literal["expand-labels"] = "expand-labels"
    in_labels: Labels
    out_labels: Labels
    distance: int
    block_size: PydanticCoordinate = Coordinate(128, 128, 128)
    fit: Literal["shrink"] = "shrink"
    read_write_conflict: Literal[False] = False

    @property
    def task_name(self) -> str:
        return f"{self.out_labels.name}-{self.task_type}"

    @property
    def voxel_size(self) -> Coordinate:
        return self.in_labels.array("r").voxel_size

    @property
    def write_roi(self) -> Roi:
        roi = self.in_labels.array("r").roi
        return roi.intersect(self.roi) if self.roi is not None else roi

    @property
    def write_size(self) -> Coordinate:
        return self.block_size * self.voxel_size

    @property
    def context_size(self) -> Coordinate:
        return Coordinate((self.distance + 1,) * 3) * self.voxel_size

    def drop_artifacts(self):
        self.out_labels.drop()

    def init(self):
        src = self.in_labels.array("r")
        self.out_labels.prepare(self.write_roi.shape / self.voxel_size, self.block_size, self.write_roi.offset,
                                self.voxel_size, src.units, src.axis_names, src.types, np.uint64)

    @contextmanager
    def process_block_func(self):
        src = self.in_labels.array("r")
        dst = self.out_labels.array("r+")

        def process_block(block):
            data = src.to_ndarray(block.read_roi, fill_value=0)
            grown = expand_labels(data, distance=self.distance) if self.distance > 0 else data
            local = (block.write_roi - block.read_roi.offset) / self.voxel_size
            dst[block.write_roi] = grown[local.to_slices()]

        yield process_block
