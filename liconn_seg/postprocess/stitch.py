"""Blockwise mutex watershed with voxel-level seam stitching (mia-evals `mws_blockwise`, commit bba3598), as Volara
tasks.

The exact mutex watershed over a whole volume is one global pass over every voxel edge. mia-evals makes it
blockwise with one change of order: every edge inside a block is decided before any edge that crosses a block
face. Seams are then decided from the crossing voxel edges themselves, together with the mutexes ("never merge")
already found inside the blocks, instead of from averaged fragment scores. On this volume it makes about as few
merges as the exact watershed (342 against 332 merged pairs) but splits neurites at block faces (RESULTS.md section 2).

The algorithm is mia-evals' own code (`postprocess.mws_blockwise.segment_block`, `face_pairs`, `stitch`, run by
its numba kernel); these tasks only replace its driver with Volara:

  MwsBlocks   BlockwiseTask, no context. Per block: exact mutex watershed over the edges with both ends in the
              block (mia priorities: short-range attract with a, long-range repel with 1 - a, canonical order),
              local labels -> `local_data`, and a record for the stitch (live mutexes between clusters that touch
              a face, the face planes of labels and affinities, the cluster sizes) -> work_dir/seg_<z>_<y>_<x>.npz.
  MwsStitch   One block covering the volume (like Volara's GraphMWS). Builds every face's crossing edges (one per
              cluster pair: the first in canonical order), runs the kernel over the boundary clusters (carried
              mutexes first), and turns the result into a table: global cluster id -> segment, with segments
              smaller than `min_size` voxels mapped to 0 (mia-evals' `drop_small_components`, counted exactly
              from the per-block cluster sizes). -> work_dir/table.npy
  MwsRelabel  BlockwiseTask on the same blocks: local labels -> segments through the table -> `seg_data`.

Global cluster ids are the per-block local ids offset by the cumulative cluster count over blocks in C order, as
in mia-evals, so with the same block size the result is mia-evals' partition exactly.
Memory: stage 1 peaks at ~300 bytes a block voxel (40 GB for 512^3, 5 GB for 256^3) per worker.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from funlib.geometry import Coordinate, Roi

from volara.blockwise import BlockwiseTask
from volara.datasets import Affs, Labels
from volara.utils import PydanticCoordinate

from ..common import OFFSETS_ZYX, ROOT, rel

MIA_SRC = ROOT / "third_party/mia-evals/src"


def _mia():
    if str(MIA_SRC) not in sys.path:
        sys.path.insert(0, str(MIA_SRC))
    from postprocess import mws_blockwise as mb
    from postprocess.mws import LONG_OFFSETS, SHORT_OFFSETS
    return mb, [OFFSETS_ZYX.index(o) for o in SHORT_OFFSETS + LONG_OFFSETS]


class _Source:
    """mia-evals' source interface over a Volara Affs array: float affinities in mia's channel order."""

    def __init__(self, affs, order, roi: Roi, vs: Coordinate):
        self.affs, self.order, self.roi, self.vs = affs, order, roi, vs

    def read(self, low, size):
        r = Roi(self.roi.offset + Coordinate(low) * self.vs, Coordinate(size) * self.vs)
        a = self.affs.to_ndarray(r)
        return a[self.order].astype(np.float32) / 255.0

    def read_mask(self, low, size):
        return None


def _grid(roi: Roi, vs: Coordinate, block: Coordinate):
    shape = roi.shape / vs
    counts = [-(-s // b) for s, b in zip(shape, block)]
    return tuple(int(s) for s in shape), counts


class _MwsBase(BlockwiseTask):
    affs_data: Affs
    work_dir: Path
    block_size: PydanticCoordinate = Coordinate(512, 512, 512)
    fit: Literal["shrink"] = "shrink"
    read_write_conflict: Literal[False] = False

    @property
    def voxel_size(self) -> Coordinate:
        return self.affs_data.array("r").voxel_size

    @property
    def write_roi(self) -> Roi:
        roi = self.affs_data.array("r").roi
        return roi.intersect(self.roi) if self.roi is not None else roi

    @property
    def context_size(self) -> Coordinate:
        return Coordinate((0, 0, 0))

    def _index(self, block_roi: Roi) -> tuple[int, ...]:
        return tuple(int(i) for i in ((block_roi.begin - self.write_roi.offset) / self.voxel_size) /
                     self.block_size)


class MwsBlocks(_MwsBase):
    task_type: Literal["mws-blocks"] = "mws-blocks"
    local_data: Labels
    stride: int = 1

    @property
    def task_name(self) -> str:
        return f"{self.work_dir.name}-mws-blocks"

    @property
    def write_size(self) -> Coordinate:
        return self.block_size * self.voxel_size

    def drop_artifacts(self):
        self.local_data.drop()
        for f in self.work_dir.glob("seg_*.npz"):
            f.unlink()

    def init(self):
        self.work_dir.mkdir(parents=True, exist_ok=True)
        src = self.affs_data.array("r")
        chunk = Coordinate(min(128, b) for b in self.block_size)
        self.local_data.prepare(self.write_roi.shape / self.voxel_size, chunk, self.write_roi.offset,
                                self.voxel_size, src.units[1:] if len(src.units) == 4 else src.units,
                                ["z", "y", "x"], ["space"] * 3, np.uint32)

    @contextmanager
    def process_block_func(self):
        mb, order = _mia()
        affs = self.affs_data.array("r")
        out = self.local_data.array("r+")
        vs, roi = self.voxel_size, self.write_roi
        region, _ = _grid(roi, vs, self.block_size)
        source = _Source(affs, order, roi, vs)

        def process_block(block):
            idx = self._index(block.write_roi)
            low = tuple(int(x) for x in (block.write_roi.begin - roi.offset) / vs)
            high = tuple(int(x) for x in (block.write_roi.end - roi.offset) / vs)
            t0 = time.perf_counter()
            data = mb.segment_block(source, low, high, region, self.stride)
            labels = data.pop("labels")
            out[block.write_roi] = labels
            data["sizes"] = np.bincount(labels.ravel(), minlength=int(data["clusters"]) + 1).astype(np.int64)
            data["seconds"] = np.float64(time.perf_counter() - t0)
            dst = self.work_dir / ("seg_" + "_".join(map(str, idx)) + ".npz")
            np.savez(dst.with_suffix(".tmp.npz"), **data)
            dst.with_suffix(".tmp.npz").rename(dst)

        yield process_block


def _face_job(args):
    mb, _ = _mia()
    src_path, tgt_path, axis, low, high, region, b_src, b_tgt, stride = args
    with np.load(src_path) as s, np.load(tgt_path) as t:
        return mb.face_pairs(mb._face(s, "source", axis), mb._face(t, "target", axis), axis, low, high, region,
                             b_src, b_tgt, stride)


class MwsStitch(_MwsBase):
    task_type: Literal["mws-stitch"] = "mws-stitch"
    min_size: int = 20000
    stride: int = 1
    processes: int = 8

    @property
    def task_name(self) -> str:
        return f"{self.work_dir.name}-mws-stitch"

    @property
    def write_size(self) -> Coordinate:
        return self.write_roi.shape  # one block: the whole volume

    def drop_artifacts(self):
        for f in ("table.npy", "stitch.json"):
            (self.work_dir / f).unlink(missing_ok=True)

    def init(self):
        pass

    @contextmanager
    def process_block_func(self):
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        mb, _ = _mia()

        def process_block(block):
            t0 = time.perf_counter()
            vs, roi = self.voxel_size, self.write_roi
            region, counts = _grid(roi, vs, self.block_size)
            grid = list(itertools.product(*[range(c) for c in counts]))  # C order, as mia-evals
            path = {g: self.work_dir / ("seg_" + "_".join(map(str, g)) + ".npz") for g in grid}
            missing = [g for g in grid if not path[g].exists()]
            assert not missing, f"stage 1 incomplete: {missing[:5]}"
            n_clusters, sizes, mutexes = [], [], []
            for g in grid:
                with np.load(path[g]) as r:
                    n_clusters.append(int(r["clusters"]))
                    sizes.append(r["sizes"][1:])
                    mutexes.append(r["mutex"].astype(np.int64))
            bases = np.concatenate([[0], np.cumsum(n_clusters)[:-1]]).astype(np.int64)
            base = dict(zip(grid, bases.tolist()))
            box = {g: (tuple(i * b for i, b in zip(g, self.block_size)),
                       tuple(min((i + 1) * b, s) for i, b, s in zip(g, self.block_size, region))) for g in grid}
            jobs = []
            for g in grid:
                for axis in range(3):
                    nxt = list(g)
                    nxt[axis] += 1
                    nxt = tuple(nxt)
                    if nxt in path:
                        jobs.append((str(path[g]), str(path[nxt]), axis, box[g][0], box[g][1], region, base[g],
                                     base[nxt], self.stride))
            with ProcessPoolExecutor(self.processes, mp_context=get_context("spawn")) as pool:
                faces = list(pool.map(_face_job, jobs))
            t_faces = time.perf_counter() - t0
            table, stats = mb.stitch(faces, [m + b for m, b in zip(mutexes, bases)], int(sum(n_clusters)))
            table = table.astype(np.int64)
            # size rule on segments (mia-evals drop_small_components), from exact cluster sizes
            cl_size = np.concatenate([[0], np.concatenate(sizes)])
            seg_size = np.bincount(table, weights=cl_size, minlength=int(table.max()) + 1)
            small = seg_size < self.min_size
            small[0] = True
            final = np.where(small[table], 0, table)
            np.save(self.work_dir / "table.npy", final)
            stats.update(blocks=len(grid), clusters=int(sum(n_clusters)), segments_before_size_rule=int(stats["segments"]),
                         segments=int(len(np.unique(final)) - (1 if (final == 0).any() else 0)),
                         min_size=self.min_size, face_seconds=t_faces, seconds=time.perf_counter() - t0,
                         block_seconds=float(sum(float(np.load(path[g])["seconds"]) for g in grid)))
            (self.work_dir / "stitch.json").write_text(json.dumps(stats, indent=1, default=float))

        yield process_block


class MwsRelabel(_MwsBase):
    task_type: Literal["mws-relabel"] = "mws-relabel"
    local_data: Labels
    seg_data: Labels

    @property
    def task_name(self) -> str:
        return f"{self.work_dir.name}-mws-relabel"

    @property
    def write_size(self) -> Coordinate:
        return self.block_size * self.voxel_size

    def drop_artifacts(self):
        self.seg_data.drop()

    def init(self):
        src = self.local_data.array("r")
        chunk = Coordinate(min(128, b) for b in self.block_size)
        self.seg_data.prepare(self.write_roi.shape / self.voxel_size, chunk, self.write_roi.offset,
                              self.voxel_size, src.units, src.axis_names, src.types, np.uint64)

    @contextmanager
    def process_block_func(self):
        local = self.local_data.array("r")
        out = self.seg_data.array("r+")
        table = np.load(self.work_dir / "table.npy", mmap_mode="r")
        vs, roi = self.voxel_size, self.write_roi
        _, counts = _grid(roi, vs, self.block_size)
        grid = list(itertools.product(*[range(c) for c in counts]))
        n = []
        for g in grid:
            with np.load(self.work_dir / ("seg_" + "_".join(map(str, g)) + ".npz")) as r:
                n.append(int(r["clusters"]))
        base = dict(zip(grid, np.concatenate([[0], np.cumsum(n)[:-1]]).tolist()))
        count = dict(zip(grid, n))

        def process_block(block):
            g = self._index(block.write_roi)
            b, c = base[g], count[g]
            lookup = np.concatenate([[0], np.asarray(table[b + 1:b + c + 1])]).astype(np.uint64)
            out[block.write_roi] = lookup[local.to_ndarray(block.write_roi)]

        yield process_block


def run_stitch(affs_store: Path, out: Path, block: int = 512, workers: int = 4, min_size: int = 20000,
               processes: int = 8, roi: Roi | None = None) -> tuple[Path, dict]:
    """The default segmentation: MwsBlocks -> MwsStitch -> MwsRelabel on `affs_store`, written to
    `out/segmentation/s0` with OME metadata; work files in `<out>_work`. Returns (segmentation path, metadata)."""
    from volara.logging import set_log_basedir

    from ..common import git_commit, write_ome_group

    out = Path(out)
    work = out.parent / f"{out.stem}_work"
    set_log_basedir(out.parent / f"{out.stem}_volara_logs")
    affs = Affs(store=Path(affs_store))
    assert [tuple(o) for o in affs.neighborhood] == OFFSETS_ZYX
    local = Labels(store=out / "local/s0")
    seg = Labels(store=out / "segmentation/s0")
    common = dict(affs_data=affs, work_dir=work, block_size=Coordinate((block,) * 3), roi=roi)
    secs = {}
    t0 = time.perf_counter()
    MwsBlocks(**common, local_data=local, num_workers=workers).run_blockwise(multiprocessing=workers > 1)
    secs["blocks"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    MwsStitch(**common, min_size=min_size, processes=processes).run_blockwise(multiprocessing=False)
    secs["stitch"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    MwsRelabel(**common, local_data=local, seg_data=seg, num_workers=max(workers, 8)).run_blockwise(
        multiprocessing=True)
    secs["relabel"] = time.perf_counter() - t2
    secs["total"] = time.perf_counter() - t0
    stats = json.loads((work / "stitch.json").read_text())
    arr = seg.array("r")
    meta = {"stage": "final segmentation", "method": "mutex watershed, blockwise with voxel-level seam stitching",
            "affinities": rel(affs_store), "block_size_voxels": block, "min_segment_size_voxels_8nm": min_size,
            "steps": [f"MwsBlocks (Volara BlockwiseTask): exact mutex watershed per {block}^3 block, mia-evals "
                      "priorities (short-range attract with a, long-range repel with 1 - a), no context",
                      "MwsStitch: seams decided from the crossing voxel edges, carried mutexes first "
                      "(mia-evals mws_blockwise bba3598)",
                      f"delete segments < {min_size} voxels (mia-evals drop_small_components)",
                      "MwsRelabel (Volara BlockwiseTask)"],
            "no_parameter_tuned_on_gt": True, "stitch_stats": stats, "seconds": secs, "git_commit": git_commit()}
    write_ome_group(out / "segmentation", arr.voxel_size, arr.roi.offset, extra=meta)
    return out / "segmentation/s0", meta
