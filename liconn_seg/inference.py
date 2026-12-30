"""Volara blockwise task that runs the pretrained affinity model.

Each daisy block writes a `block_size` cube (default 128^3 at 8 nm) and reads `context` voxels around it
(default 64), so the network always sees a 256^3 window (the size it was trained and benchmarked on) and only
the well-contextualised centre is kept ("valid-centre" tiling: no blending, no read/write conflicts, every
block independent and idempotent). Windows that overhang the volume are mirror-padded.

Output: uint8 affinities, value = round(255 * sigmoid(0.2 * logit)) (the model card's whole-volume recipe),
channels ordered as the model's offsets but expressed in (z, y, x) for Volara.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from funlib.geometry import Coordinate, Roi

from volara.blockwise import BlockwiseTask
from volara.datasets import Affs, Raw
from volara.utils import PydanticCoordinate

from .common import OFFSETS_ZYX, load_model


class AffinityPredict(BlockwiseTask):
    task_type: Literal["affinity-predict"] = "affinity-predict"
    raw: Raw
    affs: Affs
    norm_bounds: tuple[float, float]
    block_size: PydanticCoordinate = Coordinate(128, 128, 128)
    context: PydanticCoordinate = Coordinate(64, 64, 64)
    temperature: float = 0.2
    device: str = "cuda"
    timing_file: Path | None = None
    gpus: list[int] | None = None  # with several daisy workers: each worker process takes one of these GPUs

    fit: Literal["overhang"] = "overhang"
    read_write_conflict: Literal[False] = False

    @property
    def task_name(self) -> str:
        return f"{self.affs.name}-{self.task_type}"

    @property
    def voxel_size(self) -> Coordinate:
        return self.raw.array("r").voxel_size

    @property
    def write_roi(self) -> Roi:
        roi = self.raw.array("r").roi
        return roi.intersect(self.roi) if self.roi is not None else roi

    @property
    def write_size(self) -> Coordinate:
        return self.block_size * self.voxel_size

    @property
    def context_size(self) -> Coordinate:
        return self.context * self.voxel_size

    def drop_artifacts(self):
        self.affs.drop()

    def select_gpu(self) -> int | None:
        """With `gpus` (multi-GPU run, one daisy worker per GPU): this worker's GPU, by worker id modulo the list,
        made the current CUDA device so `self.device == "cuda"` refers to it. Returns the GPU index or None."""
        if not self.gpus:
            return None
        import daisy
        import torch

        gpu = self.gpus[int(daisy.Context.from_env()["worker_id"]) % len(self.gpus)]
        torch.cuda.set_device(gpu)
        return gpu

    def init(self):
        raw = self.raw.array("r")
        self.affs.prepare(
            shape=(len(OFFSETS_ZYX), *(self.write_roi.shape / self.voxel_size)),
            chunk_shape=(len(OFFSETS_ZYX), *self.block_size),
            offset=self.write_roi.offset,
            voxel_size=self.voxel_size,
            units=raw.units,
            axis_names=["c^", *raw.axis_names],
            types=["channel", "space", "space", "space"],
            dtype=np.uint8,
        )

    @contextmanager
    def process_block_func(self):
        import torch

        raw = self.raw.array("r")
        affs = self.affs.array("r+")
        lo, hi = self.norm_bounds
        net, _ = load_model(self.device)
        vs = self.voxel_size
        timings = []

        def process_block(block):
            t0 = time.perf_counter()
            # ---- read (I/O): intersect with the volume, mirror-pad the rest
            inside = block.read_roi.intersect(raw.roi)
            data = raw.to_ndarray(inside)
            pad_lo = (inside.begin - block.read_roi.begin) / vs
            pad_hi = (block.read_roi.end - inside.end) / vs
            t1 = time.perf_counter()
            # ---- preprocess + model + postprocess (compute)
            img = np.clip((data.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
            if any(pad_lo) or any(pad_hi):
                img = np.pad(img, list(zip(pad_lo, pad_hi)), mode="reflect")
            x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 1, 0)))[None, None].to(self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                logits = net(x)[0]
            c, n = self.context, logits.shape[1:]  # n in (x, y, z) order here
            # keep the centre; explicit stops so that context 0 keeps everything ([0:-0] would be empty)
            logits = logits[:, c[2]:n[0] - c[2], c[1]:n[1] - c[1], c[0]:n[2] - c[0]]
            out = torch.sigmoid(self.temperature * logits.float()).mul_(255).round_().to(torch.uint8)
            out = out.permute(0, 3, 2, 1).cpu().numpy()  # -> (6, z, y, x); channel order = OFFSETS_ZYX
            if self.device == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            # ---- write (I/O): only the part of the block inside the output array
            write_roi = block.write_roi.intersect(affs.roi)
            local = (write_roi - block.write_roi.offset) / vs
            affs[write_roi] = out[(slice(None), *local.to_slices())]
            t3 = time.perf_counter()
            timings.append({"block": int(block.block_id[1]), "voxels": int(np.prod(write_roi.shape / vs)),
                            "read_s": t1 - t0, "compute_s": t2 - t1, "write_s": t3 - t2})

        try:
            yield process_block
        finally:
            if self.timing_file is not None and timings:
                self.timing_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.timing_file, "a") as f:
                    for t in timings:
                        f.write(json.dumps(t) + "\n")



def blend_weight(n: int = 256) -> np.ndarray:
    """mia-train's tile weight (src/prediction/dense.py `blend_weight`): chessboard distance to the tile's
    outside, i.e. min over axes of (distance to the nearer face + 1). Low at the faces, high at the centre."""
    ramp = (np.minimum(np.arange(n), n - 1 - np.arange(n)) + 1).astype(np.float32)
    return np.minimum(np.minimum(ramp[:, None, None], ramp[None, :, None]), ramp[None, None, :])


def lattice(extent: int, patch: int = 256, stride: int = 128) -> list[int]:
    """mia-train's tile starts along one axis: k * stride while the tile fits, plus one tile flush with the end
    if the strides stop short. Every tile lies inside the volume (no padding)."""
    starts = list(range(0, extent - patch + 1, stride))
    if starts[-1] + patch < extent:
        starts.append(extent - patch)
    return starts


class BlendedAffinityPredict(AffinityPredict):
    """The model card's tiling: 256^3 tiles at stride 128 on a lattice anchored at the volume origin, every tile's
    sigmoid(0.2 * logit) weighted by `blend_weight` and averaged where tiles overlap (mia-train `predict_volume`).

    Blockwise as in mia-train's `prediction.blockwise`: each daisy block runs every lattice tile that meets its
    write box and keeps only its own voxels, so the result is identical for any block size (a tile straddling a
    block face is run once per block it meets; that is the only cost of blocking). Output encoding as
    AffinityPredict: uint8 = round(255 * blended value).
    """

    task_type: Literal["affinity-predict-blended"] = "affinity-predict-blended"
    block_size: PydanticCoordinate = Coordinate(512, 512, 512)
    context: PydanticCoordinate = Coordinate(128, 128, 128)  # a tile meeting the box reaches 255 voxels out
    patch: int = 256
    stride: int = 128

    def init(self):
        raw = self.raw.array("r")
        self.affs.prepare(
            shape=(len(OFFSETS_ZYX), *(self.write_roi.shape / self.voxel_size)),
            chunk_shape=(len(OFFSETS_ZYX), 128, 128, 128),
            offset=self.write_roi.offset,
            voxel_size=self.voxel_size,
            units=raw.units,
            axis_names=["c^", *raw.axis_names],
            types=["channel", "space", "space", "space"],
            dtype=np.uint8,
        )

    @contextmanager
    def process_block_func(self):
        import torch

        raw = self.raw.array("r")
        affs = self.affs.array("r+")
        lo, hi = self.norm_bounds
        net, _ = load_model(self.device)
        vs = self.voxel_size
        extent = raw.roi.shape / vs
        origin = raw.roi.offset / vs
        starts = [lattice(int(e), self.patch, self.stride) for e in extent]
        weight = torch.from_numpy(blend_weight(self.patch)).to(self.device)
        timings = []

        def process_block(block):
            t0 = time.perf_counter()
            box = block.write_roi.intersect(affs.roi)
            b0 = box.begin / vs - origin
            b1 = box.end / vs - origin
            tiles = [[s for s in st if s < e1 and s + self.patch > e0] for st, e0, e1 in zip(starts, b0, b1)]
            r0 = [t[0] for t in tiles]
            r1 = [t[-1] + self.patch for t in tiles]
            read = Roi((origin + Coordinate(r0)) * vs, Coordinate([b - a for a, b in zip(r0, r1)]) * vs)
            data = raw.to_ndarray(read)
            t1 = time.perf_counter()
            img = np.clip((data.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
            img_t = torch.from_numpy(img).to(self.device)
            shape = tuple(int(b - a) for a, b in zip(b0, b1))
            total = torch.zeros((len(OFFSETS_ZYX), *shape), dtype=torch.float32, device=self.device)
            wsum = torch.zeros(shape, dtype=torch.float32, device=self.device)
            n_tiles = 0
            for tz in tiles[0]:
                for ty in tiles[1]:
                    for tx in tiles[2]:
                        t = (tz, ty, tx)
                        local = tuple(slice(s - r, s - r + self.patch) for s, r in zip(t, r0))
                        x = img_t[local].permute(2, 1, 0).contiguous()[None, None]  # model axis order (x, y, z)
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                             enabled=self.device == "cuda"):
                            logits = net(x)[0]
                        p = torch.sigmoid(self.temperature * logits.float()).permute(0, 3, 2, 1)  # (6, z, y, x)
                        # part of the tile inside the box, in tile and in box coordinates
                        tin = tuple(slice(max(s, e0) - s, min(s + self.patch, e1) - s) for s, e0, e1 in zip(t, b0, b1))
                        bin_ = tuple(slice(max(s, e0) - e0, min(s + self.patch, e1) - e0)
                                     for s, e0, e1 in zip(t, b0, b1))
                        w = weight[tin]
                        total[(slice(None), *bin_)] += p[(slice(None), *tin)] * w
                        wsum[bin_] += w
                        n_tiles += 1
            out = (total / wsum).mul_(255).round_().to(torch.uint8).cpu().numpy()
            if self.device == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            affs[box] = out
            t3 = time.perf_counter()
            timings.append({"block": int(block.block_id[1]), "voxels": int(np.prod(shape)), "tiles": n_tiles,
                            "read_s": t1 - t0, "compute_s": t2 - t1, "write_s": t3 - t2})

        try:
            yield process_block
        finally:
            if self.timing_file is not None and timings:
                self.timing_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.timing_file, "a") as f:
                    for t in timings:
                        f.write(json.dumps(t) + "\n")


class FastAffinityPredict(AffinityPredict):
    """Same windows and same output as AffinityPredict (256^3 window, central 128^3 kept, mirror padding at the
    volume faces), organised for one GPU:

    - a daisy block writes `block_size` (default 256^3 = 2 x 2 x 2 windows) and reads it once with 64 voxels of
      context, instead of 8 separate 256^3 reads;
    - normalisation runs on the GPU; windows go through the network `batch` at a time, optionally through
      torch.compile (bf16 autocast as before);
    - the block's output is assembled on the GPU, copied back once, and written with ONE call on the zarr array
      (all its 128^3 chunks compressed and stored concurrently), bypassing the funlib array wrapper, whose
      per-chunk write was ~0.7 s of the 3.2 s per window in the first run.
    Windows whose 128^3 write box lies outside the volume are skipped. A block returns (and is marked done)
    only after its write has finished, so resuming stays safe.
    """

    task_type: Literal["affinity-predict-fast"] = "affinity-predict-fast"
    block_size: PydanticCoordinate = Coordinate(256, 256, 256)
    window: int = 256
    batch: int = 2
    compile: bool = True

    def init(self):
        raw = self.raw.array("r")
        keep = self.window - 2 * self.context[0]
        self.affs.prepare(
            shape=(len(OFFSETS_ZYX), *(self.write_roi.shape / self.voxel_size)),
            chunk_shape=(len(OFFSETS_ZYX), keep, keep, keep),
            offset=self.write_roi.offset,
            voxel_size=self.voxel_size,
            units=raw.units,
            axis_names=["c^", *raw.axis_names],
            types=["channel", "space", "space", "space"],
            dtype=np.uint8,
        )

    @contextmanager
    def process_block_func(self):
        import itertools

        import torch
        import zarr

        raw = self.raw.array("r")
        out_arr = zarr.open_array(str(self.affs.store), mode="r+")
        out_off = Coordinate(out_arr.attrs["offset"])
        vol_shape = Coordinate(out_arr.shape[1:])
        lo, hi = self.norm_bounds
        gpu = self.select_gpu()
        net, _ = load_model(self.device)
        fwd = torch.compile(net) if self.compile else net
        vs = self.voxel_size
        ctx = self.context[0]
        keep = self.window - 2 * ctx
        timings = []

        def process_block(block):
            t0 = time.perf_counter()
            inside = block.read_roi.intersect(raw.roi)
            data = raw.to_ndarray(inside)
            pad_lo = (inside.begin - block.read_roi.begin) / vs
            pad_hi = (block.read_roi.end - inside.end) / vs
            if any(pad_lo) or any(pad_hi):
                data = np.pad(data, list(zip(pad_lo, pad_hi)), mode="reflect")
            t1 = time.perf_counter()
            img = torch.from_numpy(data.astype(np.int32)).to(self.device, non_blocking=False).float()
            img = img.sub_(lo).div_(hi - lo).clamp_(0.0, 1.0)
            w0 = (block.write_roi.begin - out_off) / vs  # block write box in output voxels
            n = block.write_roi.shape / vs
            grid = [range(0, s, keep) for s in n]
            # windows whose write box starts inside the volume
            wins = [o for o in itertools.product(*grid) if all(w + a < vs_ for w, a, vs_ in zip(w0, o, vol_shape))]
            out = torch.zeros((len(OFFSETS_ZYX), *n), dtype=torch.uint8, device=self.device)
            for i in range(0, len(wins), self.batch):
                group = wins[i:i + self.batch]
                x = torch.stack([img[o[0]:o[0] + self.window, o[1]:o[1] + self.window, o[2]:o[2] + self.window]
                                 for o in group])
                x = x.permute(0, 3, 2, 1).contiguous()[:, None]  # model axis order (x, y, z)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    logits = fwd(x)
                logits = logits[:, :, ctx:ctx + keep, ctx:ctx + keep, ctx:ctx + keep]
                p = torch.sigmoid(self.temperature * logits.float()).mul_(255).round_().to(torch.uint8)
                for o, po in zip(group, p.permute(0, 1, 4, 3, 2)):  # -> (6, z, y, x)
                    out[:, o[0]:o[0] + keep, o[1]:o[1] + keep, o[2]:o[2] + keep] = po
            out_np = out.cpu().numpy()
            t2 = time.perf_counter()
            e = [min(s, v - w) for s, v, w in zip(n, vol_shape, w0)]  # clip to the volume
            out_arr[(slice(None), *[slice(w, w + s) for w, s in zip(w0, e)])] = out_np[(slice(None),
                                                                                        *[slice(0, s) for s in e])]
            t3 = time.perf_counter()
            row = {"block": int(block.block_id[1]), "voxels": int(np.prod(e)), "windows": len(wins),
                   "read_s": t1 - t0, "compute_s": t2 - t1, "write_s": t3 - t2, "gpu": gpu, "end_unix": time.time()}
            if self.timing_file is not None:  # one line per block, written at once: daisy may end an idle worker
                self.timing_file.parent.mkdir(parents=True, exist_ok=True)  # before its exit code runs
                with open(self.timing_file, "a") as f:
                    f.write(json.dumps(row) + "\n")

        try:
            yield process_block
        finally:
            if self.timing_file is not None and timings:
                self.timing_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.timing_file, "a") as f:
                    for t in timings:
                        f.write(json.dumps(t) + "\n")
