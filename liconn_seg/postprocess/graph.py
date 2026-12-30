"""Volara postprocessing: affinities -> fragments -> region graph -> global agglomeration -> segmentation.

Stage A (depends on the biases)
  1. ExtractFrags  blockwise mutex watershed on (affinity + bias) with all 6 offsets: an edge attracts if
                   affinity + bias > 0 and repels (mutex constraint) otherwise; strongest edges first. Tiny
                   noise breaks ties of uint8 values; specks < `remove_debris` voxels are dropped (boundary
                   noise). Output: over-segmented fragments with ids unique across blocks.
  2. AffAgglom     for every pair of touching fragments: mean short-range affinity across their contact,
                   stored as an edge attribute in a SQLite region graph. With `long_score`, also the mean
                   long-range affinity for every fragment pair linked by a long-range offset ("aff_long").
Stage B (depends on the merge threshold)
  3. GraphMWS      mutex watershed on the fragment graph with edge weight = mean_aff - threshold;
                   merges fragments across block boundaries. Output: fragment -> segment lookup table.
                   Threshold-free mode (threshold None, needs `long_score`): the mia-evals mutex watershed rule
                   on the region graph -- an attractive edge of weight mean_aff and a repulsive edge of weight
                   aff_long - 1 per pair, strongest first, nothing to tune.
  4. Relabel       applies the lookup table blockwise -> segmentation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from funlib.geometry import Coordinate, Roi
from pydantic import BaseModel

from volara.blockwise import AffAgglom, ExtractFrags, GraphMWS, Relabel
from volara.datasets import Affs, Labels
from volara.dbs import SQLite
from volara.logging import set_log_basedir
from volara.lut import LUT

from ..common import OFFSETS_ZYX, git_commit, rel, write_ome_group

SHORT = [o for o in OFFSETS_ZYX if max(o) == 1]
LONG = [o for o in OFFSETS_ZYX if max(o) > 1]


def _tag(threshold: float | None) -> str:
    return "mws" if threshold is None else f"t{threshold:.2f}"


def _weights(threshold: float | None) -> dict[str, tuple[float, float]]:
    """GraphMWS edge weights: w * attr + b per attribute, positive merges, negative splits, |weight| orders.
    None: mia-evals' priorities (attract with mean short-range aff, repel with 1 - mean long-range aff)."""
    return {"aff": (1.0, 0.0), "aff_long": (1.0, -1.0)} if threshold is None else {"aff": (1.0, -threshold)}


def _graph_step(threshold: float | None) -> str:
    if threshold is None:
        return ("volara GraphMWS, threshold-free: attractive edge = mean short-range aff, repulsive edge = "
                "1 - mean long-range aff (mia-evals mutex watershed priorities on the region graph)")
    return f"volara GraphMWS (edge weight = mean_aff - {threshold})"


def _edge_attrs(long_score: bool) -> dict[str, str]:
    return {"aff": "float", "aff_long": "float"} if long_score else {"aff": "float"}


class SeededExtractFrags(ExtractFrags):
    """ExtractFrags whose tie-breaking noise (np.random.randn in volara) is seeded by the block id.

    Plain ExtractFrags draws from the global RNG, so the result depends on which worker handles which block
    in which order (1 vs 8 workers gave 490 vs 480 fragments on the same region). Seeding per block makes the
    output identical for any number of workers and on re-runs.
    """

    def watershed_in_block(self, block, *args, **kwargs):
        np.random.seed(int(block.block_id[1]) % (2**32))
        return super().watershed_in_block(block, *args, **kwargs)


class FragmentConfig(BaseModel):
    bias_short: float = -0.5
    bias_long: float = -0.5
    sigma: tuple[int, int, int] | None = None  # optional smoothing used only to order the watershed
    noise_eps: float | None = 0.001  # breaks ties of uint8 affinities
    remove_debris: int = 100  # drop specks < 100 voxels at 8 nm (boundary noise, ~95% of raw fragments)
    block_size: tuple[int, int, int] = (128, 128, 128)
    context: tuple[int, int, int] = (16, 16, 16)  # >= longest offset (10)
    long_score: bool = False  # also store mean long-range affinity per pair (threshold-free GraphMWS)
    num_workers: int = 1


def _paths(out: Path):
    return {"frags": out / "fragments/s0", "db": out.parent / f"{out.stem}_graph.db",
            # NB volara 1.0.4: LUT(path=Path without ".npz") saves "<path>.npz" but loads "<path>" -> None
            "lut": lambda tag: out.parent / f"{out.stem}_lut_{tag}.npz",
            "seg": lambda tag: out / f"segmentation_{tag}/s0"}


def _affs(affs_store: Path) -> Affs:
    affs = Affs(store=affs_store)
    assert [tuple(o) for o in affs.neighborhood] == OFFSETS_ZYX, affs.neighborhood
    return affs


def run_fragments(affs_store: Path, out: Path, cfg: FragmentConfig, roi: Roi | None = None) -> Roi:
    """Stage A: fragments/s0 and the region graph in `out`. Returns the processed ROI."""
    out.mkdir(parents=True, exist_ok=True)
    set_log_basedir(out.parent / f"{out.stem}_volara_logs")
    p = _paths(out)
    affs = _affs(affs_store)
    roi = affs.array("r").roi if roi is None else roi.intersect(affs.array("r").roi)
    frags = Labels(store=p["frags"])
    db = SQLite(path=p["db"], edge_attrs=_edge_attrs(cfg.long_score))
    bias = [cfg.bias_short if max(o) == 1 else cfg.bias_long for o in OFFSETS_ZYX]
    bs, ctx = Coordinate(cfg.block_size), Coordinate(cfg.context)
    extract = SeededExtractFrags(db=db, affs_data=affs, frags_data=frags, block_size=bs, context=ctx, bias=bias,
                           sigma=Coordinate(cfg.sigma) if cfg.sigma else None, noise_eps=cfg.noise_eps,
                           remove_debris=cfg.remove_debris, roi=roi, num_workers=cfg.num_workers)
    agglom = AffAgglom(db=db, affs_data=affs, frags_data=frags, block_size=bs, context=ctx,
                       scores={"aff": SHORT, "aff_long": LONG} if cfg.long_score else {"aff": SHORT}, roi=roi,
                       num_workers=cfg.num_workers)
    (extract + agglom).run_blockwise(multiprocessing=cfg.num_workers > 1)
    meta = {"stage": "fragments", "config": cfg.model_dump(), "roi_nm": [list(roi.offset), list(roi.shape)],
            "bias_per_offset_zyx": dict(zip(map(str, OFFSETS_ZYX), bias)), "affinities": rel(affs_store),
            "steps": ["volara ExtractFrags (blockwise mutex watershed)",
                      "volara AffAgglom (mean short-range affinity per fragment contact"
                      + (" + mean long-range affinity per long-range fragment pair" if cfg.long_score else "")
                      + " -> SQLite graph)"],
            "git_commit": git_commit()}
    write_ome_group(out / "fragments", affs.array("r").voxel_size, roi.offset, extra=meta)
    (out.parent / f"{out.stem}_fragments.json").write_text(json.dumps(meta, indent=1, default=str))
    return roi


def run_agglomeration(out: Path, threshold: float | None, roi: Roi, block_size=(128, 128, 128)) -> Path:
    """Stage B: GraphMWS + Relabel at one merge threshold (None: threshold-free). Returns the segmentation path."""
    tag = _tag(threshold)
    # one log dir per threshold: Relabel's task name is "<array name>-relabel" = "s0-relabel" for every
    # threshold, and a shared blocks_done cache would make later thresholds skip every block.
    set_log_basedir(out.parent / f"{out.stem}_volara_logs" / tag)
    p = _paths(out)
    db = SQLite(path=p["db"], edge_attrs=_edge_attrs(threshold is None))
    lut = LUT(path=p["lut"](tag))
    frags = Labels(store=p["frags"])
    seg = Labels(store=p["seg"](tag))
    graph = GraphMWS(db=db, lut=lut, weights=_weights(threshold), roi=roi)
    relabel = Relabel(frags_data=frags, seg_data=seg, lut=lut, block_size=Coordinate(block_size), roi=roi)
    (graph + relabel).run_blockwise(multiprocessing=False)
    fmeta = json.loads((out.parent / f"{out.stem}_fragments.json").read_text())
    meta = {**fmeta, "stage": "segmentation", "merge_threshold": threshold,
            "steps": fmeta["steps"] + [_graph_step(threshold),
                                       "volara Relabel (fragment -> segment lookup table)"]}
    write_ome_group(p["seg"](tag).parent, frags.array("r").voxel_size, roi.offset, extra=meta)
    return p["seg"](tag)


def run_cleanup(out: Path, threshold: float | None, min_size: int, distance: int, roi: Roi, num_workers: int = 1,
                block_size=(128, 128, 128), size_rule: str = "merge") -> Path:
    """Steps 5-6 (liconn_seg/postprocess/cleanup.py) on top of stage B: merge small segments into their strongest neighbour
    (size_rule "merge") or delete them to 0 (size_rule "delete", the model card / mia-evals rule) in the region
    graph, relabel with Volara, then grow segments into unlabelled voxels. Writes the final `segmentation/s0`.

    With workers, this runs in a freshly spawned interpreter: daisy forks its workers, and a fork from a process
    that has already used OpenMP (e.g. scoring earlier in the same script) makes libomp abort every child."""
    assert size_rule in ("merge", "delete"), size_rule
    args = (out, threshold, min_size, distance, roi, num_workers, block_size, size_rule)
    if num_workers > 1:
        import multiprocessing as mp
        proc = mp.get_context("spawn").Process(target=_run_cleanup, args=args)
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"cleanup failed (exit code {proc.exitcode}); see the volara logs")
        return out / "segmentation/s0"
    return _run_cleanup(*args)


def _run_cleanup(out: Path, threshold: float | None, min_size: int, distance: int, roi: Roi, num_workers: int,
                 block_size, size_rule: str = "merge") -> Path:
    from .cleanup import ExpandLabels, delete_small_lut, merge_small_lut

    tag = _tag(threshold)
    p = _paths(out)
    clean_tag = f"{tag}_ms{min_size}" if size_rule == "merge" else f"{tag}_del{min_size}"
    set_log_basedir(out.parent / f"{out.stem}_volara_logs" / clean_tag)
    lut_in = LUT(path=p["lut"](tag)).load()
    assert lut_in is not None, p["lut"](tag)
    lut_clean = LUT(path=p["lut"](clean_tag))
    small = merge_small_lut if size_rule == "merge" else delete_small_lut
    lut_clean.save(small(p["db"], lut_in, min_size))
    frags = Labels(store=p["frags"])
    merged = Labels(store=p["seg"](clean_tag))
    final = Labels(store=out / "segmentation/s0")
    bs = Coordinate(block_size)
    relabel = Relabel(frags_data=frags, seg_data=merged, lut=lut_clean, block_size=bs, roi=roi,
                      num_workers=num_workers)
    expand = ExpandLabels(in_labels=merged, out_labels=final, distance=distance, block_size=bs, roi=roi,
                          num_workers=num_workers)
    (relabel + expand).run_blockwise(multiprocessing=num_workers > 1)
    fmeta = json.loads((out.parent / f"{out.stem}_fragments.json").read_text())
    meta = {**fmeta, "stage": "final segmentation", "merge_threshold": threshold,
            "min_segment_size_voxels_8nm": min_size, "size_rule": size_rule, "expand_distance_voxels_8nm": distance,
            "steps": fmeta["steps"] + [_graph_step(threshold),
                                       f"merge segments < {min_size} voxels into strongest graph neighbour; "
                                       "delete isolated ones" if size_rule == "merge" else
                                       f"delete segments < {min_size} voxels (set to 0; model card / mia-evals rule)",
                                       "volara Relabel",
                                       f"ExpandLabels (Volara BlockwiseTask): grow into unlabelled voxels "
                                       f"up to {distance} voxels"]}
    for group in (p["seg"](clean_tag).parent, out / "segmentation"):
        write_ome_group(group, frags.array("r").voxel_size, roi.offset, extra=meta)
    (out.parent / f"{out.stem}_final.json").write_text(json.dumps(meta, indent=1, default=str))
    return out / "segmentation/s0"
