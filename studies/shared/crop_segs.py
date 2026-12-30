"""Registry of the segmentations compared in RESULTS.md: name -> (description, loader returning the labels on the native
GT grid). Used by score_designs.py, skeleton_scores.py and the studies that compare rows.

Whole-volume runs are read from outputs/ (the pipeline's outputs, the comparative designs under outputs/designs, the
block-size rounds under outputs/designs/fair_blocks); crop runs (GT box + margin) from the studies that make them.
A row whose outputs have not been produced raises when it is loaded."""
from __future__ import annotations

import sys
from pathlib import Path

import fastremap
import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/mia-evals/src"))
from liconn_seg.postprocess.cleanup import merge_small_lut  # noqa: E402
from liconn_seg.evaluate import sample_on_gt_grid, seg_on_gt_grid  # noqa: E402

CROP_OFFSET_NM = (176, 2656, 2656)
OUT = ROOT / "outputs"


def _crop(frag_zarr: Path, lut_npz: Path, db: Path | None = None, min_size: int = 0) -> np.ndarray:
    arr = zarr.open_array(str(frag_zarr / "fragments/s0"), mode="r")
    assert tuple(arr.attrs["offset"]) == CROP_OFFSET_NM, arr.attrs["offset"]
    lut = np.load(lut_npz)["fragment_segment_lut"]
    if min_size:
        lut = merge_small_lut(db, lut, min_size)
    seg = fastremap.remap(arr[:], dict(zip(lut[0].tolist(), lut[1].tolist())), preserve_missing_labels=True)
    return sample_on_gt_grid(seg, CROP_OFFSET_NM, (8, 8, 8))


def _crop_array(path: Path) -> np.ndarray:
    arr = zarr.open_array(str(path), mode="r")
    assert tuple(arr.attrs["offset"]) == CROP_OFFSET_NM, arr.attrs["offset"]
    return sample_on_gt_grid(arr, CROP_OFFSET_NM, (8, 8, 8))


def _delete_small(frag_zarr: Path, lut_npz: Path, min_size: int) -> np.ndarray:
    from postprocess.size_filter import drop_small_components
    arr = zarr.open_array(str(frag_zarr / "fragments/s0"), mode="r")
    assert tuple(arr.attrs["offset"]) == CROP_OFFSET_NM, arr.attrs["offset"]
    lut = np.load(lut_npz)["fragment_segment_lut"]
    seg = fastremap.remap(arr[:], dict(zip(lut[0].tolist(), lut[1].tolist())), preserve_missing_labels=True)
    return sample_on_gt_grid(drop_small_components(seg, min_size), CROP_OFFSET_NM, (8, 8, 8))


def _whole_delete(seg_store: Path, min_size: int) -> np.ndarray:
    """A whole-volume segmentation on the GT grid, with segments smaller than min_size voxels (counted over the
    whole volume, as drop_small_components does) set to 0."""
    arr = zarr.open_array(str(seg_store), mode="r")
    counts: dict[int, int] = {}
    for z0 in range(0, arr.shape[0], 64):
        u, c = fastremap.unique(np.asarray(arr[z0:z0 + 64]), return_counts=True)
        for k, n in zip(u.tolist(), c.tolist()):
            counts[k] = counts.get(k, 0) + n
    small = [k for k, n in counts.items() if n < min_size and k != 0]
    crop = sample_on_gt_grid(arr, arr.attrs["offset"], arr.attrs["voxel_size"])
    return fastremap.mask(crop, small) if small else crop


SW, BT, MA = OUT / "sweep", OUT / "blend_test", OUT / "mia_adapt"
DES = OUT / "designs"

# name -> (description, loader)
SEGS = {
    "tuned": ("tuned t0.70, merge 20k (whole volume, headline)",
              lambda: seg_on_gt_grid(OUT / "final.zarr/segmentation_t0.70_ms20000/s0")),
    "armB": ("arm B graph-MWS, merge 20k (whole volume)",
             lambda: seg_on_gt_grid(OUT / "final_graphmws.zarr/segmentation/s0")),
    "final_mws": ("mutex watershed, mia-evals priorities, delete <20k (whole volume)",
                  lambda: seg_on_gt_grid(OUT / "final_mws.zarr/segmentation/s0")),
    "fast10": ("fast single-GPU pipeline, final_mws recipe, native voxel size rounded to 25 x 10 x 10 at step 1",
               lambda: seg_on_gt_grid(OUT / "fast10.zarr/segmentation/s0")),
    "fast10f": ("fast pipeline, Fourier resampling (liconn10f), no sigma (whole volume)",
                lambda: seg_on_gt_grid(OUT / "fast10f.zarr/segmentation/s0")),
    "stitch10f": ("default (voxel seam stitching, 512^3), Fourier-resampled raw (liconn10f)",
                  lambda: seg_on_gt_grid(OUT / "stitch10f.zarr/segmentation/s0")),
    "exact_mws": ("EXACT mutex watershed (mia-evals mws_stream), no blocks, sub-volume z22-865 y300-1000 x330-1000, "
                  "Fourier affinities, delete <20k", lambda: seg_on_gt_grid(OUT / "exact_mws_crop.zarr/segmentation/s0")),
    "d1_lsd": ("design 1: MALA/LSD blockwise (funkelab/lsd + waterz), as published (no size filter), tune-picked",
               lambda: seg_on_gt_grid(DES / "d1_lsd/segmentation.zarr/segmentation/s0")),
    "d1_lsd_del20k": ("design 1 + delete <20k", lambda: _whole_delete(DES / "d1_lsd/segmentation.zarr/segmentation/s0", 20000)),
    "d2_abiss": ("design 2: abiss (seuron defaults: ws 0.99/0.01/200, agg 0.25)",
                 lambda: seg_on_gt_grid(DES / "d2_abiss/segmentation.zarr/segmentation/s0")),
    "d2_abiss_del20k": ("design 2 + delete <20k", lambda: _whole_delete(DES / "d2_abiss/segmentation.zarr/segmentation/s0", 20000)),
    "d1_lsd_filt": ("design 1 with lsd's fragment filter (filter_fragments 0.5), tune-picked, no size filter",
                    lambda: seg_on_gt_grid(DES / "d1_lsd_filt/segmentation.zarr/segmentation/s0")),
    "d1_lsd_filt_del20k": ("design 1 with fragment filter + delete <20k",
                           lambda: _whole_delete(DES / "d1_lsd_filt/segmentation.zarr/segmentation/s0", 20000)),
    "d2_abiss_dec": ("design 2 on decoded affinities sigmoid(logit) (seuron defaults unchanged)",
                     lambda: seg_on_gt_grid(DES / "d2_abiss_decoded/segmentation.zarr/segmentation/s0")),
    "d2_abiss_dec_del20k": ("design 2 on decoded affinities + delete <20k",
                            lambda: _whole_delete(DES / "d2_abiss_decoded/segmentation.zarr/segmentation/s0", 20000)),
    "d2_abiss_tuned": ("abiss on decoded affs, thresholds picked on the tune half (abiss_grid), no size filter",
                       lambda: seg_on_gt_grid(DES / "d2_abiss_tuned/segmentation.zarr/segmentation/s0")),
    "d2_abiss_tuned_del20k": ("abiss tuned + delete <20k",
                              lambda: _whole_delete(DES / "d2_abiss_tuned/segmentation.zarr/segmentation/s0", 20000)),
    "d1_lsd_tuned": ("LSD with the fragment-filter cutoff picked on the tune half, no size filter",
                     lambda: seg_on_gt_grid(DES / "d1_lsd_tuned/segmentation.zarr/segmentation/s0")),
    "d1_lsd_tuned_del20k": ("LSD tuned + delete <20k",
                            lambda: _whole_delete(DES / "d1_lsd_tuned/segmentation.zarr/segmentation/s0", 20000)),
    "d3_consensus": ("the default: FFN split consensus of two block layouts, min size 20k (pipeline/03_postprocess.py)",
                     lambda: seg_on_gt_grid(OUT / "consensus10f.zarr/segmentation/s0")),
    # fair-block comparison: every blockwise method on 128^3 blocks (studies/postprocessing/fair_blocks.sh)
    "stitch10f_b128": ("mia-evals blockwise MWS (Volara port), 128^3 blocks, delete <20k",
                       lambda: seg_on_gt_grid(OUT / "stitch10f_b128.zarr/segmentation/s0")),
    "d1_lsd_b128": ("LSD as published, 128^3 write blocks (context 31), tune-picked, no size filter",
                    lambda: seg_on_gt_grid(DES / "d1_lsd_b128/segmentation.zarr/segmentation/s0")),
    "d1_lsd_b128_del20k": ("LSD 128^3 + delete <20k",
                           lambda: _whole_delete(DES / "d1_lsd_b128/segmentation.zarr/segmentation/s0", 20000)),
    "d1_lsd_tuned_b128": ("LSD tuned (filter 0.3, threshold re-picked on filled tune VOI), 128^3 write blocks",
                          lambda: seg_on_gt_grid(DES / "d1_lsd_filt0.3_b128/segmentation.zarr/segmentation/s0")),
    "d1_lsd_tuned_b128_del20k": ("LSD tuned 128^3 + delete <20k",
                                 lambda: _whole_delete(DES / "d1_lsd_filt0.3_b128/segmentation.zarr/segmentation/s0", 20000)),
    "d2_abiss_b128": ("abiss as published (stored affinities, seuron defaults), 128^3 chunks",
                      lambda: seg_on_gt_grid(DES / "abiss_grid/b128_raw_default/segmentation.zarr/segmentation/s0")),
    "d2_abiss_b128_del20k": ("abiss 128^3 + delete <20k",
                             lambda: _whole_delete(DES / "abiss_grid/b128_raw_default/segmentation.zarr/segmentation/s0", 20000)),
    "d2_abiss_tuned_b128": ("abiss tuned (decoded, WS_HIGH off, WS_LOW 0.01, agg 0.5), 128^3 chunks",
                            lambda: seg_on_gt_grid(DES / "abiss_grid/b128_h1.01_l0.01_a0.5/segmentation.zarr/segmentation/s0")),
    "d2_abiss_tuned_b128_del20k": ("abiss tuned 128^3 + delete <20k",
                                   lambda: _whole_delete(DES / "abiss_grid/b128_h1.01_l0.01_a0.5/segmentation.zarr/segmentation/s0", 20000)),
    "d4_multicut_b128": ("elf multicut, watershed + decomposition blocks 128^3 (halo 32), no size filter",
                         lambda: seg_on_gt_grid(DES / "d4_multicut_b128/segmentation.zarr/segmentation/s0")),
    "d4_multicut_b128_del20k": ("elf multicut 128^3 + delete <20k",
                                lambda: _whole_delete(DES / "d4_multicut_b128/segmentation.zarr/segmentation/s0", 20000)),
    "d4_multicut": ("design 4: elf multicut, domain decomposition, as published (no size filter)",
                    lambda: seg_on_gt_grid(DES / "d4_multicut/segmentation.zarr/segmentation/s0")),
    "d4_multicut_del20k": ("design 4 + delete <20k", lambda: _whole_delete(DES / "d4_multicut/segmentation.zarr/segmentation/s0", 20000)),
    "defaults": ("GT-free defaults t0.50, merge 20k (crop)",
                 lambda: _crop(SW / "bs-0.5_bl-0.5.zarr", SW / "bs-0.5_bl-0.5_lut_t0.50.npz",
                               SW / "bs-0.5_bl-0.5_graph.db", 20000)),
    # perturbed re-runs used by the self-consistency test
    "tuned_crop": ("tuned t0.70, merge 20k (crop, centre-only affs)",
                   lambda: _crop(SW / "bs-0.5_bl-0.5.zarr", SW / "bs-0.5_bl-0.5_lut_t0.70.npz",
                                 SW / "bs-0.5_bl-0.5_graph.db", 20000)),
    "tuned_crop_blend": ("tuned t0.70, merge 20k (crop, blended affs)",
                         lambda: _crop_array(BT / "tuned.zarr/segmentation_t0.70_ms20000/s0")),
    "armB_crop": ("arm B, merge 20k (crop, centre-only affs)",
                  lambda: _crop(MA / "B.zarr", MA / "B_lut_mws.npz", MA / "B_graph.db", 20000)),
    "armB_crop_blend": ("arm B, merge 20k (crop, blended affs)",
                        lambda: _crop_array(BT / "armB.zarr/segmentation/s0")),
}


def _fair_block_rows(b: int) -> dict:
    """Rows of the 256^3 / 512^3 fair-block rounds (studies/postprocessing/fair_blocks_round.sh); rows that exist at that size
    elsewhere (stitch10f = 512^3, d4_multicut = 256^3) are not repeated."""
    seg = lambda p: (lambda: seg_on_gt_grid(p))
    dele = lambda p: (lambda: _whole_delete(p, 20000))
    S = "segmentation.zarr/segmentation/s0"
    rows = {
        f"fast10f_b{b}": (f"ours, one layout, {b}^3 fragment blocks", seg(OUT / f"consensus10f_b{b}_work/grid0.zarr/segmentation/s0")),
        f"d3_consensus_b{b}": (f"ours, consensus of two layouts shifted by {b // 2}, {b}^3 blocks",
                               seg(OUT / f"consensus10f_b{b}.zarr/segmentation/s0")),
        f"d1_lsd_b{b}": (f"LSD as published, {b}^3 write blocks", seg(DES / f"d1_lsd_b{b}" / S)),
        f"d1_lsd_b{b}_del20k": (f"LSD {b}^3 + delete <20k", dele(DES / f"d1_lsd_b{b}" / S)),
        f"d1_lsd_tuned_b{b}": (f"LSD tuned (filter 0.3), {b}^3 write blocks", seg(DES / f"d1_lsd_filt0.3_b{b}" / S)),
        f"d1_lsd_tuned_b{b}_del20k": (f"LSD tuned {b}^3 + delete <20k", dele(DES / f"d1_lsd_filt0.3_b{b}" / S)),
        f"d2_abiss_b{b}": (f"abiss as published, {b}^3 chunks", seg(DES / f"abiss_grid/b{b}_raw_default" / S)),
        f"d2_abiss_b{b}_del20k": (f"abiss {b}^3 + delete <20k", dele(DES / f"abiss_grid/b{b}_raw_default" / S)),
        f"d2_abiss_tuned_b{b}": (f"abiss tuned, {b}^3 chunks", seg(DES / f"abiss_grid/b{b}_h1.01_l0.01_a0.5" / S)),
        f"d2_abiss_tuned_b{b}_del20k": (f"abiss tuned {b}^3 + delete <20k", dele(DES / f"abiss_grid/b{b}_h1.01_l0.01_a0.5" / S)),
    }
    if b != 512:
        rows[f"stitch10f_b{b}"] = (f"mia-evals blockwise MWS, {b}^3 blocks, delete <20k",
                                   seg(OUT / f"stitch10f_b{b}.zarr/segmentation/s0"))
    if b != 256:
        rows[f"d4_multicut_b{b}"] = (f"elf multicut, {b}^3 blocks", seg(DES / f"d4_multicut_b{b}" / S))
        rows[f"d4_multicut_b{b}_del20k"] = (f"elf multicut {b}^3 + delete <20k", dele(DES / f"d4_multicut_b{b}" / S))
    return rows


for _b in (256, 512):
    SEGS.update(_fair_block_rows(_b))

# size-rule test (studies/postprocessing/size_rule_merge.py): merge small segments into the strongest neighbour vs delete them;
# voxel steps on the GT box + 64 margin, layout decisions from the whole-volume graphs
_M = OUT / "consensus10f_merge.zarr"
SEGS.update({
    "size_delete": ("default (delete < 20k), rebuilt on the crop: control", lambda: seg_on_gt_grid(_M / "delete/s0")),
    "size_layout0_delete": ("one layout, delete < 20k (whole volume)",
                            lambda: seg_on_gt_grid(OUT / "consensus10f_work/grid0.zarr/segmentation/s0")),
    "size_layout0_merge": ("one layout, merge < 20k into strongest neighbour", lambda: seg_on_gt_grid(_M / "layout0_merge/s0")),
    "size_merge_layouts": ("merge < 20k in each layout, FFN consensus min 20k", lambda: seg_on_gt_grid(_M / "merge_layouts/s0")),
    "size_merge_all": ("merge < 20k in each layout and after the consensus", lambda: seg_on_gt_grid(_M / "merge_all/s0")),
})
# naive blockwise baseline: per-block mutex watershed, nothing joined across faces (studies/postprocessing/naive_blockwise.py)
SEGS.update({
    "naive_b128": ("naive blockwise: ExtractFrags 128^3 fragments, nothing joined, delete < 20k",
                   lambda: seg_on_gt_grid(OUT / "naive_blockwise.zarr/b128/s0")),
    "naive_b512": ("naive blockwise: mia-evals per-block MWS 512^3 before stitching, delete < 20k",
                   lambda: seg_on_gt_grid(OUT / "naive_blockwise.zarr/b512/s0")),
})
# consensus variants that follow the more central layout (studies/postprocessing/centre_consensus.py; crops of the GT box)
SEGS.update({f"centre_{_k}": (f"consensus variant {_k} (centre_consensus.py)",
                              (lambda _k=_k: seg_on_gt_grid(OUT / f"centre_consensus.zarr/{_k}/s0")))
             for _k in ("control", "all", "small")})
# inference tiling test: the default pipeline on affinities predicted with the tile grid shifted by (32, 64, 64)
SEGS["tiling_shift"] = ("default pipeline on shifted-tiling affinities (tiling_test.py)",
                        lambda: seg_on_gt_grid(OUT / "tiling_test/consensus_shift.zarr/segmentation/s0"))
SEGS["tiling_shift_layout0"] = ("one layout (grid at the origin) on shifted-tiling affinities (tiling_test.py)",
                                lambda: seg_on_gt_grid(OUT / "tiling_test/consensus_shift_work/grid0.zarr/segmentation/s0"))
# final nearest-label fill of the default, reach d voxels (studies/postprocessing/fill_sweep.py; d0 = no cap)
SEGS.update({f"fill_d{_d}": (f"default + nearest-label fill, reach {_d or 'no cap'} voxels",
                             (lambda _d=_d: seg_on_gt_grid(OUT / f"consensus10f_fill.zarr/d{_d}/s0")))
             for _d in (2, 5, 10, 20, 0)})


def load(name: str) -> np.ndarray:
    return np.asarray(SEGS[name][1]())
