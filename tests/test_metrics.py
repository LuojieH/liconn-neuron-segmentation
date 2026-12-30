"""Audit of the provided metrics.py against brute-force reference implementations and edge cases.

Run: python -m pytest tests/test_metrics.py -q
Tests named test_behaviour_* document behaviour that is correct code-wise but matters for interpretation.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as M  # noqa: E402


# ---------------------------------------------------------------- brute-force references ----------------
def ref_table(gt, pred):
    keep = gt != 0
    g, p = gt[keep].ravel(), pred[keep].ravel()
    gi, pi = np.unique(g), np.unique(p)
    n = np.array([[np.sum((g == a) & (p == b)) for b in pi] for a in gi], dtype=np.float64)
    return n, gi, pi


def ref_voi(gt, pred):
    n, _, _ = ref_table(gt, pred)
    N = n.sum()
    pij = n / N
    a, b = pij.sum(1), pij.sum(0)
    nz = pij > 0
    H_gt_given_pred = -np.sum(pij[nz] * np.log2(pij[nz] / np.broadcast_to(b, pij.shape)[nz]))
    H_pred_given_gt = -np.sum(pij[nz] * np.log2(pij[nz] / np.broadcast_to(a[:, None], pij.shape)[nz]))
    return H_pred_given_gt, H_gt_given_pred  # split, merge


def ref_ari(gt, pred):
    n, _, _ = ref_table(gt, pred)
    c2 = lambda x: x * (x - 1) / 2
    N = n.sum()
    sij, sa, sb = c2(n).sum(), c2(n.sum(1)).sum(), c2(n.sum(0)).sum()
    exp = sa * sb / c2(N)
    return (sij - exp) / (0.5 * (sa + sb) - exp)


def ref_arand(gt, pred):
    n, _, _ = ref_table(gt, pred)
    s = (n ** 2).sum()
    prec, rec = s / (n.sum(0) ** 2).sum(), s / (n.sum(1) ** 2).sum()
    return 1 - 2 * prec * rec / (prec + rec)


def ref_pq(gt, pred, thr=0.5):
    """Standard PQ over the GT-labelled region (same restriction as metrics.py), pred 0 = no object."""
    n, gi, pi = ref_table(gt, pred)
    st, sp = n.sum(1), n.sum(0)
    ious = []
    mt, mp = set(), set()
    for i, a in enumerate(gi):
        for j, b in enumerate(pi):
            if b == 0 or n[i, j] == 0:
                continue
            iou = n[i, j] / (st[i] + sp[j] - n[i, j])
            if iou > thr:
                ious.append(iou)
                mt.add(a)
                mp.add(b)
    tp = len(ious)
    fn = len(gi) - len(mt)
    fp = len([b for b in pi if b != 0]) - len(mp)
    return (np.mean(ious) if ious else 0) * tp / (tp + 0.5 * fp + 0.5 * fn)


# ---------------------------------------------------------------- random comparisons -------------------
@pytest.mark.parametrize("seed", range(20))
def test_matches_reference_on_random_volumes(seed):
    rng = np.random.default_rng(seed)
    shape = (6, 7, 8)
    gt = rng.integers(0, 5, shape)
    pred = np.where(rng.random(shape) < 0.7, gt * 3 + 1, rng.integers(0, 8, shape))  # correlated
    s = M.score_segmentation(gt, pred)
    split, merge = ref_voi(gt, pred)
    assert s["voi_over"] == pytest.approx(split, abs=1e-9)
    assert s["voi_under"] == pytest.approx(merge, abs=1e-9)
    assert s["ari"] == pytest.approx(ref_ari(gt, pred), abs=1e-9)
    assert s["arand"] == pytest.approx(ref_arand(gt, pred), abs=1e-9)
    assert s["pq"] == pytest.approx(ref_pq(gt, pred), abs=1e-9)


def test_perfect_and_relabelled():
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 6, (10, 10, 10))
    perm = np.array([0, 17, 3, 99, 2**40, 5])  # arbitrary ids incl. a huge one
    for pred in (gt, perm[gt].astype(np.uint64)):
        s = M.score_segmentation(gt, pred)
        assert s["voi_total"] == pytest.approx(0, abs=1e-12)
        assert s["arand"] == pytest.approx(0, abs=1e-12)
        assert s["ari"] == pytest.approx(1)
        assert s["pq"] == pytest.approx(1)


def test_pure_split_and_pure_merge_go_to_the_right_side():
    gt = np.zeros((1, 2, 8), int)
    gt[0, 0], gt[0, 1] = 1, 2
    split = gt.copy()
    split[0, 0, 4:] = 3  # object 1 cut in half
    s = M.score_segmentation(gt, split)
    assert s["voi_over"] > 0 and s["voi_under"] == pytest.approx(0)
    merge = np.ones_like(gt)  # 1 and 2 merged
    s = M.score_segmentation(gt, merge)
    assert s["voi_under"] > 0 and s["voi_over"] == pytest.approx(0)


# ---------------------------------------------------------------- behaviour that matters ---------------
def test_behaviour_gt_background_is_ignored_by_every_metric():
    """Anything predicted on GT==0 voxels is invisible: bleeding into, or merging across, background is free."""
    gt = np.zeros((1, 1, 9), int)
    gt[0, 0, :4], gt[0, 0, 5:] = 1, 2  # voxel 4 is background between the two objects
    good = gt.copy()
    leaky = gt.copy()
    leaky[0, 0, 4] = 1  # object 1 grows into background
    assert M.score_segmentation(gt, good) == M.score_segmentation(gt, leaky)


def test_behaviour_pred_zero_is_one_big_segment_for_voi_and_rand_but_no_object_for_pq():
    """If small segments are removed by setting them to 0, VOI/ARAND see all those voxels as ONE merged
    object (merge penalty), while PQ treats them as unmatched area. Same voxels, two different penalties."""
    gt = np.array([[[1, 1, 1, 1, 2, 2, 2, 2]]])
    pred_zero = np.array([[[1, 1, 1, 0, 2, 2, 2, 0]]])  # one voxel of each object "removed" -> 0
    pred_fresh = np.array([[[1, 1, 1, 7, 2, 2, 2, 8]]])  # same voxels as separate fragments
    a, b = M.score_segmentation(gt, pred_zero), M.score_segmentation(gt, pred_fresh)
    assert a["voi_under"] > 0 and b["voi_under"] == pytest.approx(0)
    assert a["pq_fp"] == 0 and b["pq_fp"] == 2


def test_behaviour_pq_sizes_are_measured_inside_gt_foreground_only():
    """A predicted object that is mostly in GT background still matches if its foreground part does:
    its IoU uses only the voxels on labelled GT."""
    gt = np.zeros((1, 1, 20), int)
    gt[0, 0, :4] = 1
    pred = np.full_like(gt, 5)  # one object covering 4 fg + 16 bg voxels: true IoU 0.2
    s = M.score_segmentation(gt, pred)
    assert s["pq"] == pytest.approx(1.0)  # metrics.py reports a perfect match


def test_behaviour_every_gt_object_counts_equally_in_pq():
    """A 1-voxel GT object counts as much as a 9-M-voxel neuron."""
    gt = np.ones((1, 10, 10), int)
    gt[0, 0, 0] = 2  # tiny object
    pred = np.ones_like(gt)  # perfect for the big one, tiny one merged
    s = M.score_segmentation(gt, pred)
    assert s["pq_fn"] == 1 and s["rq"] == pytest.approx(1 / 1.5)
    assert s["voi_total"] < 0.1  # VOI barely notices


def test_behaviour_pq_threshold_below_half_double_counts():
    """iou_threshold in (0, 0.5] is accepted but matching is no longer one-to-one."""
    gt = np.array([[[1, 1, 1, 1, 1, 1]]])
    pred = np.array([[[1, 1, 1, 2, 2, 2]]])
    s = M.score_segmentation(gt, pred, pq_iou=0.4)
    assert s["pq_tp"] == 2 and s["gt_objects"] == 1  # 2 true positives for 1 GT object


def test_behaviour_voi_is_in_bits():
    gt = np.array([[[1, 1, 2, 2]]])
    pred = np.ones_like(gt)
    assert M.score_segmentation(gt, pred)["voi_under"] == pytest.approx(1.0)  # 1 bit, not ln 2
    assert M.bits_to_nats(1.0) == pytest.approx(math.log(2))


@pytest.mark.parametrize("seed", range(5))
def test_sparse_table_path_matches_dense(seed, monkeypatch):
    """The large-table branch (np.unique instead of bincount) gives identical scores."""
    rng = np.random.default_rng(seed)
    gt = rng.integers(0, 30, (12, 12, 12))
    pred = rng.integers(0, 400, (12, 12, 12))
    dense = M.score_segmentation(gt, pred)
    monkeypatch.setattr(M, "DENSE_TABLE_LIMIT", 1)
    sparse = M.score_segmentation(gt, pred)
    for k in dense:
        assert sparse[k] == pytest.approx(dense[k], abs=1e-12), k


def test_dtypes_used_by_the_pipeline():
    """uint32 GT with uint64 predictions (Volara/mwatershed output), including ids >= 2**63."""
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 5, (8, 8, 8)).astype(np.uint32)
    ids = np.array([0, 2**63 + 5, 2**64 - 1, 7, 2**40], dtype=np.uint64)
    s = M.score_segmentation(gt, ids[gt])
    assert s["voi_total"] == pytest.approx(0, abs=1e-12) and s["pq"] == pytest.approx(1)


def test_scoring_wrapper_guards():
    from liconn_seg.evaluate import score
    gt = np.array([[[1, 1, 2, 2]]])
    assert score(gt, gt)["pq"] == pytest.approx(1)
    with pytest.raises(ValueError):
        score(gt, gt, pq_iou=0.4)
    with pytest.raises(ValueError):
        score(gt, gt[..., :3])
