"""Bootstrap 95 % intervals for the GT-free quality signals (RESULTS.md section 5, "Evaluations without ground truth").

The GT box holds ~400 objects and only 60 merges, so a gap of a few AUROC points can be noise. This script reads the
per-object (and per-cube) values the three QC studies save and resamples them with replacement (2000 draws, seed 0):
  outputs/qc/gt_free_proxies_objects.npz   (studies/metrics/gt_free_proxies.py)    dangling ends, affinity violations
  outputs/qc/structural_priors_objects.npz (studies/metrics/structural_priors.py)  crossings, loops
  outputs/qc/self_consistency_objects.npz  (studies/metrics/qc_self_consistency.py) disagreement between the layouts
For every signal: its AUROC, the object-size baseline's AUROC, and the paired difference (signal - size), each with a
percentile interval. Two stricter tests of "adds beyond size" for the merge flags: the size-matched AUROC (pairs within
one size quintile only, as structural_priors.py) minus size's own size-matched AUROC, and a cross-validated logistic
model, log size alone vs log size + the flags (10-fold out-of-fold scores, the difference bootstrapped).
Per 400 nm cube: Spearman correlation of disagreement with the cube's error VOI vs the object-count baseline. Cubes
touch each other, so their errors are spatially correlated and the cube intervals are optimistic.

Outputs: outputs/qc/bootstrap_ci.json and a table.
Usage (after the three studies): python studies/metrics/qc_bootstrap.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "studies/metrics"))
from liconn_seg.common import rel  # noqa: E402
from structural_priors import auroc_size_matched  # noqa: E402

QC = ROOT / "outputs/qc"
B, SEED, FOLDS = 2000, 0, 10


def auroc(score, label):
    label = np.asarray(label, bool)
    pos, neg = label.sum(), (~label).sum()
    if not pos or not neg:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def boot(stat, n, rng):
    """Point estimate on all n items and the 2.5 / 97.5 percentiles of `stat` over bootstrap resamples."""
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
    return [float(stat(np.arange(n))), *np.nanpercentile(vals, [2.5, 97.5]).tolist()]


def logistic_oof(X, y, rng):
    """10-fold out-of-fold scores of an L2-regularised logistic regression (features standardised per fold)."""
    out = np.zeros(len(y))
    folds = rng.permutation(len(y)) % FOLDS
    for f in range(FOLDS):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xt, Xe = (X[tr] - mu) / sd, (X[te] - mu) / sd
        A = np.c_[np.ones(len(Xt)), Xt]

        def nll(w):
            z = A @ w
            return np.sum(np.logaddexp(0, z) - y[tr] * z) + 0.5 * np.sum(w[1:] ** 2)

        w = minimize(nll, np.zeros(A.shape[1]), method="L-BFGS-B").x
        out[te] = np.c_[np.ones(len(Xe)), Xe] @ w
    return out


def signal_rows(rows, name, score, label, size_score, rng, size_matched_size=None):
    n = len(label)
    r = {"auroc": boot(lambda i: auroc(score[i], label[i]), n, rng),
         "size_auroc": boot(lambda i: auroc(size_score[i], label[i]), n, rng),
         "minus_size": boot(lambda i: auroc(score[i], label[i]) - auroc(size_score[i], label[i]), n, rng)}
    if size_matched_size is not None:
        s = size_matched_size
        r["size_matched"] = boot(lambda i: auroc_size_matched(score[i], label[i], s[i]), n, rng)
        r["size_matched_minus_size"] = boot(lambda i: auroc_size_matched(score[i], label[i], s[i])
                                            - auroc_size_matched(s[i], label[i], s[i]), n, rng)
    rows[name] = r


def main():
    rng = np.random.default_rng(SEED)
    res = {"protocol": __doc__.split("Outputs")[0].strip(), "draws": B, "seed": SEED, "objects": {}, "cubes": {}}

    g = np.load(QC / "gt_free_proxies_objects.npz")
    res["n_gt_free"] = {"objects": int(len(g["objects"])), "merged": int(g["merged"].sum()),
                        "split_pieces": int(g["split"].sum())}
    signal_rows(res["objects"], "dangling_ends_per_um (splits)", g["interior_ends_per_um"], g["split"], -g["size"], rng)
    signal_rows(res["objects"], "violation_hotspot_400nm (merges)", g["violation_hotspot"], g["merged"], g["size"], rng)

    s = np.load(QC / "structural_priors_objects.npz")
    y, size = s["merged"], s["size"]
    for k in ("x_pairs", "loops"):
        signal_rows(res["objects"], f"{k} (merges)", s[k], y, size, rng, size_matched_size=size)
    # does a model with the flags beat a model with size alone? (out-of-fold scores, then bootstrap the difference)
    ls = np.log(size)[:, None]
    base = logistic_oof(ls, y.astype(float), np.random.default_rng(SEED))
    full = logistic_oof(np.c_[ls, np.log1p(s["x_pairs"]), np.log1p(s["loops"])], y.astype(float),
                        np.random.default_rng(SEED))
    n = len(y)
    res["objects"]["logistic: size + crossings + loops vs size (merges)"] = {
        "size_only": boot(lambda i: auroc(base[i], y[i]), n, rng),
        "with_flags": boot(lambda i: auroc(full[i], y[i]), n, rng),
        "difference": boot(lambda i: auroc(full[i], y[i]) - auroc(base[i], y[i]), n, rng)}

    c = np.load(QC / "self_consistency_objects.npz")
    signal_rows(res["objects"], "layout_disagreement (any error)", c["instability"], c["error"], -c["size"], rng)
    d, e, nobj = c["cube_disagreement"], c["cube_error_voi"], c["cube_n_objects"]
    sp = lambda x, i: spearmanr(x[i], e[i]).statistic  # noqa: E731
    res["cubes"]["layout_disagreement"] = {
        "cubes": int(len(d)), "spearman": boot(lambda i: sp(d, i), len(d), rng),
        "n_objects_spearman": boot(lambda i: sp(nobj, i), len(d), rng),
        "minus_n_objects": boot(lambda i: sp(d, i) - sp(nobj, i), len(d), rng)}

    (QC / "bootstrap_ci.json").write_text(json.dumps(res, indent=1))
    fmt = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"  # noqa: E731
    for name, r in {**res["objects"], **res["cubes"]}.items():
        print(name)
        for k, v in r.items():
            if isinstance(v, list):
                print(f"  {k:26s} {fmt(v)}")
    print("wrote", rel(QC / "bootstrap_ci.json"))


if __name__ == "__main__":
    main()
