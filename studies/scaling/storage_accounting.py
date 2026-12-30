"""Storage accounting of one pipeline run (the reproduction in outputs/): every layer and intermediate, what stays
and what is transient, file counts, and the scale-up to 1000 volumes of 27 Gvox (RESULTS.md section 5, "Scaling",
storage).

Classes: input copies (native raw / GT, 8 nm raw), affinities, final outputs (segmentation, scores, provenance),
intermediates of the two layouts (fragments, single-layout segmentations, edge tables, region-graph database,
lookup tables), logs. The shifted copy of the affinities that layout 2 reads is deleted during the run; it is added
to the peak as one more affinity volume. Scaled per voxel of the 8 nm volume (865 x 1330 x 1330 = 1.53 Gvox).
Outputs: outputs/scaling/storage_accounting.json and a table.
Usage (after the pipeline): python studies/scaling/storage_accounting.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
VOX = 865 * 1330 * 1330
SCALE_VOX, N_VOLUMES = 27e9, 1000


def size(p: Path) -> tuple[int, int]:
    if p.is_file():
        return p.stat().st_size, 1
    b = n = 0
    for d, _, fs in os.walk(p):
        for f in fs:
            b += os.path.getsize(os.path.join(d, f))
            n += 1
    return b, n


def main():
    C, W = OUT / "liconn10f.zarr", OUT / "consensus10f_work"
    items = [  # (class, name, paths)
        ("input copy", "native raw + GT (25 x 10 x 10 nm)", [C / "native"]),
        ("input copy", "raw at 8 nm (Fourier)", [C / "raw_8nm"]),
        ("input copy", "GT at 8 nm (viewing)", [C / "gt_8nm"]),
        ("affinities", "affinities (6 x uint8)", [C / "affs"]),
        ("final", "segmentation (uint64)", [OUT / "consensus10f.zarr"]),
        ("final", "scores, provenance, evaluation", [OUT / "consensus10f_final.json", OUT / "consensus10f_scores.json",
                                                    OUT / "evaluation", OUT / "liconn10f_predict_throughput.json"]),
        ("intermediate", "fragments + single-layout segmentations", [W / "grid0.zarr", W / "grid64.zarr"]),
        ("intermediate", "edge tables", [W / "grid0_edge_tables", W / "grid64_edge_tables"]),
        ("intermediate", "region-graph databases (SQLite)", [W / "grid0_graph.db", W / "grid64_graph.db"]),
        ("intermediate", "lookup tables", sorted(W.glob("*lut*.npz"))),
        ("logs", "Volara logs", sorted(OUT.glob("*_volara_logs")) + sorted(W.glob("*_volara_logs"))),
    ]
    rows, seen = [], set()
    for cls, name, paths in items:
        b = n = 0
        for p in paths:
            if p.exists():
                pb, pn = size(p)
                b, n = b + pb, n + pn
                seen.add(p.resolve())
        rows.append({"class": cls, "item": name, "bytes": b, "files": n, "bytes_per_voxel": b / VOX,
                     "per_27gvox_gb": b / VOX * SCALE_VOX / 1e9,
                     "for_1000_volumes_tb": b / VOX * SCALE_VOX * N_VOLUMES / 1e12})
    total_b, total_n = size(OUT)
    other = total_b - sum(r["bytes"] for r in rows)
    affs_b = rows[3]["bytes"]
    by = lambda c: sum(r["bytes"] for r in rows if r["class"] == c)
    peak = sum(r["bytes"] for r in rows) + affs_b  # + the shifted affinity copy layout 2 reads (deleted in the run)
    summary = {
        "volume_voxels_8nm": VOX, "outputs_total_bytes": total_b, "outputs_total_files": total_n,
        "unaccounted_bytes (other studies, caches)": other,
        "kept_after_run_bytes (final)": by("final"),
        "transient_bytes (affinities + intermediates + logs)": affs_b + by("intermediate") + by("logs"),
        "input_copies_bytes": by("input copy"),
        "peak_during_run_bytes (all items + shifted affinity copy)": peak,
        "scaled": {k: {"per_27gvox_gb": v / VOX * SCALE_VOX / 1e9, "for_1000_volumes_tb": v / VOX * SCALE_VOX * 1e3 / 1e12}
                   for k, v in (("final", by("final")), ("affinities", affs_b), ("intermediates", by("intermediate")),
                                ("input copies", by("input copy")), ("peak per volume", peak))},
        "chunk_files_per_volume_27gvox": {r["item"]: int(r["files"] / VOX * SCALE_VOX) for r in rows},
    }
    (OUT / "scaling").mkdir(parents=True, exist_ok=True)
    (OUT / "scaling/storage_accounting.json").write_text(json.dumps({"protocol": __doc__.split("Outputs")[0].strip(),
                                                                    "items": rows, "summary": summary}, indent=1))
    print(f"{'class':12s} | {'item':42s} | {'GB here':>8s} | {'files':>7s} | {'B/voxel':>7s} | "
          f"{'GB / 27 Gvox':>12s} | {'TB / 1000 vol':>13s}")
    for r in rows:
        print(f"{r['class']:12s} | {r['item']:42s} | {r['bytes'] / 1e9:8.2f} | {r['files']:7d} | "
              f"{r['bytes_per_voxel']:7.3f} | {r['per_27gvox_gb']:12.1f} | {r['for_1000_volumes_tb']:13.1f}")
    print(json.dumps(summary["scaled"], indent=1))
    print(f"peak during run {peak / 1e9:.1f} GB here; kept after run (final) {by('final') / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
