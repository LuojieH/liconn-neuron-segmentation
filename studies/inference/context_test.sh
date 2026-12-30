#!/usr/bin/env bash
# End-to-end test of the inference context: does discarding less of each 256^3 window change the segmentation?
# Context per side 0 (no overlap, 256^3 kept), 32 (192^3 kept) and 64 (128^3 kept, our default), all run on the
# same region (GT box + 256 nm margin, same block-grid origin), then the identical postprocessing (the final
# parameters) and scoring. Predictions run in parallel on GPUs 0-2.
# Usage: bash studies/inference/context_test.sh      Results: outputs/context_test/c*_seg_scores.json
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
OUT=outputs/context_test
ROI="176 2656 2656 5352 5328 5328"   # nm, = pipeline/03_postprocess.py GT_ROI_WITH_MARGIN
mkdir -p "$OUT"

gpu=0
for c in 0 32 64; do
  CUDA_VISIBLE_DEVICES=$gpu $PY -u pipeline/02_predict.py --container outputs/liconn10f.zarr --out "$OUT/c$c.zarr" --roi $ROI --context $c \
    > "$OUT/c${c}_predict.log" 2>&1 &
  gpu=$((gpu + 1))
done
wait

for c in 0 32 64; do
  OMP_NUM_THREADS=2 $PY -u pipeline/03_postprocess.py --method graph --affs "$OUT/c$c.zarr/affs/s0" --out "$OUT/c${c}_seg.zarr" \
    --gt-roi --bias-short -0.5 --bias-long -0.5 --thresholds 0.7 --min-size 20000 --expand-distance 9 \
    --num-workers 8 > "$OUT/c${c}_postprocess.log" 2>&1
  grep -E "t=0.70|FINAL" "$OUT/c${c}_postprocess.log" | sed "s/^/context $c: /"
done
