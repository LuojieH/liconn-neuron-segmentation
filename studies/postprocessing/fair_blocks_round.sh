#!/bin/bash
# One round of the fair-block comparison: every blockwise method on the same cubic block B (128, 256 or 512 voxels).
# Each method keeps its own context / halo (ours 16, LSD 31, elf 32; mia-evals blockwise MWS stitches faces);
# abiss is block-independent by design, so its rows also check that claim. Everything else is unchanged: as-published
# rows keep their published settings (LSD re-picks its threshold on the tune half, as before), tuned rows keep the
# thresholds picked at their original block size (abiss) or re-pick the threshold with filter 0.3 (LSD).
# Rows that already exist at B are skipped: ours at 128 (fast10f, d3_consensus), mia-evals blockwise at 512
# (stitch10f), elf multicut at 256 (d4_multicut). B = 128 was first run with fair_blocks.sh (same commands).
# Outputs (B = block):
#   outputs/consensus10f_bB.zarr (+ _work/grid0.zarr = one layout)   ours, consensus of two layouts shifted by B/2
#   outputs/stitch10f_bB.zarr                                        mia-evals blockwise MWS (Volara port)
#   outputs/designs/d1_lsd_bB, d1_lsd_filt0.3_bB                     LSD as published / tuned
#   outputs/designs/abiss_grid/bB_raw_default, bB_h1.01_l0.01_a0.5   abiss as published / tuned
#   outputs/designs/d4_multicut_bB                                   elf multicut
# Usage: bash studies/postprocessing/fair_blocks_round.sh 256   (logs in outputs/designs/fair_blocks/bB/)
#        ONLY="lsd abiss" bash ...round.sh 512   runs only the named methods (mia lsd abiss mc ours), so a round can be
#        split into waves that fit in memory. elf multicut holds the whole volume in one process (205 GB peak seen at
#        B = 128, OOM-killed together with an LSD pool worker, which hung that pool), so mc and ours run inside a
#        systemd memory cap (MC_MEM, OURS_MEM): an overrun then kills only that method.
set -uo pipefail
B=${1:?block size}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
E=${CONDA_ENVS_DIR:-$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda)}")")/envs}  # conda envs folder
D=studies/comparative
L=outputs/designs/fair_blocks/b$B
mkdir -p $L
# workers: per-worker memory grows with B^3 (voxel mutex watershed ~ 300 B/voxel at B + context)
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
cap() { local m=$1; shift; systemd-run --user --scope -q -p MemoryMax=$m -p MemorySwapMax=0 -- "$@"; }
MC_MEM=${MC_MEM:-230G}; OURS_MEM=${OURS_MEM:-200G}
case $B in 128) W=16; WO=16; WL=16 ;; 256) W=16; WO=12; WL=12 ;; 512) W=4; WO=4; WL=6 ;; *) echo "B?"; exit 1 ;; esac

if [ $B -ne 512 ] && want mia; then
( $E/liconn-seg/bin/python studies/postprocessing/mws_stitch_run.py --block $B --workers $W --processes 8 \
      --out outputs/stitch10f_b$B.zarr > $L/mia_blockwise.log 2>&1; echo "exit $?" >> $L/mia_blockwise.log ) &
fi

if want lsd; then
( rm -rf outputs/designs/d1_lsd_b$B outputs/designs/d1_lsd_filt0.3_b$B
  $E/mia-repl/bin/python $D/d1_lsd.py all --workers $WL --block $B > $L/lsd.log 2>&1
  $E/mia-repl/bin/python $D/d1_lsd.py all --workers $WL --block $B --filter-fragments 0.3 --pick filled \
      > $L/lsd_tuned.log 2>&1; echo "exit $?" >> $L/lsd_tuned.log ) &
fi

if want abiss; then
( for spec in "b${B}_raw_default raw 0.99 0.01 0.25" "b${B}_h1.01_l0.01_a0.5 decoded 1.01 0.01 0.5"; do
    set -- $spec
    O=outputs/designs/abiss_grid/$1
    $E/abiss-repl/bin/python $D/d2_abiss.py variant --tag $1 --src $2 --high $3 --low $4 --agg $5 --chunk $B \
        > $L/abiss_$1.log 2>&1
    bash $O/run.sh > $O/log.txt 2>&1
    $E/abiss-repl/bin/python $D/d2_abiss.py export --tag $1 >> $L/abiss_$1.log 2>&1
    echo "exit $?" >> $L/abiss_$1.log
    rm -rf $O/scratch_liconn10f $O/tmp
  done ) &
fi

if [ $B -ne 256 ] && want mc; then
( cap $MC_MEM $E/mc-repl/bin/python $D/d4_multicut.py --block $B --halo 32 --threads 16 --ws-threads $([ $B -eq 512 ] && echo 6 || echo 12) \
      --out outputs/designs/d4_multicut_b$B > $L/multicut.log 2>&1; echo "exit $?" >> $L/multicut.log ) &
fi

# ours last at 512 (largest per-worker memory), in parallel otherwise
ours() {
  cap $OURS_MEM $E/liconn-seg/bin/python -c "
import sys; sys.path.insert(0, '.')
from pathlib import Path
from liconn_seg.postprocess.consensus import run_consensus
p, meta = run_consensus(Path('outputs/liconn10f.zarr/affs/s0'), Path('outputs/consensus10f_b$B.zarr'), workers=$WO, block=$B)
print('seconds', meta['seconds'])
" > $L/ours.log 2>&1; echo "exit $?" >> $L/ours.log
  rm -rf outputs/consensus10f_b${B}_work/grid*_edge_tables
}
if [ $B -eq 128 ] || ! want ours; then :; elif [ $B -eq 512 ]; then wait; ours; else ours & fi
wait
echo "round $B done"
