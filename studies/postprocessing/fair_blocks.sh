#!/bin/bash
# Fair-block comparison: every blockwise method on the same 128^3 block (our fragment block; LSD's own is 125^3).
# Each method keeps its own context / halo (ours 16, LSD 31, elf 32, mia-evals blockwise MWS none: it stitches faces);
# abiss is block-independent by design, so its 128^3 run also checks that claim. Parameters are otherwise unchanged:
# as-published rows keep their published settings (LSD re-picks its threshold on the tune half as before), tuned rows
# keep the thresholds picked at their original block size (abiss) or re-pick the threshold with the same filter (LSD).
# Outputs:
#   outputs/stitch10f_b128.zarr                         mia-evals blockwise MWS (Volara port), delete < 20k
#   outputs/designs/d1_lsd_b128, d1_lsd_filt0.3_b128    LSD as published / tuned
#   outputs/designs/abiss_grid/b128_raw_default         abiss as published (stored uint8 affinities, seuron defaults)
#   outputs/designs/abiss_grid/b128_h1.01_l0.01_a0.5    abiss tuned (decoded affinities)
#   outputs/designs/d4_multicut_b128                    elf multicut, watershed + decomposition blocks 128^3
# Usage: bash studies/postprocessing/fair_blocks.sh   (logs in outputs/designs/fair_blocks/)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
E=${CONDA_ENVS_DIR:-$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda)}")")/envs}  # conda envs folder
D=studies/comparative
L=outputs/designs/fair_blocks
mkdir -p $L

( $E/liconn-seg/bin/python studies/postprocessing/mws_stitch_run.py --block 128 --workers 16 --processes 8 \
      --out outputs/stitch10f_b128.zarr > $L/mia_blockwise.log 2>&1; echo "exit $?" >> $L/mia_blockwise.log ) &

( $E/mia-repl/bin/python $D/d1_lsd.py all --workers 16 --block 128 > $L/lsd.log 2>&1
  $E/mia-repl/bin/python $D/d1_lsd.py all --workers 16 --block 128 --filter-fragments 0.3 --pick filled \
      > $L/lsd_tuned.log 2>&1; echo "exit $?" >> $L/lsd_tuned.log ) &

( for spec in "b128_raw_default raw 0.99 0.01 0.25" "b128_h1.01_l0.01_a0.5 decoded 1.01 0.01 0.5"; do
    set -- $spec
    O=outputs/designs/abiss_grid/$1
    $E/abiss-repl/bin/python $D/d2_abiss.py variant --tag $1 --src $2 --high $3 --low $4 --agg $5 --chunk 128 \
        > $L/abiss_$1.log 2>&1
    bash $O/run.sh > $O/log.txt 2>&1
    $E/abiss-repl/bin/python $D/d2_abiss.py export --tag $1 >> $L/abiss_$1.log 2>&1
    rm -rf $O/scratch_liconn10f $O/tmp
    echo "exit $?" >> $L/abiss_$1.log
  done ) &

( $E/mc-repl/bin/python $D/d4_multicut.py --block 128 --halo 32 --threads 16 --ws-threads 12 \
      --out outputs/designs/d4_multicut_b128 > $L/multicut.log 2>&1; echo "exit $?" >> $L/multicut.log ) &

wait
echo "all done"
