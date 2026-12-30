#!/bin/bash
# Runs the rest of the fair-block comparison in memory-safe waves (fair_blocks_round.sh does the work).
# The first attempt ran every method of a round at once: elf multicut at 128^3 reached 205 GB, the kernel OOM killer
# took it and one LSD pool worker, and the LSD pool then waited forever on the lost block. Waves keep the peak far
# below the 251 GB of this machine; multicut and ours also run inside a memory cap (see fair_blocks_round.sh).
# Usage: bash studies/postprocessing/fair_blocks_queue.sh   (log: outputs/designs/fair_blocks/queue.log)
#        FROM=3 bash ... resumes at wave 3. Launch it detached (setsid nohup ... &) so it outlives the shell.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
R=studies/postprocessing/fair_blocks_round.sh
Q=outputs/designs/fair_blocks
mkdir -p $Q
( while true; do echo "$(date +%m-%d_%H:%M) $(free -g | awk '/Mem/{print "used", $3, "avail", $7}')"; sleep 60; done ) \
    > $Q/memory.log 2>&1 &
MON=$!
wave() { echo "$(date +%m-%d_%H:%M) wave $*"; }
from() { [ "${FROM:-1}" -le "$1" ]; }

wave "1: LSD 128 rerun + mia-evals blockwise, abiss 256"
from 1 && { ONLY=lsd bash $R 128 & ONLY="mia abiss" bash $R 256 & wait; }
wave "2: LSD 256";            from 2 && ONLY=lsd bash $R 256
wave "3: ours 256";           from 3 && ONLY=ours bash $R 256
wave "4: LSD, abiss 512";     from 4 && ONLY="lsd abiss" bash $R 512
wave "5: ours 512";           from 5 && ONLY=ours bash $R 512
wave "6: multicut 512";       from 6 && ONLY=mc bash $R 512
wave "7: multicut 128";       from 7 && ONLY=mc bash $R 128
wave "done"
kill $MON
