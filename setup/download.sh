#!/usr/bin/env bash
# Download the LICONN mouse-cortex volume, the pretrained affinity model, and the third-party code this repository
# uses, each at the commit it was run with. Run from the repository root inside the liconn-seg environment.
set -euo pipefail
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("ai-hhmi/mouse_cortex", repo_type="dataset", local_dir="data/mouse_cortex")
snapshot_download("ai-hhmi/lmd-vitl-p8-affinity-lvd", local_dir="models/lmd-vitl-p8-affinity-lvd")
PY

clone() {  # clone <dir> <url> <commit>
  if [ ! -d "third_party/$1" ]; then git clone "$2" "third_party/$1"; fi
  git -C "third_party/$1" fetch --quiet origin "$3" 2>/dev/null || true
  git -C "third_party/$1" checkout --quiet "$3"
}
clone mia-train    https://github.com/AI-HHMI/mia-train                0fe3872   # commit named on the model card
clone mia-evals    https://github.com/AI-HHMI/mia-evals                bba3598   # mutex watershed, blockwise, scorer
# reference post-processing designs (studies/comparative, setup/setup_envs.sh)
clone lsd          https://github.com/funkelab/lsd.git                 9f48ef9   # design 1: MALA / LSD
clone abiss        https://github.com/seung-lab/abiss.git              f0ba604   # design 2: distributed agglomeration
clone seuron       https://github.com/seung-lab/seuron.git             ca656c0   #   its scheduler (defaults, DAG order)
clone ffn          https://github.com/google/ffn.git                   e0e4846   # design 3: FFN split consensus
clone connectomics https://github.com/google-research/connectomics.git 3a593d4   #   FFN's labels helper
