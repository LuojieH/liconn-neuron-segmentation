#!/usr/bin/env bash
# Additions to the provided environment, and extra environments for the comparison studies.
# The pipeline steps 1-3 and 5 need nothing beyond environment.yml; step 4's skeleton columns and the screenshots
# need setup/requirements-extra.txt and funlib.evaluate (installed into liconn-seg below).
# Run from the repository root after `conda env create -f environment.yml` and `bash setup/download.sh`.
#
#   liconn-seg  + setup/requirements-extra.txt + funlib.evaluate (skeleton metrics, screenshots)
#   mia-repl    clone of liconn-seg + miao-io 0.6.0 + mia-evals: mia-evals' scorer needs miao-io >= 0.5, while
#               mia-train 0fe3872 (prediction) pins miao-io 0.4.x and stays in liconn-seg. Also waterz / lsd (design 1)
#               and FFN's consensus helper (design 3).
#   mc-repl     elf / nifty multicut (design 4), conda-forge.
#   abiss-repl  abiss scripts' Python side: cloud-volume, chunk-iterator, GNU parallel (design 2). abiss itself is
#               built from source with -DEXTRACT_SIZE=ON, as in its Dockerfile.
#
# Options (environment variables): MAIN_ENV, the main environment's name (default liconn-seg, the name in
# environment.yml); COMPARISONS=0 to stop after the main environment.
#   e.g. conda env create -f environment.yml -n liconn-sandbox && MAIN_ENV=liconn-sandbox COMPARISONS=0 bash setup/setup_envs.sh
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
MAIN_ENV=${MAIN_ENV:-liconn-seg}

conda activate "$MAIN_ENV"
export PYTHONNOUSERSITE=1  # keep packages in ~/.local out of the environment
pip install -r setup/requirements-extra.txt
pip install cython scipy
pip install --no-build-isolation "git+https://github.com/funkelab/funlib.evaluate.git"
conda deactivate
[ "${COMPARISONS:-1}" = 0 ] && exit 0

conda create -y -n mia-repl --clone "$MAIN_ENV"
conda activate mia-repl
pip install "miao-io==0.6.0" "waterz==0.10.1" "mahotas==1.4.19"
pip install --no-deps -e third_party/mia-evals
pip install --no-deps --no-build-isolation -e third_party/lsd
conda deactivate

conda create -y -n mc-repl -c conda-forge python=3.13 nifty=1.2.4 python-elf=0.9.3 zarr scikit-image vigra

conda create -y -n abiss-repl -c conda-forge python=3.12 parallel numpy zstd redis-py fastremap
conda activate abiss-repl
pip install cloud-volume cloud-files "zarr>=3" "git+https://github.com/seung-lab/chunk_iterator#egg=chunk-iterator"
conda deactivate

# abiss binaries (needs cmake, a C++20 compiler, Boost iostreams/system, TBB, OpenMP)
mkdir -p third_party/abiss/build
(cd third_party/abiss/build && cmake .. -DCMAKE_BUILD_TYPE=Release -DEXTRACT_SIZE=ON && make -j16)
