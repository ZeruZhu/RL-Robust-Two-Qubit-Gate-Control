#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:?Config required}
SCRIPT_DIR=${2:?Frozen source directory required}
RUNTIME=/gpfs/scratch/tonshen/conda-envs/walsh_rl_cuda121_py311
unset PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# The validated continuous SciPy adjoint is CPU based, including on A100 nodes.
export CUDA_VISIBLE_DEVICES=""
args=("$RUNTIME/bin/python" "$SCRIPT_DIR/crab_lbfgs.py" --config "$CONFIG")
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
  args+=(--shard-index "$SLURM_ARRAY_TASK_ID")
fi
exec "${args[@]}"
