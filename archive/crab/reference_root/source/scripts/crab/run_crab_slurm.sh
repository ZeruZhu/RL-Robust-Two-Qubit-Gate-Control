#!/usr/bin/env bash
#SBATCH --partition=long-40core-shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00

set -euo pipefail
CONFIG="${1:?usage: run_crab_slurm.sh CONFIG.yaml SNAPSHOT_CRAB_DIR}"
SCRIPT_DIR="${2:?the absolute snapshot crab directory is required}"
RUNTIME="/gpfs/scratch/tonshen/conda-envs/walsh_rl_cuda121_py311"
unset PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
exec "$RUNTIME/bin/python" "$SCRIPT_DIR/crab.py" --config "$CONFIG"
