#!/bin/bash
#SBATCH --job-name=p2_id_base
#SBATCH --output=logs/p2_identity_baseline_%j.out
#SBATCH --error=logs/p2_identity_baseline_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00

set -euo pipefail
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

cd /mnt/scratch/user/chrsong/mp-factory
export PYTHONPATH=.

python code/project10/eval_residual_metrics.py \
  --manifest "${FROZEN_1D_MANIFEST}" \
  --expected-sha256 "${FROZEN_1D_MANIFEST_SHA256}" \
  --split val \
  --out-json docs/hpc_handoff/priority2_identity_baseline_val_20261215.json