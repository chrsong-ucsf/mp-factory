#!/bin/bash
#SBATCH --job-name=p2_res_smoke
#SBATCH --output=logs/p2_residual_smoke_%j.out
#SBATCH --error=logs/p2_residual_smoke_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00

set -euo pipefail
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

cd /mnt/scratch/user/chrsong/mp-factory
export PYTHONPATH=.

python code/project10/train_residual_unet3d.py \
  --manifest "${FROZEN_1D_MANIFEST}" \
  --expected-sha256 "${FROZEN_1D_MANIFEST_SHA256}" \
  --out-dir results/priority2_residual_smoke_20261215 \
  --summary-json docs/hpc_handoff/priority2_residual_smoke_val_20261215.json \
  --epochs 2 \
  --batch-size 1 \
  --num-workers 4