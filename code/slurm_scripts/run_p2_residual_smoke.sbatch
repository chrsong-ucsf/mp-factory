#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --chdir=/mnt/scratch/user/chrsong/mp-factory
#SBATCH --job-name=p2_res_smoke
#SBATCH --output=logs/p2_residual_smoke_%j.out
#SBATCH --error=logs/p2_residual_smoke_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00

set -euo pipefail
module load CBI
module load miniforge3/26.3.2-3
set +u
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
set -u

cd /mnt/scratch/user/chrsong/mp-factory
export PYTHONPATH=.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
umask 077

python -m code.project10.training.train_residual_unet3d \
  --manifest "/mnt/scratch/user/chrsong/mp-factory/results/provenance_ledger/priority1c_closure_20261215/development_manifest.json" \
  --expected-sha256 "55b3a6f3eda23478e6015bb5eb0bc3dce3d7ef54ea028cae4adeca3029c501bb" \
  --split-col split \
  --cluster-col group \
  --out-dir results/priority2_residual_smoke_20261215 \
  --summary-json docs/hpc_handoff/priority2_residual_smoke_val_20261215.json \
  --epochs 2 \
  --batch-size 1 \
  --num-workers 4
