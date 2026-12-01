#!/bin/bash
#SBATCH --job-name=gi_step5_extval
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/step5_extval_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/step5_extval_%j.err
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

SCRATCH_ROOT="${SCRATCH_ROOT:-/mnt/scratch/user/chrsong/mp-factory}"
CODE_DIR="${CODE_DIR:-${SCRATCH_ROOT}/code}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${SCRATCH_ROOT}/results/scaling_sweep/N0050/best_checkpoint.pt}"
OUT_DIR="${OUT_DIR:-${SCRATCH_ROOT}/results/cross_site_report}"
ENV_PREFIX="${ENV_PREFIX:-/mnt/scratch/user/chrsong/envs/mp-factory}"

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate "${ENV_PREFIX}"

export PYTHONPATH="${SCRATCH_ROOT}:${CODE_DIR}:${PYTHONPATH:-}"

echo "=================================================================="
echo "Job              : ${SLURM_JOB_ID:-local}"
echo "Step 5           : Independent P9 External Validation Benchmark"
echo "Checkpoint       : ${CHECKPOINT_PATH}"
echo "Output Dir       : ${OUT_DIR}"
echo "=================================================================="

python -u "${CODE_DIR}/evaluation/benchmark_p9_independent_study.py" \
    --independent_gt_dir "${INDEPENDENT_GT_DIR:-}" \
    --out_dir "${OUT_DIR}"
