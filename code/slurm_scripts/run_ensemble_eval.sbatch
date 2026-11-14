#!/bin/bash
#SBATCH --job-name=ensemble_eval_gpu
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/ensemble_eval_gpu_%A_%a.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/ensemble_eval_gpu_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-7%8
#SBATCH --time=04:00:00

set -eo pipefail

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1

mkdir -p /mnt/scratch/user/chrsong/mp-factory/logs
mkdir -p /mnt/scratch/user/chrsong/mp-factory/results/ensemble_out

CHUNK_IDX=${SLURM_ARRAY_TASK_ID:-0}
NUM_CHUNKS=8
CHUNK_CSV="/mnt/scratch/user/chrsong/mp-factory/results/ensemble_audit_summary_${CHUNK_IDX}.csv"

echo "====================================================================="
echo "  Starting 8-GPU Ensemble Worker [${CHUNK_IDX}/${NUM_CHUNKS}] on $(hostname)"
echo "  Date: $(date)"
echo "====================================================================="

python -u /mnt/scratch/user/chrsong/mp-factory/code/evaluation/evaluate_multi_model_ensemble.py \
    --pred_dirs \
        "/mnt/scratch/user/chrsong/mp-factory/results/mednext_predictions" \
        "/mnt/scratch/user/chrsong/mp-factory/results/swin_unetr_predictions" \
    --model_names MedNeXt Swin-UNETR \
    --out_dir  "/mnt/scratch/user/chrsong/mp-factory/results/ensemble_out" \
    --out_csv  "$CHUNK_CSV" \
    --num_chunks $NUM_CHUNKS \
    --chunk_idx $CHUNK_IDX

echo "====================================================================="
echo "  Ensemble Worker [${CHUNK_IDX}/${NUM_CHUNKS}] completed at $(date)"
echo "====================================================================="
