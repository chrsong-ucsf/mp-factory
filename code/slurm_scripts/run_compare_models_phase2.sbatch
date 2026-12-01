#!/bin/bash
#SBATCH --job-name=model_compare_p2
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/model_compare_p2_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/model_compare_p2_%j.err
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -eo pipefail

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1

BASE_DIR="/mnt/scratch/user/chrsong/mp-factory"
mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/results"

echo "====================================================================="
echo "  Project 9 Leakage-Free Fold-0 Held-Out Model Comparison (Table 1)"
echo "  Date: $(date)"
echo "====================================================================="

python -u "${BASE_DIR}/code/utilities/compare_models.py" \
    --data_dir          "${BASE_DIR}/CancerVerse_dbox" \
    --swin_pred_dir     "${BASE_DIR}/results/swin_unetr_phase2_predictions" \
    --mednext_pred_dir  "${BASE_DIR}/results/mednext_phase2_predictions" \
    --totalseg_pred_dir "${BASE_DIR}/results/totalseg_gi_masks_bdmap" \
    --val_fold          0 \
    --num_folds         4 \
    --seed              42 \
    --max_subjects      2000 \
    --out_csv           "${BASE_DIR}/results/model_comparison_phase2.csv"

echo "Phase 2 held-out model comparison complete at $(date)."
