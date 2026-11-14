#!/bin/bash
#SBATCH --job-name=recompute_betti
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/recompute_betti_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/recompute_betti_%j.err
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -eo pipefail

cd /mnt/scratch/user/chrsong/mp-factory
mkdir -p logs results/autolabel_out results/dataset_splits

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16

echo "====================================================================="
echo "  Step 1: Recalculating 26-Connected Betti-0 (min_size=20) & Triage"
echo "  Date: $(date)"
echo "  Node: $(hostname)"
echo "====================================================================="

python -u code/utilities/recompute_ensemble_betti_and_triage.py \
    --pattern "results/ensemble_audit_summary_[0-7].csv" \
    --consensus_dir "results/ensemble_out" \
    --mednext_dir "results/mednext_predictions" \
    --swin_dir "results/swin_unetr_predictions" \
    --min_size 20 \
    --workers 16

echo "====================================================================="
echo "  Step 2: Merging 8 Ensemble Chunks & Exporting Dataset Splits"
echo "====================================================================="

python -u code/utilities/merge_ensemble_chunks.py \
    --pattern "results/ensemble_audit_summary_[0-7].csv" \
    --out_csv "results/ensemble_audit_summary.csv" \
    --splits_dir "results/dataset_splits" \
    --ensemble_out_dir "results/ensemble_out"

echo "====================================================================="
echo "  Step 3: Executing Hard-Threshold Auto-Labeling for WEAK_COARSE"
echo "====================================================================="

python -u code/evaluation/hard_threshold_autolabel.py \
    --data_dir "CancerVerse_dbox" \
    --consensus_dir "results/ensemble_out" \
    --out_dir "results/autolabel_out" \
    --audit_csv "results/ensemble_audit_summary.csv" \
    --out_csv "results/autolabel_summary.csv" \
    --num_workers 16

echo "====================================================================="
echo "  Recalculation & Autolabeling Complete at $(date)"
echo "====================================================================="
