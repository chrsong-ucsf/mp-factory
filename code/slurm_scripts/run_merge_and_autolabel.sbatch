#!/bin/bash
#SBATCH --job-name=merge_autolabel
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/merge_autolabel_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/merge_autolabel_%j.err
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00

set -eo pipefail

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1

mkdir -p /mnt/scratch/user/chrsong/mp-factory/logs
mkdir -p /mnt/scratch/user/chrsong/mp-factory/results/autolabel_out
mkdir -p /mnt/scratch/user/chrsong/mp-factory/results/dataset_splits

DATA_DIR="/mnt/scratch/user/chrsong/mp-factory/CancerVerse_dbox"
CONSENSUS_DIR="/mnt/scratch/user/chrsong/mp-factory/results/ensemble_out"
AUDIT_CSV="/mnt/scratch/user/chrsong/mp-factory/results/ensemble_audit_summary.csv"
SPLITS_DIR="/mnt/scratch/user/chrsong/mp-factory/results/dataset_splits"
AUTOLABEL_DIR="/mnt/scratch/user/chrsong/mp-factory/results/autolabel_out"
OUT_CSV="/mnt/scratch/user/chrsong/mp-factory/results/autolabel_summary.csv"

echo "====================================================================="
echo "  Step 1: Merging 8 Ensemble Chunks & Materializing Dataset Splits"
echo "  Date: $(date)"
echo "  Node: $(hostname)"
echo "====================================================================="

python -u /mnt/scratch/user/chrsong/mp-factory/code/utilities/merge_ensemble_chunks.py \
    --pattern "/mnt/scratch/user/chrsong/mp-factory/results/ensemble_audit_summary_[0-7].csv" \
    --out_csv "${AUDIT_CSV}" \
    --splits_dir "${SPLITS_DIR}" \
    --ensemble_out_dir "${CONSENSUS_DIR}"

echo "====================================================================="
echo "  Step 2: Executing Hard-Threshold Auto-Labeling for WEAK_COARSE"
echo "  Workers: ${SLURM_CPUS_PER_TASK:-16}"
echo "====================================================================="

python -u /mnt/scratch/user/chrsong/mp-factory/code/evaluation/hard_threshold_autolabel.py \
    --data_dir "${DATA_DIR}" \
    --consensus_dir "${CONSENSUS_DIR}" \
    --out_dir "${AUTOLABEL_DIR}" \
    --audit_csv "${AUDIT_CSV}" \
    --out_csv "${OUT_CSV}" \
    --num_workers "${SLURM_CPUS_PER_TASK:-16}" \
    --overwrite

echo "====================================================================="
echo "  Merge & Autolabeling completed successfully at $(date)"
echo "====================================================================="
