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

cd /mnt/scratch/user/chrsong/mp-factory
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
echo "  Step 0: Repairing Phase 1 & Ensemble Affines + Small Bowel Enrichment"
echo "  Date: $(date)"
echo "  Node: $(hostname)"
echo "====================================================================="

python -u /mnt/scratch/user/chrsong/mp-factory/code/utilities/fix_phase1_and_consensus_affines.py \
    --num_workers "${SLURM_CPUS_PER_TASK:-16}"

echo "====================================================================="
echo "  Step 1: Merging 8 Ensemble Chunks & Materializing Dataset Splits"
echo "  Date: $(date)"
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
echo "  Step 3: Verifying Dataset Integrity & Usable Phase 2 Pairs"
echo "====================================================================="

python -u /mnt/scratch/user/chrsong/mp-factory/code/evaluation/unified_gastro_dataset.py \
    --audit_csv "${AUDIT_CSV}" \
    --data_dir "${DATA_DIR}" \
    --consensus_dir "${CONSENSUS_DIR}" \
    --autolabel_dir "${AUTOLABEL_DIR}" \
    --use_weak \
    --verify

python -u -c "from code.training.train_mednext_phase2 import discover_phase2_dataset; pairs = discover_phase2_dataset('${DATA_DIR}', '${AUDIT_CSV}', '${CONSENSUS_DIR}', '${AUTOLABEL_DIR}', use_weak=True); assert len(pairs) >= 500, f'Expected >=500 pairs, got {len(pairs)}'"

echo "====================================================================="
echo "  Merge, Autolabeling & Dataset Verification completed successfully at $(date)"
echo "====================================================================="
