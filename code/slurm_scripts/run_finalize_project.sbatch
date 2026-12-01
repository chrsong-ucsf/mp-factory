#!/bin/bash
#SBATCH --job-name=finalize_project
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/finalize_project_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/finalize_project_%j.err
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -eo pipefail

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1

BASE_DIR="/mnt/scratch/user/chrsong/mp-factory"
cd "${BASE_DIR}"
export PYTHONPATH="${BASE_DIR}:${PYTHONPATH:-}"

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/results/manuscript" "${BASE_DIR}/docs"

echo "====================================================================="
echo "  MultiPhase-GI Final Manuscript & Release Synchronization"
echo "  Date: $(date)"
echo "====================================================================="

python -u "${BASE_DIR}/code/manuscript/finalize_manuscript_and_docs.py" \
    --base_dir "${BASE_DIR}" \
    --sync_showcase_tables

echo "Final release synchronization complete at $(date)."
