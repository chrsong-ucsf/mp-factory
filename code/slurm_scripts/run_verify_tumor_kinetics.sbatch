#!/bin/bash
#SBATCH --job-name=verify_tumor_kin
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/verify_tumor_kin_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/verify_tumor_kin_%j.err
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

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/results/project10/evaluation_reports" "${BASE_DIR}/docs/figures"

echo "====================================================================="
echo "  Project 10 Procedural Tumor Kinetic Controllability Verification"
echo "  Date: $(date)"
echo "====================================================================="

python -u "${BASE_DIR}/code/project10/evaluation/verify_tumor_kinetic_controllability.py" \
    --manifest_csv "${BASE_DIR}/results/project10/synthetic_tumors/tumor_manifest_master.csv" \
    --tumors_dir "${BASE_DIR}/results/project10/synthetic_tumors" \
    --out_json "${BASE_DIR}/results/project10/evaluation_reports/tumor_kinetic_controllability_summary.json" \
    --out_md "${BASE_DIR}/results/project10/evaluation_reports/tumor_kinetic_controllability_report.md" \
    --sample_volumes 16 \
    --run_plot

echo "Tumor kinetic controllability verification complete at $(date)."
