#!/bin/bash
#SBATCH --job-name=p10_turing_merge
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/p10_turing_merge_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/p10_turing_merge_%j.err
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00

set -eo pipefail

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1

BASE_DIR="/mnt/scratch/user/chrsong/mp-factory"
REPORT_DIR="${BASE_DIR}/results/project10/evaluation_reports"
CHUNK_PATTERN="${TURING_CHUNK_PATTERN:-${REPORT_DIR}/clinical_turing_test_v2_chunk_*.csv}"
OUT_CSV="${TURING_OUT_CSV:-${REPORT_DIR}/clinical_turing_test_summary.csv}"

echo "====================================================================="
echo "  Project 10 Clinical Turing Test Chunk Merge"
echo "  Pattern : ${CHUNK_PATTERN}"
echo "  Output  : ${OUT_CSV}"
echo "  Date    : $(date)"
echo "====================================================================="

python -u "${BASE_DIR}/code/project10/evaluation/run_clinical_turing_test.py" \
    --merge_only \
    --chunk_pattern "${CHUNK_PATTERN}" \
    --expected_shards 4 \
    --out_csv "${OUT_CSV}"

echo "Clinical Turing Test merge finished at $(date)."
