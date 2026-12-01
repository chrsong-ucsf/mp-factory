#!/bin/bash
#SBATCH --job-name=p10_eval_synth
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/p10_eval_synth_%A_%a.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/p10_eval_synth_%A_%a.err
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-7

set -euo pipefail

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1

BASE_DIR="/mnt/scratch/user/chrsong/mp-factory"
LOGS_DIR="${BASE_DIR}/logs"
REPORT_DIR="${BASE_DIR}/results/project10/evaluation_reports"
FAKE_DIR="${SYNTH_OUT_DIR:-${BASE_DIR}/results/project10/synthetic_volumes_v2}"
REAL_DIR="${REAL_VOL_DIR:-${BASE_DIR}/results/project10/registered_volumes}"
OUT_CSV="${SYNTH_METRICS_CSV:-${REPORT_DIR}/synthesis_metrics_v2.csv}"

mkdir -p "${LOGS_DIR}"
mkdir -p "${REPORT_DIR}"

echo "====================================================================="
echo "  Project 10 Multiphase Synthesis Evaluation Pipeline (8 Workers)"
echo "  Worker: ${SLURM_ARRAY_TASK_ID} / 8"
echo "  Date:   $(date)"
echo "  Input:  ${FAKE_DIR}"
echo "  Output: ${OUT_CSV}"
echo "====================================================================="

STATUS=0
python -u "${BASE_DIR}/code/project10/evaluation/evaluate_synthesis.py" \
    --fake_dir "${FAKE_DIR}" \
    --real_dir "${REAL_DIR}" \
    --output_csv "${OUT_CSV}" \
    --array_id "${SLURM_ARRAY_TASK_ID}" \
    --total_workers 8 || STATUS=$?

if [ ${STATUS} -ne 0 ]; then
    echo "====================================================================="
    echo "  [ERROR] Worker ${SLURM_ARRAY_TASK_ID} failed evaluation with status ${STATUS} at $(date)"
    echo "====================================================================="
    exit ${STATUS}
fi

echo "====================================================================="
echo "  Worker ${SLURM_ARRAY_TASK_ID} completed evaluation at $(date)"
echo "====================================================================="
