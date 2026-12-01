#!/bin/bash
#SBATCH --job-name=p10_eval_merge
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/p10_eval_merge_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/p10_eval_merge_%j.err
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

REPORT_DIR="${BASE_DIR}/results/project10/evaluation_reports"
FAKE_DIR="${SYNTH_OUT_DIR:-${BASE_DIR}/results/project10/synthetic_volumes_v2}"
REAL_DIR="${REAL_VOL_DIR:-${BASE_DIR}/results/project10/registered_volumes}"
OUT_CSV="${SYNTH_METRICS_CSV:-${REPORT_DIR}/synthesis_metrics_v2.csv}"
PROMOTE_PRIMARY="${PROMOTE_PRIMARY:-1}"

echo "====================================================================="
echo "  Project 10 Synthesis Worker Merge"
echo "  Input Fake Dir : ${FAKE_DIR}"
echo "  Output CSV     : ${OUT_CSV}"
echo "  Date           : $(date)"
echo "====================================================================="

python -u "${BASE_DIR}/code/project10/evaluation/evaluate_synthesis.py" \
    --merge_only \
    --total_workers 8 \
    --fake_dir "${FAKE_DIR}" \
    --real_dir "${REAL_DIR}" \
    --output_csv "${OUT_CSV}"

if [ "${PROMOTE_PRIMARY}" = "1" ] && [ "${OUT_CSV}" != "${REPORT_DIR}/synthesis_metrics.csv" ]; then
    cp -f "${OUT_CSV}" "${REPORT_DIR}/synthesis_metrics.csv"
    MANIFEST_SRC="${OUT_CSV%.csv}_manifest.json"
    if [ -f "${MANIFEST_SRC}" ]; then
        cp -f "${MANIFEST_SRC}" "${REPORT_DIR}/synthesis_metrics_manifest.json"
    fi
    echo "Promoted ${OUT_CSV} -> ${REPORT_DIR}/synthesis_metrics.csv"
fi

echo "Synthesis evaluation merge completed at $(date)."
