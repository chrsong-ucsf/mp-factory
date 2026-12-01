#!/bin/bash
#SBATCH --job-name=jhu_full_n11
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/jhu_full_n11_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/jhu_full_n11_%j.err
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00

set -eo pipefail

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1

BASE_DIR="/mnt/scratch/user/chrsong/mp-factory"
cd "${BASE_DIR}"
export PYTHONPATH="${BASE_DIR}:${PYTHONPATH:-}"

RESULTS_DIR="${BASE_DIR}/results"
JHU_DIR="${BASE_DIR}/JHU_data_radiologist_corrected"
mkdir -p "${BASE_DIR}/logs" "${RESULTS_DIR}/evaluation_reports" "${RESULTS_DIR}/ensemble_phase2_out"

BEST_FOLD="${BEST_FOLD:-0}"
HF_REPO_ARG=()
if [ -n "${JHU_HF_REPO:-}" ]; then
    HF_REPO_ARG=(--hf_repo "${JHU_HF_REPO}")
fi

echo "====================================================================="
echo "  Project 9 Full JHU Radiologist Pipeline (Fold ${BEST_FOLD}, Target N=11)"
echo "  Node: $(hostname) | GPU: ${CUDA_VISIBLE_DEVICES:-N/A} | Date: $(date)"
echo "====================================================================="

# 1. Targeted Phase-2 Fold-0 JHU inference + consensus across all available JHU CTs
python -u "${BASE_DIR}/code/prediction/predict_jhu_cohort.py" \
    --ct_dirs \
        "${BASE_DIR}/CancerVerse_dbox" \
        "/mnt/scratch/user/chrsong/CancerVerse_data" \
        "${JHU_DIR}/cts" \
    --mednext_ckpt "${RESULTS_DIR}/mednext_phase2/fold_${BEST_FOLD}/best_mednext_phase2.pt" \
    --swin_ckpt "${RESULTS_DIR}/swin_unetr_phase2/fold_${BEST_FOLD}/best_swin_unetr_phase2.pt" \
    --mednext_out_dir "${RESULTS_DIR}/mednext_phase2_predictions" \
    --swin_out_dir "${RESULTS_DIR}/swin_unetr_phase2_predictions" \
    --totalseg_dir "${RESULTS_DIR}/totalseg_gi_masks_bdmap" \
    --ensemble_out_dir "${RESULTS_DIR}/ensemble_phase2_out" \
    --manifest_out "${RESULTS_DIR}/jhu_cohort_ct_availability.json" \
    "${HF_REPO_ARG[@]}"

# 2. GPU Evaluation against JHU expert radiologist ground truth (Phase 1 + Phase 2)
python -u "${BASE_DIR}/code/evaluation/evaluate_jhu_radiologist_gpu.py" \
    --jhu_dir "${JHU_DIR}" \
    --pred_dirs \
        "${RESULTS_DIR}/totalseg_gi_masks_bdmap" \
        "${RESULTS_DIR}/mednext_predictions" \
        "${RESULTS_DIR}/swin_unetr_predictions" \
        "${RESULTS_DIR}/ensemble_out" \
        "${RESULTS_DIR}/mednext_phase2_predictions" \
        "${RESULTS_DIR}/swin_unetr_phase2_predictions" \
        "${RESULTS_DIR}/ensemble_phase2_out" \
    --model_names \
        TotalSegmentator \
        MedNeXt \
        Swin-UNETR \
        EnsembleConsensus \
        MedNeXt_Phase2 \
        Swin-UNETR_Phase2 \
        EnsembleConsensus_Phase2 \
    --out_csv "${RESULTS_DIR}/jhu_radiologist_master_comparison.csv"

# 3. Patient-clustered hypothesis testing & FDR correction
python -u "${BASE_DIR}/code/evaluation/statistical_significance_test.py"

# 4. Optional external abdominal CT cohort benchmark (e.g., AMOS22/WORD) if mounted
if [ -n "${INDEPENDENT_GT_DIR:-}" ] && [ -d "${INDEPENDENT_GT_DIR}" ]; then
    echo "Running external independent benchmark on ${INDEPENDENT_GT_DIR}..."
    python -u "${BASE_DIR}/code/evaluation/benchmark_p9_independent_study.py" \
        --independent_gt_dir "${INDEPENDENT_GT_DIR}" \
        --teacher_dir "${RESULTS_DIR}/totalseg_gi_masks_bdmap" \
        --ensemble_dir "${RESULTS_DIR}/ensemble_phase2_out" \
        --student_dir "${RESULTS_DIR}/mednext_phase2_predictions" \
        --out_dir "${RESULTS_DIR}/p9_independent_study"
else
    echo "[Info] INDEPENDENT_GT_DIR not set or missing; anchoring external validation on JHU radiologist benchmark."
fi

echo "Full JHU & Statistical Pipeline completed at $(date)."
