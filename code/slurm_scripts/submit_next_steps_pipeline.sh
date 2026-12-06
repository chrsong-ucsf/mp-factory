#!/bin/bash
# Master Dependency-Aware Pipeline Launcher for Remaining Project 9 & Project 10 Completion Steps.
# Default mode is --dry-run (prints exact dependency graph and commands without submitting jobs).
# Pass --submit to enqueue the full SLURM dependency DAG cleanly.

set -eo pipefail

BASE_DIR="/mnt/scratch/user/chrsong/mp-factory"
SLURM_DIR="${BASE_DIR}/code/slurm_scripts"

MODE="dry-run"
AFTER_P9_PRED=""
AFTER_P10_REG=""
JHU_HF_REPO=""
INDEPENDENT_GT_DIR=""
RUN_P9=1
RUN_P10=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --submit)
            MODE="submit"
            shift
            ;;
        --dry-run)
            MODE="dry-run"
            shift
            ;;
        --after_p9_pred)
            [[ $# -ge 2 && -n "$2" ]] || { echo "Missing value for $1" >&2; exit 2; }
            AFTER_P9_PRED="$2"
            shift 2
            ;;
        --after_p10_reg)
            [[ $# -ge 2 && -n "$2" ]] || { echo "Missing value for $1" >&2; exit 2; }
            AFTER_P10_REG="$2"
            shift 2
            ;;
        --jhu_hf_repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "Missing value for $1" >&2; exit 2; }
            JHU_HF_REPO="$2"
            shift 2
            ;;
        --independent_gt_dir)
            [[ $# -ge 2 && -n "$2" ]] || { echo "Missing value for $1" >&2; exit 2; }
            INDEPENDENT_GT_DIR="$2"
            shift 2
            ;;
        --skip_p9)
            RUN_P9=0
            shift
            ;;
        --skip_p10)
            RUN_P10=0
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--dry-run | --submit] [--after_p9_pred IDS] [--after_p10_reg IDS] [--jhu_hf_repo REPO] [--independent_gt_dir DIR] [--skip_p9] [--skip_p10]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

for job_ids in "${AFTER_P9_PRED}" "${AFTER_P10_REG}"; do
    if [[ -n "$job_ids" && ! "$job_ids" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "Invalid dependency job IDs: $job_ids" >&2
        exit 2
    fi
done

scripts=(run_finalize_project.sbatch)
if [ "${RUN_P9}" -eq 1 ]; then
    scripts+=(run_compare_models_phase2.sbatch run_jhu_full_n11_pipeline.sbatch)
fi
if [ "${RUN_P10}" -eq 1 ]; then
    scripts+=(run_p10_stage2_synth.sbatch run_p10_sample_multiphase.sbatch
        run_p10_evaluate_synthesis.sbatch run_p10_evaluate_synthesis_merge.sbatch
        run_p10_clinical_turing_test_array.sbatch run_p10_clinical_turing_merge.sbatch
        run_contrast_perturbation_stress_test.sbatch run_verify_tumor_kinetics.sbatch)
fi
for script in "${scripts[@]}"; do
    if [ ! -f "${SLURM_DIR}/${script}" ]; then
        echo "Required batch script not found: ${SLURM_DIR}/${script}" >&2
        exit 1
    fi
done

# Auto-discover active upstream jobs via squeue if not explicitly overridden
if command -v squeue >/dev/null 2>&1; then
    if ! QUEUE_LINES="$(squeue -u "${USER:-chrsong}" -h -o "%A %j")"; then
        echo "Could not query Slurm for upstream jobs; no jobs were submitted." >&2
        exit 1
    fi
    if [ -z "${AFTER_P9_PRED}" ] && [ -n "${QUEUE_LINES}" ]; then
        AFTER_P9_PRED="$(echo "${QUEUE_LINES}" | awk '$2 ~ /^(mednext_p2_pred|swin_p2_pred|ens_p2_merge|jhu_rad_eval|compile_tables)$/ {print $1}' | sort -u | paste -sd, -)"
    fi
    if [ -z "${AFTER_P10_REG}" ] && [ -n "${QUEUE_LINES}" ]; then
        P10_MERGE_ID="$(echo "${QUEUE_LINES}" | awk '$2 == "p10_reg_merge" {print $1}' | sort -u | paste -sd, -)"
        if [ -n "${P10_MERGE_ID}" ]; then
            AFTER_P10_REG="${P10_MERGE_ID}"
        else
            AFTER_P10_REG="$(echo "${QUEUE_LINES}" | awk '$2 == "p10_reg" {print $1}' | sort -u | paste -sd, -)"
        fi
    fi
elif [ "${MODE}" = "submit" ]; then
    echo "squeue is unavailable; no jobs were submitted." >&2
    exit 1
fi

DRY_COUNTER=900000
LAST_JOB_ID=""
submit_job() {
    local dep_arg="$1"
    local export_arg="$2"
    local script_path="$3"

    local cmd=(sbatch --parsable)
    if [ -n "${dep_arg}" ]; then
        cmd+=(--dependency="${dep_arg}")
    fi
    if [ -n "${export_arg}" ]; then
        cmd+=(--export="${export_arg}")
    fi
    cmd+=("${script_path}")

    if [ "${MODE}" = "submit" ]; then
        local response
        if ! response="$("${cmd[@]}")"; then
            echo "Submission failed for ${script_path}; previously submitted jobs remain queued." >&2
            return 1
        fi
        # A federated Slurm installation may append ';cluster' to --parsable output.
        LAST_JOB_ID="${response%%;*}"
        if [[ ! "${LAST_JOB_ID}" =~ ^[0-9]+$ ]]; then
            echo "Unexpected sbatch response for ${script_path}: ${response}" >&2
            return 1
        fi
        echo "Submitted ${LAST_JOB_ID}: ${script_path}"
    else
        DRY_COUNTER=$((DRY_COUNTER + 1))
        LAST_JOB_ID="${DRY_COUNTER}"
        echo "[DRY-RUN] ${cmd[*]}  -> <JOB_${LAST_JOB_ID}>"
    fi
}

echo "====================================================================="
echo "  MultiPhase-GI Next-Steps Pipeline Launcher (${MODE})"
echo "  Auto/Override P9 barrier  : ${AFTER_P9_PRED:-none (run immediately)}"
echo "  Auto/Override P10 barrier : ${AFTER_P10_REG:-none (run immediately)}"
echo "====================================================================="

JOIN_DEPS=()

# ---------------------------------------------------------------------------
# Branch 1: Project 9 Held-Out Comparison (Table 1) & Full JHU Pipeline (Table 2)
# ---------------------------------------------------------------------------
if [ "${RUN_P9}" -eq 1 ]; then
    P9_DEP=""
    if [ -n "${AFTER_P9_PRED}" ]; then
        # Comma-separated job IDs become afterany:<id1>,afterany:<id2>,...
        P9_DEP="afterany:${AFTER_P9_PRED//,/,afterany:}"
    fi

    submit_job "${P9_DEP}" "" "${SLURM_DIR}/run_compare_models_phase2.sbatch"
    CMP_P2_ID="${LAST_JOB_ID}"
    echo "Branch 1A (P9 Held-Out Table 1)  : ${CMP_P2_ID} -> run_compare_models_phase2.sbatch (dep=${P9_DEP:-none})"

    JHU_EXPORT="ALL"
    if [ -n "${JHU_HF_REPO}" ]; then
        JHU_EXPORT="${JHU_EXPORT},JHU_HF_REPO=${JHU_HF_REPO}"
    fi
    if [ -n "${INDEPENDENT_GT_DIR}" ]; then
        JHU_EXPORT="${JHU_EXPORT},INDEPENDENT_GT_DIR=${INDEPENDENT_GT_DIR}"
    fi

    submit_job "${P9_DEP}" "${JHU_EXPORT}" "${SLURM_DIR}/run_jhu_full_n11_pipeline.sbatch"
    JHU_N11_ID="${LAST_JOB_ID}"
    echo "Branch 1B (P9 Full JHU & Stats)  : ${JHU_N11_ID} -> run_jhu_full_n11_pipeline.sbatch (dep=${P9_DEP:-none})"

    JOIN_DEPS+=("afterany:${CMP_P2_ID}" "afterany:${JHU_N11_ID}")
fi

# ---------------------------------------------------------------------------
# Branch 2: Project 10 Continuous Stage 2, Verified Sampling & Downstream Evals
# ---------------------------------------------------------------------------
if [ "${RUN_P10}" -eq 1 ]; then
    P10_DEP=""
    if [ -n "${AFTER_P10_REG}" ]; then
        P10_DEP="afterok:${AFTER_P10_REG//,/,afterok:}"
    fi

    submit_job "${P10_DEP}" "" "${SLURM_DIR}/run_p10_stage2_synth.sbatch"
    P10_S2_ID="${LAST_JOB_ID}"
    echo "Branch 2A (P10 Stage 2 Retrain)  : ${P10_S2_ID} -> run_p10_stage2_synth.sbatch (dep=${P10_DEP:-none})"

    submit_job "afterok:${P10_S2_ID}" "" "${SLURM_DIR}/run_p10_sample_multiphase.sbatch"
    P10_SAMPLE_ID="${LAST_JOB_ID}"
    echo "Branch 2B (P10 Verified Sample)  : ${P10_SAMPLE_ID} -> run_p10_sample_multiphase.sbatch (dep=afterok:${P10_S2_ID})"

    submit_job "afterok:${P10_SAMPLE_ID}" "" "${SLURM_DIR}/run_p10_evaluate_synthesis.sbatch"
    P10_EVAL_ID="${LAST_JOB_ID}"
    submit_job "afterok:${P10_EVAL_ID}" "" "${SLURM_DIR}/run_p10_evaluate_synthesis_merge.sbatch"
    P10_EVAL_MERGE_ID="${LAST_JOB_ID}"
    echo "Branch 2C (P10 Synth Metrics)    : ${P10_EVAL_ID} (run_p10_evaluate_synthesis.sbatch) -> ${P10_EVAL_MERGE_ID} (run_p10_evaluate_synthesis_merge.sbatch)"

    submit_job "afterok:${P10_SAMPLE_ID}" "" "${SLURM_DIR}/run_p10_clinical_turing_test_array.sbatch"
    P10_TURING_ID="${LAST_JOB_ID}"
    submit_job "afterok:${P10_TURING_ID}" "" "${SLURM_DIR}/run_p10_clinical_turing_merge.sbatch"
    P10_TURING_MERGE_ID="${LAST_JOB_ID}"
    echo "Branch 2D (P10 Clinical Turing)  : ${P10_TURING_ID} (run_p10_clinical_turing_test_array.sbatch) -> ${P10_TURING_MERGE_ID} (run_p10_clinical_turing_merge.sbatch)"

    submit_job "afterok:${P10_SAMPLE_ID}" "" "${SLURM_DIR}/run_contrast_perturbation_stress_test.sbatch"
    P10_PERTURB_ID="${LAST_JOB_ID}"
    echo "Branch 2E (P10 Stress Test)      : ${P10_PERTURB_ID} -> run_contrast_perturbation_stress_test.sbatch"

    submit_job "" "" "${SLURM_DIR}/run_verify_tumor_kinetics.sbatch"
    P10_KIN_ID="${LAST_JOB_ID}"
    echo "Branch 2F (Tumor Controllability): ${P10_KIN_ID} -> run_verify_tumor_kinetics.sbatch (independent CPU)"

    JOIN_DEPS+=(
        "afterok:${P10_EVAL_MERGE_ID}"
        "afterok:${P10_TURING_MERGE_ID}"
        "afterok:${P10_PERTURB_ID}"
        "afterok:${P10_KIN_ID}"
    )
fi

# ---------------------------------------------------------------------------
# Final Join Gate: Manuscript Tables, SHOWCASE Sync & Verified Release Manifest
# ---------------------------------------------------------------------------
FINAL_DEP=""
if [ "${#JOIN_DEPS[@]}" -gt 0 ]; then
    FINAL_DEP="$(IFS=,; echo "${JOIN_DEPS[*]}")"
fi

submit_job "${FINAL_DEP}" "" "${SLURM_DIR}/run_finalize_project.sbatch"
FINALIZE_ID="${LAST_JOB_ID}"
echo "Final Gate (Tables + Docs Sync)  : ${FINALIZE_ID} -> run_finalize_project.sbatch (dep=${FINAL_DEP:-none})"
echo "====================================================================="
