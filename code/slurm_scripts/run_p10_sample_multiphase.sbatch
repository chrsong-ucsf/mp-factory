#!/bin/bash
#SBATCH --job-name=p10_diff_sample
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/p10_diff_sample_%A_%a.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/p10_diff_sample_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-7

set -eo pipefail

module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BASE_DIR="/mnt/scratch/user/chrsong/mp-factory"
LOGS_DIR="${BASE_DIR}/logs"
OUT_DIR="${SYNTH_OUT_DIR:-${BASE_DIR}/results/project10/synthetic_volumes_v2}"
AE_CKPT="${AE_CKPT:-${BASE_DIR}/results/project10/checkpoints/stage1_ae_ablation/best_stage1_ae.pt}"
STAGE2_CKPT="${STAGE2_CKPT:-${BASE_DIR}/results/project10/checkpoints/stage2_synthesis_v2/best_synthesis_net.pt}"

mkdir -p "${LOGS_DIR}"
mkdir -p "${OUT_DIR}"

echo "====================================================================="
echo "  Project 10 Multiphase Diffusion Sampling Inference (Verified Cohort)"
echo "  Worker: ${SLURM_ARRAY_TASK_ID} / 8 GPUs"
echo "  Date:   $(date)"
echo "  Output: ${OUT_DIR}"
echo "====================================================================="

python -u "${BASE_DIR}/code/project10/evaluation/sample_multiphase_diffusion.py" \
    --registered_dir "${BASE_DIR}/results/project10/registered_volumes" \
    --mask_dirs "${BASE_DIR}/results/totalseg_gi_masks" \
    --pairs_csv "${BASE_DIR}/results/project10/manifests/multiphase_pairs_verified_same_session.csv" \
    --registration_csv "${BASE_DIR}/results/project10/manifests/registration_log.csv" \
    --only_pairs_in_manifest \
    --ae_checkpoint "${AE_CKPT}" \
    --diffusion_checkpoint "${STAGE2_CKPT}" \
    --out_dir "${OUT_DIR}" \
    --totalseg_task total \
    --require_conditioning \
    --ddim_clamp 6.0 \
    --num_steps 50 \
    --array_id "${SLURM_ARRAY_TASK_ID}" \
    --total_workers 8

echo "====================================================================="
echo "  Worker ${SLURM_ARRAY_TASK_ID} finished at $(date)"
echo "====================================================================="
