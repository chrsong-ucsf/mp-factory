#!/bin/bash
#SBATCH --job-name=p10_tumor_diag
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-7%8
#SBATCH --output=logs/tumor_diag_%A_%a.out
#SBATCH --error=logs/tumor_diag_%A_%a.err
set -eo pipefail
cd /mnt/scratch/user/chrsong/mp-factory
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD:$PWD/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
python -u code/project10/evaluation/diagnose_tumor_artifacts.py --out results/project10/diagnostics/tumor_audit_20261211 --shard "$SLURM_ARRAY_TASK_ID"
