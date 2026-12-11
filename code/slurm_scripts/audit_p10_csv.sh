#!/bin/bash
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=audit_p10_csv
#SBATCH --chdir=/mnt/scratch/user/chrsong/mp-factory
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/audit_p10_csv_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/audit_p10_csv_%j.err

set -eo pipefail
module load CBI miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$OMP_NUM_THREADS"
python -u code/project10/training/build_audited_manifest.py "$@"
