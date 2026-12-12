#!/bin/bash
#SBATCH --job-name=p10_tumor_cohort_full
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/tumor_cohort_full_%j.out
#SBATCH --error=logs/tumor_cohort_full_%j.err
set -eo pipefail
cd /mnt/scratch/user/chrsong/mp-factory
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD:$PWD/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4
python -u code/project10/kinetics/replacement_tumors.py --mode cohort --input-audit results/project10/tumor_replacement/input_audit_full_v1 --pilot-evidence results/project10/tumor_replacement/pilot_fullaudit_v1_audit/summary.json --out results/project10/tumor_replacement/cohort_full_v1
