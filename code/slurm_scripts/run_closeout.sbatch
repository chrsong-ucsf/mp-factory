#!/bin/bash
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
set -eo pipefail
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD:$PWD/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mp-mpl-$SLURM_JOB_ID"
exec python -u code/slurm_scripts/closeout.py --worker "$1" "$2"
