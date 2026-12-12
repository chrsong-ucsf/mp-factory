#!/bin/bash
#SBATCH --job-name=p10_tumor_forensics
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/tumor_forensics_%j.out
#SBATCH --error=logs/tumor_forensics_%j.err
set -eo pipefail
cd /mnt/scratch/user/chrsong/mp-factory
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD:$PWD/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2
python -u code/project10/evaluation/forensic_tumor_examples.py
