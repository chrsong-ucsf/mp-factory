#!/bin/bash
#SBATCH --job-name=p10_residual
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --chdir=/mnt/scratch/user/chrsong/mp-factory
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/p10_residual_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/p10_residual_%j.err
set -eo pipefail
module load CBI miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
python -u code/project10/training/train_ncct_residual.py
