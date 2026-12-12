#!/bin/bash
#SBATCH --job-name=p10_host_full_audit
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/tumor_hosts_%j.out
#SBATCH --error=logs/tumor_hosts_%j.err
set -eo pipefail
cd /mnt/scratch/user/chrsong/mp-factory
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD/results/project10/tumor_replacement/host_env_v4:$PWD:$PWD/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4
python -u code/project10/kinetics/produce_host_masks.py --previous-audit results/project10/tumor_replacement/input_audit_v1 --out results/project10/tumor_replacement/input_audit_full_v1 --count 52 --overlay results/project10/tumor_replacement/host_env_v4
