#!/bin/bash
#SBATCH --job-name=p10_worker_compare
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/tumor_worker_compare_%j.out
#SBATCH --error=logs/tumor_worker_compare_%j.err
set -eo pipefail
cd /mnt/scratch/user/chrsong/mp-factory
python3 code/project10/evaluation/compare_tumor_manifests.py
