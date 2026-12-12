#!/bin/bash
#SBATCH --job-name=p10_tumor_merge
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/tumor_diag_merge_%j.out
#SBATCH --error=logs/tumor_diag_merge_%j.err
set -eo pipefail
cd /mnt/scratch/user/chrsong/mp-factory
python3 code/project10/evaluation/summarize_tumor_diagnostic.py --directory results/project10/diagnostics/tumor_audit_20261211
