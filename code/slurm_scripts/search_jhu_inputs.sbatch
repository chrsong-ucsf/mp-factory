#!/bin/bash
#SBATCH --job-name=p9_jhu_search
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
checkout=$1
revision=$2
out=$3
cd "$checkout"
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=normal)"
module load CBI
module load miniforge3/26.3.2-3
set +u
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
set -u
export PYTHONNOUSERSITE=1
printf 'Revision %s\n' "$revision"
python --version
python code/evaluation/search_jhu_inputs.py --out "$out"
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=normal)"
