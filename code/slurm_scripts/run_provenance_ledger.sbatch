#!/bin/bash
#SBATCH --job-name=mp-ledger
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
checkout=$1
expected_revision=$2
mode=$3
shift 3
cd "$checkout"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git rev-parse HEAD)" = "$expected_revision"
test -z "$(git status --porcelain --untracked-files=normal)"
module load CBI
module load miniforge3/26.3.2-3
set +u
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
set -u
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
printf 'Revision %s\n' "$expected_revision"
python --version
if [[ "$mode" == tests ]]; then
    python -m pytest --strict-config --strict-markers -q --tb=short "$@"
elif [[ "$mode" == inventory ]]; then
    python -m code.project10.training.run_provenance_ledger --revision "$expected_revision" "$@"
else
    exit 2
fi
test "$(git rev-parse HEAD)" = "$expected_revision"
test -z "$(git status --porcelain --untracked-files=normal)"
