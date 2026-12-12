#!/bin/bash
#SBATCH --job-name=p9_jhu_search
#SBATCH --partition=community,community_short,cpu
#SBATCH --qos=hpc_core
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/jhu_search_%j.out
#SBATCH --error=logs/jhu_search_%j.err
set -eo pipefail
set -C
cd /mnt/scratch/user/chrsong/mp-factory
OUT=results/diagnostics/jhu_search_20261211
mkdir -p "$OUT"
for ROOT in CancerVerse/CancerVerse CancerVerse_dbox JHU_data_radiologist_corrected /mnt/scratch/user/chrsong/CancerVerse_data; do
  if [ -d "$ROOT" ]; then
    printf 'Searching %s\n' "$ROOT"
    find -L "$ROOT" -type f \( -name 'ct.nii.gz' -o -name 'img.nii.gz' -o -name 'BDMAP_002421*.nii.gz' \) -print | rg 'BDMAP_002421(13|14|15|16|31|32|33|34|35|36)(/|\.nii|_ct\.nii)' || true
  else
    printf 'Unavailable root: %s\n' "$ROOT"
  fi
done > "$OUT/candidates.txt"
