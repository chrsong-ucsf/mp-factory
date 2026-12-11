#!/bin/bash
#SBATCH --partition=community
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=audit_p10_csv
#SBATCH --chdir=/mnt/scratch/user/chrsong/mp-factory
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/audit_p10_csv_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/audit_p10_csv_%j.err

set -eo pipefail
module load CBI miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory

python3 - << 'PYEOF'
import sys, gc, shutil, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "/mnt/scratch/user/chrsong/mp-factory")
from code.project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset

base = Path("/mnt/scratch/user/chrsong/mp-factory")
csv_path = base / "results/project10/manifests/registration_log.csv"
shutil.copy2(csv_path, csv_path.with_suffix(".csv.audit_bak2"))
df = pd.read_csv(csv_path)

ds = MultiphasePairedDataset(
    registration_csv=str(csv_path),
    base_dir=str(base),
    mask_dir=str(base / "results/totalseg_gi_masks"),
    totalseg_task="total"
)

def check_idx(i):
    try:
        _ = ds[i]
        return None
    except Exception as e:
        return (i, str(e).splitlines()[0])
    finally:
        gc.collect()

with ProcessPoolExecutor(max_workers=2) as ex:
    results = list(ex.map(check_idx, range(len(df))))

bad = [r for r in results if r is not None]
for idx, msg in bad:
    print(f"Bad index {idx}: {msg}")

df_clean = df.drop(index=[idx for idx, _ in bad]).reset_index(drop=True)
df_clean.to_csv(csv_path, index=False)
print(f"\nDone: {len(df_clean)} valid pairs saved to registration_log.csv (dropped {len(bad)}).")
PYEOF
