#!/bin/bash
#SBATCH --job-name=p10_residual_smoke
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --chdir=/mnt/scratch/user/chrsong/mp-factory
#SBATCH --output=/mnt/scratch/user/chrsong/mp-factory/logs/p10_residual_smoke_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/mp-factory/logs/p10_residual_smoke_%j.err
set -eo pipefail
module load CBI miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD/code:${PYTHONPATH:-}"
python - <<'PY'
import torch
from project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset
from project10.training.train_ncct_residual import NCCTResidualNet, masked_residual_loss
ds = MultiphasePairedDataset(registration_csv="results/project10/manifests/registration_log_audited.csv",
    base_dir=".", mask_dir="results/totalseg_gi_masks", totalseg_task="total")
index = ds.df.index[ds.df.audit_status == "scored"][0]
sample = ds[index]
net = NCCTResidualNet().cuda()
source = sample["ncct"][None].cuda()
target = sample["target"][None].cuda()
mask = sample["mask"][None].cuda()
support = sample["target_support"][None].cuda()
out = net(source, mask, sample["phase_id"][None].cuda())
assert torch.equal(out, source), "zero-initialized residual did not preserve input"
loss = masked_residual_loss(out, target, support, mask)
assert torch.isfinite(loss)
loss.backward()
print("Dataset and masked backward pass successful", float(loss))
PY
