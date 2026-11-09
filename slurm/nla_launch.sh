#!/bin/bash
# Full NLA training on an nla_data.py output dir: ar_sft and av_sft in parallel (A100), then GRPO (H100, resumable).
# usage: bash slurm/nla_launch.sh <data_dir> [extra nla_train args for all stages]
set -euo pipefail
export PATH=/sfw/rhel9-x86_64/slurm/current/bin:$PATH
D=$1; shift
N=$(basename $D)
GPU="--partition=preempt --requeue --mem=128G"
A=$(sbatch --parsable $GPU --gres=gpu:A100:1 --time=12:00:00 --job-name=pws-nla-ar-$N slurm/py.sbatch scripts/nla_train.py ar_sft --data $D --out $D/ar_sft "$@")
V=$(sbatch --parsable $GPU --gres=gpu:A100:1 --time=12:00:00 --job-name=pws-nla-av-$N slurm/py.sbatch scripts/nla_train.py av_sft --data $D --out $D/av_sft "$@")
R=$(sbatch --parsable $GPU --gres=gpu:H100:1 --time=36:00:00 --dependency=afterok:$A:$V --job-name=pws-nla-rl-$N slurm/py.sbatch scripts/nla_train.py rl --data $D --av $D/av_sft --ar $D/ar_sft --out $D/rl "$@")
echo "ar_sft $A  av_sft $V  rl $R"
