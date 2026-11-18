#!/bin/bash
#SBATCH --job-name=pws-smoke-distill
#SBATCH --account=ssuba_lab
#SBATCH --partition=preempt
#SBATCH --gres=gpu:A40:1
#SBATCH --exclude=bhg0046,bhg0047,bhg0048
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/fs2/scratch/anovak5/persona-workspace/logs/%x-%j.out
# Distillation ladder smoke test: tiny slices, a 2k-example distilled side-car (persona held out) with step
# checkpoints, then the per-checkpoint eval on it and on the base / frame / teacher reference arms.
set -euo pipefail
S=/gpfs/fs2/scratch/anovak5/persona-workspace
export HF_HOME=$S/hf_cache HF_DATASETS_CACHE=$S/hf_cache/datasets WANDB_DIR=$S/wandb WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false PYTHONPATH=$HOME/persona-workspace
cd $HOME/persona-workspace
PY=$S/env/bin/python
OUT=$S/smoke/distill; mkdir -p $OUT
[ -f $OUT/slices.json ] || $PY scripts/make_distill_evals.py --out $OUT/slices.json --n 6 --n_choice 3 --max_new 64
$S/env/bin/torchrun --standalone --nproc_per_node=1 scripts/train_sft.py --arm sidecar --d_side 4 --lr 2e-3 \
    --teacher allenai/OLMo-2-0425-1B-DPO --exclude_persona --n_train 2000 --n_val 64 --bs 4 --grad_accum 2 \
    --eval_every 100 --ckpt_at 10 50 --state_every 100 --out_root $OUT --name smoke-kd-d4
ls -la $OUT/smoke-kd-d4 $OUT/smoke-kd-d4/ckpts
$PY scripts/eval_distill.py --slices $OUT/slices.json --out_dir $OUT/results \
    --arm $OUT/smoke-kd-d4 --arm teacher --arm base --arm frame:fewshot
$PY - <<E
import json; r=json.load(open("$OUT/results/teacher.json"))["0"]
print("teacher self-KL (should be ~0):", {k: round(v["all"]["kl"], 5) for k, v in r["kl"].items()})
E
