#!/bin/bash
# Memory check at full batch sizes (bs 64, micro 16) on the smoke data, plus a short RL run; base and state NLAs.
set -euo pipefail
S=/gpfs/fs2/scratch/anovak5/persona-workspace; PY=$S/env/bin/python
O=$S/nla/smoke; Q=$S/nla/smoke-state
rm -rf $O/ar_sft $O/av_sft $O/rl $Q/ar_sft-persona $Q/av_sft-persona $Q/rl-persona
$PY scripts/nla_train.py ar_sft --data $O --out $O/ar_sft --eval_every 1
$PY scripts/nla_train.py av_sft --data $O --out $O/av_sft --eval_every 1
$PY scripts/nla_train.py rl --data $O --av $O/av_sft --ar $O/ar_sft --out $O/rl --steps 2 --eval_every 2 --save_every 2
$PY scripts/nla_train.py ar_sft --data $Q --expl_tag persona --out $Q/ar_sft-persona --eval_every 1
$PY scripts/nla_train.py av_sft --data $Q --expl_tag persona --out $Q/av_sft-persona --eval_every 1
nvidia-smi --query-gpu=name,memory.total --format=csv
