#!/bin/bash
# NLA pipeline smoke test on the 100-doc smoke data (all three training stages, tiny)
set -euo pipefail
O=/gpfs/fs2/scratch/anovak5/persona-workspace/nla/smoke
PY="/gpfs/fs2/scratch/anovak5/persona-workspace/env/bin/python scripts/nla_train.py"
$PY ar_sft --data $O --out $O/ar_sft --bs 16 --eval_every 3
$PY av_sft --data $O --out $O/av_sft --bs 16 --micro 8 --eval_every 3
$PY rl --data $O --av $O/av_sft --ar $O/ar_sft --out $O/rl --steps 4 --prompts 4 --group 4 --micro 8 --eval_every 2 --save_every 2
