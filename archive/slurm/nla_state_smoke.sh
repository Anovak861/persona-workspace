#!/bin/bash
# Smoke: base NLA regression (existing smoke data) + state NLA pipeline on D4c with both label prompts (tiny).
set -euo pipefail
S=/gpfs/fs2/scratch/anovak5/persona-workspace
PY=$S/env/bin/python
O=$S/nla/smoke; Q=$S/nla/smoke-state
rm -rf $O/ar_sft $O/av_sft $O/rl $Q
$PY scripts/nla_train.py ar_sft --data $O --out $O/ar_sft --bs 16 --eval_every 3
$PY scripts/nla_train.py av_sft --data $O --out $O/av_sft --bs 16 --micro 8 --eval_every 3
$PY scripts/nla_train.py rl --data $O --av $O/av_sft --ar $O/ar_sft --out $O/rl --steps 2 --prompts 4 --group 4 --micro 8 --eval_every 2 --save_every 2
$PY scripts/nla_data.py extract --out $Q --module $S/ckpt/D4c-sidecarS1-dpo-150k-lr5e-5 --n_web 20 --n_chat 50 --n_pref 30 --min_pos 24 --splits 100 100 200 100
for t in persona generic; do
  $PY scripts/nla_data.py explain --out $Q --prompt $t --tag $t --bs 50
  $PY scripts/nla_train.py ar_sft --data $Q --expl_tag $t --out $Q/ar_sft-$t --bs 16 --eval_every 3
  $PY scripts/nla_train.py av_sft --data $Q --expl_tag $t --out $Q/av_sft-$t --bs 16 --micro 8 --eval_every 3
  $PY scripts/nla_train.py rl --data $Q --expl_tag $t --av $Q/av_sft-$t --ar $Q/ar_sft-$t --out $Q/rl-$t --steps 2 --prompts 4 --group 4 --micro 8 --eval_every 2 --save_every 2
done
$PY -c "import json;i=json.load(open('$Q/info.json'));print({k:v for k,v in i.items() if k!='mean'})"
head -c 1500 $Q/eval-expl-persona-0.jsonl
