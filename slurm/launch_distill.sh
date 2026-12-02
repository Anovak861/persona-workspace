#!/bin/bash
# Distillation experiments on OLMo-2-0425-1B (README.md; NOTEBOOK.md from "Distillation capacity ladder" on).
# Each section submits its own dependency chain.
# usage: bash slurm/launch_distill.sh <section>
#   distill  capacity ladder: side-cars of d_side const/1/4/16/64/256 distilled from OLMo-2 1B DPO on 100k Tulu
#            examples (two lrs), plus the same with persona examples held out; module checkpoints during training;
#            per-slice KL / identity / refusal at every checkpoint, and base / frame / teacher references
#   pv2      re-score the ladder on the persona_v2 slice (make_persona_v2.py), KL only
#   steer    const side-car vectors as steering: dose, layer bands, matched-norm controls (steer_const.py)
#   ksub     fixed directions, learned coefficients: const side-car vectors restricted to k base-derived
#            directions per layer (role / top-variance / random, k 1/4/16/64), distilled as in the ladder.
#            Needs the bases from make_write_bases.py in results/cwrite/.
set -euo pipefail
export PATH=/sfw/rhel9-x86_64/slurm/current/bin:$PATH
cd $HOME/persona-workspace
S=/gpfs/fs2/scratch/anovak5/persona-workspace CK=/gpfs/fs2/scratch/anovak5/persona-workspace/ckpt
D=$S/data R=$S/results
sb() { sbatch --parsable "$@"; }   # sb [sbatch opts] slurm/<file>.sbatch args

case $1 in
distill)
    O=$R/distill; DD=$D/distill_eval; mkdir -p $O $DD
    PG="--partition=preempt --exclude=bhg0045,bhg0046,bhg0047,bhg0048 --requeue"
    sl=$(sb --job-name=pws-dist-slices $PG --gres=gpu:1 --mem=96G --time=03:00:00 slurm/py.sbatch \
        scripts/make_distill_evals.py --out $DD/slices.json)
    sb --job-name=pws-dist-ref $PG --gres=gpu:1 --mem=96G --time=06:00:00 --dependency=afterok:$sl slurm/py.sbatch \
        scripts/eval_distill.py --slices $DD/slices.json --out_dir $O --arm teacher --arm base --arm frame:sys \
        --arm frame:fewshot
    CKS="10 20 40 70 100 150 200 300 400 500 600 700"   # 781 optimizer steps at 100k examples, batch 128
    lr_of() { case $1 in const) echo 1e-3 ;; *) $S/env/bin/python -c "print(f'{2e-4*(256/$1)**0.5:.1e}')" ;; esac; }
    for d in const 1 4 16 64 256; do
        lr=$(lr_of $d)
        size=$([ $d = const ] && echo "--sc_const" || echo "--d_side $d")
        lrs="$lr $($S/env/bin/python -c "print(f'{3*$lr:.1e}')")"
        for v in full:$lr full:${lrs#* } nopersona:$lr; do
            kind=${v%%:*} l=${v#*:}
            n=KD-d$d-$kind-lr$l
            extra=$([ $kind = nopersona ] && echo "--exclude_persona" || true)
            j=$(sb --job-name=pws-kd-d$d-$kind $PG --gres=gpu:2 --mem=200G --cpus-per-task=16 --time=08:00:00 \
                slurm/train_sft.sbatch --arm sidecar $size --lr $l --teacher allenai/OLMo-2-0425-1B-DPO $extra \
                --n_train 100000 --bs 4 --grad_accum 16 --eval_every 50 --ckpt_at $CKS --state_every 50 --name $n)
            sb --job-name=pws-kd-eval $PG --gres=gpu:1 --mem=96G --time=08:00:00 --dependency=afterok:$j:$sl \
                slurm/py.sbatch scripts/eval_distill.py --slices $DD/slices.json --out_dir $O --arm $CK/$n >/dev/null
            echo "$n $j"
        done
    done ;;
pv2)  # re-score the ladder on persona_v2 (ordinary prompts where the character shows; KL only, every checkpoint)
    # needs the four source repos cloned into $D/persona_v2_src (see scripts/make_persona_v2.py)
    O=$R/distill_pv2; DD=$D/distill_eval; mkdir -p $O $DD
    PG="--partition=preempt --exclude=bhg0045,bhg0046,bhg0047,bhg0048 --requeue"
    sl=$(sb --job-name=pws-pv2-slice $PG --gres=gpu:1 --mem=96G --time=02:00:00 slurm/py.sbatch \
        scripts/make_persona_v2.py --src $D/persona_v2_src --out $DD/persona_v2.json)
    E="slurm/py.sbatch scripts/eval_distill.py --slices $DD/persona_v2.json --out_dir $O --gen_only"
    sb --job-name=pws-pv2-ref $PG --gres=gpu:1 --mem=96G --time=03:00:00 --dependency=afterok:$sl $E \
        --arm teacher --arm base --arm frame:sys --arm frame:fewshot
    for d in const 1 4 16 64 256; do
        arms=$(for r in $CK/KD-d$d-*; do printf -- "--arm %s " $r; done)
        echo "d$d $(sb --job-name=pws-pv2-d$d $PG --gres=gpu:1 --mem=96G --time=06:00:00 --dependency=afterok:$sl \
            $E $arms)"
    done ;;
ksub)  # fixed directions, learned coefficients: the const side-car with each layer's vector restricted to k fixed
    # base-derived directions (cwrite bases: v2 role PCs / base top-variance PCs / random), same distill recipe as the
    # ladder; plus a free const run at the same lr. KS, KINDS, LR env override. Evals: v1 slices and persona_v2.
    O=$R/ksub; DD=$D/distill_eval; WB=$R/cwrite/bases-1b-k64.pt; mkdir -p $O $O/pv2
    PG="--partition=preempt --exclude=bhg0045,bhg0046,bhg0047,bhg0048 --requeue"
    LR=${LR:-1e-2}
    runs="free:--sc_const"
    for kind in ${KINDS:-role top rand}; do for k in ${KS:-1 4 16 64}; do
        runs="$runs $kind-k$k:--sc_const--write_basis=$WB--write_kind=$kind--write_k=$k"; done; done
    for r in $runs; do
        tag=${r%%:*} n=KDsub-${r%%:*}-lr$LR flags=$(echo ${r#*:} | sed 's/--/ --/g; s/=/ /g')
        [ $tag = free ] && n=KD-dconst-full-lr$LR
        j=$(sb --job-name=pws-ksub-$tag $PG --gres=gpu:2 --mem=200G --cpus-per-task=16 --time=08:00:00 \
            slurm/train_sft.sbatch --arm sidecar $flags --lr $LR --teacher allenai/OLMo-2-0425-1B-DPO \
            --n_train 100000 --bs 4 --grad_accum 16 --eval_every 50 --ckpt_at 100 300 --state_every 50 --name $n)
        sb --job-name=pws-ksub-eval $PG --gres=gpu:1 --mem=96G --time=04:00:00 --dependency=afterok:$j \
            slurm/py.sbatch scripts/eval_distill.py --slices $DD/slices.json --out_dir $O --arm $CK/$n >/dev/null
        sb --job-name=pws-ksub-pv2 $PG --gres=gpu:1 --mem=96G --time=04:00:00 --dependency=afterok:$j \
            slurm/py.sbatch scripts/eval_distill.py --slices $DD/persona_v2.json --out_dir $O/pv2 --gen_only \
            --arm $CK/$n >/dev/null
        echo "$n $j"
    done ;;
steer)  # const side-car as steering vectors: dose, layer bands, matched-norm random / base-derived / fine-tune-shift
    O=$R/steer; mkdir -p $O
    PG="--partition=preempt --exclude=bhg0045,bhg0046,bhg0047,bhg0048 --requeue"
    for n in KD-dconst-full-lr3.0e-03 KD-dconst-nopersona-lr1e-3; do
        echo "$n $(sb --job-name=pws-steer $PG --gres=gpu:1 --mem=96G --time=04:00:00 slurm/py.sbatch \
            scripts/steer_const.py --run $CK/$n --out $O/$n.json)"
    done ;;
*) echo "unknown section $1"; exit 1 ;;
esac
