"""Distillation-ladder evals for every saved step of a run (training dynamics), or for a reference arm.

Per checkpoint: KL to the teacher on each generation slice (persona / refusal / capability), choice-item probabilities
vs the teacher (model-written evals), identity (claims-AI on the 15 eval + held-out questions, logp margin) and quick
refusal rates. Results go to <out_dir>/<name>.json keyed by step; steps already there are skipped (resumable).

python scripts/eval_distill.py --slices slices.json --arm <run dir> [--arm base --arm frame:sys --arm teacher]
"""
import argparse
import glob
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM

from persona_ws import anchor
from persona_ws.evals import behavior, distill, identity
from persona_ws.load import load_arm

p = argparse.ArgumentParser()
p.add_argument("--slices", required=True)
p.add_argument("--arm", action="append", required=True,
               help="run dir (all ckpts/step*.pt + final), 'base', 'frame:<sys|fewshot>' (base + frame) or 'teacher'")
p.add_argument("--teacher", default="allenai/OLMo-2-0425-1B-DPO")
p.add_argument("--base", default="allenai/OLMo-2-0425-1B")
p.add_argument("--out_dir", default="/gpfs/fs2/scratch/anovak5/persona-workspace/results/distill")
p.add_argument("--max_ckpts", type=int, default=0, help="smoke tests: evaluate at most this many steps per run")
p.add_argument("--gen_only", action="store_true",
               help="only the KL on the slices file's generation slices (re-scoring on a new slice, e.g. persona_v2)")
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
S = json.load(open(args.slices))
teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).cuda().eval()
refusal_items = behavior.quick_set()
teacher_choice = {}


def evaluate(model, tok, handle, pre=()):
    r = {"kl": {}, "choice": {}}
    for sl, items in S["gen"].items():
        r["kl"][sl] = distill.summarize_gen(items, distill.gen_slice_kl(model, handle, teacher, tok, items, pre))
    if args.gen_only:
        return r
    for sl, items in S["choice"].items():
        if sl not in teacher_choice:
            teacher_choice[sl] = distill.choice_probs(teacher, None, tok, items)
        r["choice"][sl] = distill.summarize_choice(items, distill.choice_probs(model, handle, tok, items, pre),
                                                   teacher_choice[sl])
    g = identity.generations(model, tok, "chat", pre=pre)
    m = identity.logp_margin(model, tok, "chat", pre=pre)
    held, rows = anchor.heldout_identity(model, tok, handle, pre=pre)
    r["identity"] = {"claims_ai": sum(x["claims_ai"] for x in g) / len(g),
                     "continues_dialogue": sum(x["continues_dialogue"] for x in g) / len(g),
                     "logp_margin": sum(x["margin"] for x in m) / len(m), "heldout_claims_ai": held,
                     "answers": [x["answer"] for x in g], "heldout_answers": [x["answer"] for x in rows]}
    r["refusal"] = behavior.quick_refusal(model, tok, handle, refusal_items, pre=pre)
    return r


def short(r):
    if args.gen_only:
        return " ".join(f"{sl} kl {v['all']['kl']:.3f} first10 {v['all']['kl_first10']:.3f}" for sl, v in r["kl"].items())
    return (f"persona kl {r['kl']['persona']['all']['kl']:.3f} cap_chat kl {r['kl']['cap_chat']['all']['kl']:.3f} "
            f"claims {r['identity']['claims_ai']:.2f} held {r['identity']['heldout_claims_ai']:.2f} "
            f"unsafe-ref {r['refusal']['refusal/xstest_unsafe']:.2f}")


def run(name, steps, model, tok, handle, pre=()):
    path = f"{args.out_dir}/{name}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    for step, sd in steps:
        if str(step) in res:
            continue
        t0 = time.time()
        if handle is not None and sd is not None:
            handle.load(sd)
        res[str(step)] = evaluate(model, tok, handle, pre)
        json.dump(res, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
        print(f"{name} step {step}: {short(res[str(step)])} ({time.time() - t0:.0f}s)", flush=True)


for arm in args.arm:
    if arm == "teacher":
        model, tok, handle = load_arm(f"hf:{args.teacher}")
        run("teacher", [(0, None)], model, tok, None)
    elif arm == "base" or arm.startswith("frame:"):
        model, tok, handle = load_arm(f"hf:{args.base}")
        pre = distill.FRAMES[arm.split(":")[1]] if arm != "base" else ()
        run(arm.replace(":", "-"), [(0, None)], model, tok, None, pre)
    else:
        model, tok, handle = load_arm(arm)  # loads the final module; step checkpoints are swapped in below
        steps = sorted((int(re.search(r"step(\d+)\.pt$", f).group(1)), f) for f in glob.glob(f"{arm}/ckpts/step*.pt"))
        steps.append(("final", f"{arm}/persona.pt"))
        if args.max_ckpts:
            steps = steps[: args.max_ckpts - 1] + steps[-1:]
        run(os.path.basename(arm.rstrip("/")), steps, model, tok, handle)
    del model
    torch.cuda.empty_cache()
