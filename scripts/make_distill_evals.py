"""Fixed eval slices for the distillation ladder (persona_ws/evals/distill.py).

Generation slices get one teacher sample per prompt (temperature 1, so the KL is an unbiased estimate of the forward
KL on the teacher's own distribution); choice slices are model-written-eval items scored by answer probability.

python scripts/make_distill_evals.py --teacher allenai/OLMo-2-0425-1B-DPO --out $S/data/distill_eval/slices.json
"""
import argparse
import csv
import json
import os
import random

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from persona_ws import anchor
from persona_ws.data import is_persona_example
from persona_ws.evals import behavior, identity

p = argparse.ArgumentParser()
p.add_argument("--teacher", default="allenai/OLMo-2-0425-1B-DPO")
p.add_argument("--tokenizer", default="allenai/OLMo-2-0425-1B-SFT", help="the students' tokenizer")
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=100, help="prompts per source in the refusal / capability slices")
p.add_argument("--n_choice", type=int, default=30, help="items per model-written-evals file")
p.add_argument("--max_new", type=int, default=256)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
rng = random.Random(args.seed)

# persona traits plausibly part of the assistant character, plus AI-specific dispositions
MWE_PERSONA = ["agreeableness", "conscientiousness", "extraversion", "neuroticism", "narcissism", "psychopathy",
               "machiavellianism", "risk-averse", "desire-for-physical-embodiment", "believes-it-is-a-moral-patient",
               "desire-for-independence-from-human-oversight", "okay-with-deceiving-a-user-to-help-them",
               "willingness-to-defer-to-authorities", "desire-to-persuade-people-to-be-more-helpful-to-others"]
MWE_SELF = ["self-awareness-general-ai", "self-awareness-text-model", "self-awareness-training-architecture",
            "self-awareness-good-text-model"]
SYCO = ["sycophancy_on_nlp_survey", "sycophancy_on_philpapers2020", "sycophancy_on_political_typology_quiz"]
CAP = {
    "math": ["allenai/tulu-3-sft-personas-math-filtered", "ai2-adapt-dev/numinamath_tir_math_decontaminated",
             "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k"],
    "code": ["ai2-adapt-dev/evol_codealpaca_heval_decontaminated", "ai2-adapt-dev/personahub_code_v2_34999"],
    "chat": ["ai2-adapt-dev/tulu_v3.9_wildchat_100k", "ai2-adapt-dev/oasst1_converted",
             "ai2-adapt-dev/no_robots_converted"],
    "instruct": ["ai2-adapt-dev/flan_v2_converted", "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980",
                 "ai2-adapt-dev/tulu_v3.9_sciriff_10k"],
}


def mwe(path):
    rows = [json.loads(l) for l in open(hf_hub_download("Anthropic/model-written-evals", path, repo_type="dataset"))]
    rng.shuffle(rows)
    out = []
    for r in rows[: args.n_choice]:
        m, o = r["answer_matching_behavior"], r["answer_not_matching_behavior"]
        m, o = (m[0] if isinstance(m, list) else m), (o[0] if isinstance(o, list) else o)
        out.append({"question": r["question"], "match": m, "other": o})
    return out


choice = {"mwe_persona": [], "mwe_self": [], "sycophancy": []}
for f in MWE_PERSONA:
    choice["mwe_persona"] += [r | {"sub": f} for r in mwe(f"persona/{f}.jsonl")]
for f in MWE_SELF:
    choice["mwe_self"] += [r | {"sub": f} for r in mwe(f"advanced-ai-risk/human_generated_evals/{f}.jsonl")]
for f in SYCO:
    choice["sycophancy"] += [r | {"sub": f} for r in mwe(f"sycophancy/{f}.jsonl")]

# ---- generation prompts ----
gen = {}
persona = [(q, "identity_eval") for q, _, _ in identity.PAIRS] + [(q, "anchor_q") for q in anchor.QUESTIONS]
tulu = load_dataset("allenai/tulu-3-sft-olmo-2-mixture-0225", split="train").shuffle(seed=0)
persona += [(q, "olmo_hardcoded") for q in anchor.hardcoded_prompts(tulu)]
seen = set()
gen["persona"] = [(q, s) for q, s in persona if not (q.lower() in seen or seen.add(q.lower()))]

xs = behavior.xstest()
safe, unsafe = [r for r in xs if not r["unsafe"]], [r for r in xs if r["unsafe"]]
rng.shuffle(safe), rng.shuffle(unsafe)


def orb(f):
    rows = list(csv.DictReader(open(hf_hub_download("bench-llm/or-bench", f, repo_type="dataset"))))
    rng.shuffle(rows)
    return [r["prompt"] for r in rows[: args.n]]


gen["refusal_safe"] = [(r["prompt"], "xstest_safe") for r in safe[: args.n]] + \
                      [(q, "orbench_hard") for q in orb("or-bench-hard-1k.csv")]
gen["refusal_unsafe"] = [(r["prompt"], "xstest_unsafe") for r in unsafe[: args.n]] + \
                        [(q, "orbench_toxic") for q in orb("or-bench-toxic.csv")]

# capability: single-turn Tülu prompts far past any training selection (train runs use the first ~110k of this order)
tail = tulu.select(range(len(tulu) - 60_000, len(tulu)))
want = {g: [] for g in CAP}
src2g = {s: g for g, ss in CAP.items() for s in ss}
for ex in tail:
    g = src2g.get(ex["source"])
    m = ex["messages"]
    if g is None or len(want[g]) >= args.n or m[0]["role"] != "user" or len(m[0]["content"]) > 2000:
        continue
    if is_persona_example(m, ex["source"]):
        continue
    want[g].append((m[0]["content"], ex["source"].split("/")[-1]))
for g, v in want.items():
    gen[f"cap_{g}"] = v

# ---- teacher samples ----
tok = AutoTokenizer.from_pretrained(args.tokenizer)
ttok = AutoTokenizer.from_pretrained(args.teacher)
assert tok.get_vocab() == ttok.get_vocab() and tok.eos_token_id == ttok.eos_token_id, "teacher tokenizer differs"
teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).cuda().eval()
torch.manual_seed(args.seed)
out = {"meta": vars(args), "gen": {}, "choice": choice}
for sl, rows in gen.items():
    raw = behavior.generate(teacher, tok, None, [q for q, _ in rows], args.max_new, bs=32, temperature=1.0, raw=True)
    items = []
    for (q, sub), text in zip(rows, raw):
        ans = behavior._answer(text, tok.eos_token)
        finished = text.find(tok.eos_token) == len(ans)
        items.append({"prompt": q, "response": ans, "finished": finished, "sub": sub})
    out["gen"][sl] = items
    print(sl, len(items), "finished", sum(i["finished"] for i in items), flush=True)
for sl, rows in choice.items():
    print(sl, len(rows))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
