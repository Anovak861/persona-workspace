"""NLA data for the frozen OLMo-2 1B base (Natural Language Autoencoders, Anthropic 2026; recipe adapted from
github.com/kitft/natural_language_autoencoders, with a local Qwen2.5-7B-Instruct in place of the Claude API).

Stage "extract" (1 GPU):
  python scripts/nla_data.py extract --out <dir> [--n_web 20000 --n_chat 20000 --per_doc 5 --layer 10]
  Corpus: half FineWeb-edu (sample-10BT, streamed), half Tulu-3 SFT conversations rendered with the OLMo chat
  template (the format of every persona probe in this repo). The base (no module) is run over each document
  (<= 512 tokens); per_doc positions >= 50 are sampled; the raw residual after layer `layer` is stored (fp16) with the
  decoded prefix (last <= 384 tokens, special tokens kept). Splits: av_sft / ar_sft / rl / eval.
Stage "explain" (1 GPU per shard):
  python scripts/nla_data.py explain --out <dir> --shard i --n_shards n
  Qwen2.5-7B-Instruct writes the warm-start explanation of each prefix in av_sft / ar_sft / eval with the reference
  repo's stage-2 instruction (features the model would use to predict the next token, ~80-100 words).
"""
import argparse
import json
import os
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("stage", choices=["extract", "explain"])
p.add_argument("--out", required=True)
p.add_argument("--model", default="allenai/OLMo-2-0425-1B")
p.add_argument("--layer", type=int, default=10, help="residual after this decoder layer (hidden_states[layer+1])")
p.add_argument("--n_web", type=int, default=20000)
p.add_argument("--n_chat", type=int, default=20000)
p.add_argument("--per_doc", type=int, default=5)
p.add_argument("--max_tokens", type=int, default=512)
p.add_argument("--min_pos", type=int, default=50)
p.add_argument("--splits", type=int, nargs=4, default=[30000, 30000, 138000, 2000], help="av_sft ar_sft rl eval")
p.add_argument("--explainer", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--shard", type=int, default=0)
p.add_argument("--n_shards", type=int, default=1)
p.add_argument("--bs", type=int, default=96)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

INSTRUCTION = """A language model needs to predict what text comes next after a snippet which will be presented to you shortly. Identify the 2-3 most important features it would use for this prediction.
Focus on what the language model must be "thinking about" at the point where the provided text ends. You should not need to reference the fact that the text is truncated/incomplete/a prefix: the language model is causal, so only sees the prefix to what it predicts and this is implicit.
Order features by what is most important for predicting the next tokens. Each feature should consist of a concise ~10-20 word description. Feel free to include specific textual examples inline.

Feature types to consider (as inspiration, not a rigid checklist):
- Syntactic/structural constraints: "unclosed parenthesis requires matching close"
- Immediate semantic expectations: "list promised three items but only two given"
- Stylistic/register patterns: "formal academic tone maintained throughout"
- Narrative/argumentative momentum: "thesis stated, supporting evidence now expected"
- Domain/genre signals: "medical case history following SOAP format"
- Repetition/continuation patterns: "same phrase structure repeating with variations"

The final feature must describe the very end of the presented sequence: its role, what it's part of, and immediate constraints on what follows.

Format — IMPORTANT: keep to ~80-100 words total and ALWAYS close the tag:
<analysis>
[first feature — include specific examples when relevant]
[second feature]
[final feature: the last token, its role, immediate constraints]
</analysis>

Text to analyze:

<begin_text>{text}<end_text>"""


def clean(t):
    """analysis body -> newline-separated feature paragraphs (as in the reference stage 2); None if malformed."""
    m = re.search(r"<analysis>(.*?)</analysis>", t, re.S)
    if not m:
        return None
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l).strip() for l in m.group(1).strip().split("\n")]
    lines = [l for l in lines if l]
    return "\n\n".join(lines) if 1 <= len(lines) <= 5 else None


if args.stage == "extract":
    from datasets import load_dataset

    from persona_ws.data import render

    tok = AutoTokenizer.from_pretrained(f"{args.model}-SFT")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    docs = []
    web = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for r in web:
        ids = [tok.bos_token_id] + tok(r["text"], add_special_tokens=False)["input_ids"][: args.max_tokens - 1]
        if len(ids) > args.min_pos + 10:
            docs.append(("web", ids))
        if len(docs) >= args.n_web:
            break
    chat = load_dataset("allenai/tulu-3-sft-olmo-2-mixture-0225", split="train").shuffle(seed=1)
    for r in chat:
        if any(m["role"] not in ("user", "assistant", "system") for m in r["messages"]):
            continue
        ids = render(r["messages"], tok)["input_ids"][: args.max_tokens]
        if len(ids) > args.min_pos + 10:
            docs.append(("chat", ids))
        if len(docs) >= args.n_web + args.n_chat:
            break
    rng = random.Random(0)
    acts, meta = [], []
    with torch.no_grad():
        for di, (src, ids) in enumerate(docs):
            pos = rng.sample(range(args.min_pos, len(ids)), min(args.per_doc, len(ids) - args.min_pos))
            h = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states[args.layer + 1][0]
            for q in pos:
                acts.append(h[q].half().cpu())
                meta.append({"doc": di, "src": src, "pos": q,
                             "text": tok.decode(ids[max(0, q + 1 - 384): q + 1], skip_special_tokens=False)})
            if di % 2000 == 0:
                print(f"{di}/{len(docs)} docs, {len(acts)} vectors", flush=True)
    A = torch.stack(acts)
    # split by document so no document's positions straddle splits
    order = list(range(len(docs)))
    rng.shuffle(order)
    rank = {d: i for i, d in enumerate(order)}
    idx = sorted(range(len(meta)), key=lambda i: (rank[meta[i]["doc"]], meta[i]["pos"]))
    names, bounds, s = ["av_sft", "ar_sft", "rl", "eval"], [], 0
    for n in args.splits:
        bounds.append((s, min(s + n, len(idx))))
        s += n
    norms = A.float().norm(dim=-1)
    for name, (a, b) in zip(names, bounds):
        ii = idx[a:b]
        torch.save({"acts": A[ii].clone(), "meta": [meta[i] for i in ii]}, f"{args.out}/{name}.pt")
        print(name, len(ii), flush=True)
    json.dump({"model": args.model, "layer": args.layer, "n_docs": len(docs), "n_vectors": len(meta),
               "norm_median": float(norms.median()), "norm_mean": float(norms.mean()),
               "mean": A.float().mean(0).tolist()}, open(f"{args.out}/info.json", "w"))
    print("norm median", float(norms.median()))

else:
    tok = AutoTokenizer.from_pretrained(args.explainer, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.explainer, dtype=torch.bfloat16).cuda().eval()
    for name in ("eval", "av_sft", "ar_sft"):
        D = torch.load(f"{args.out}/{name}.pt", weights_only=False)
        ii = list(range(len(D["meta"])))[args.shard:: args.n_shards]
        out_f = f"{args.out}/{name}-expl-{args.shard}.jsonl"
        done = set()
        if os.path.exists(out_f):
            done = {json.loads(l)["i"] for l in open(out_f)}
        ii = [i for i in ii if i not in done]
        with open(out_f, "a") as f:
            for b in range(0, len(ii), args.bs):
                chunk = ii[b: b + args.bs]
                prompts = [tok.apply_chat_template([{"role": "user", "content": INSTRUCTION.format(
                    text=D["meta"][i]["text"])}], tokenize=False, add_generation_prompt=True) for i in chunk]
                x = tok(prompts, return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    g = model.generate(**x, max_new_tokens=220, do_sample=True, temperature=1.0, top_p=1.0,
                                       pad_token_id=tok.pad_token_id)
                for i, t in zip(chunk, tok.batch_decode(g[:, x.input_ids.shape[1]:], skip_special_tokens=True)):
                    f.write(json.dumps({"i": i, "raw": t, "explanation": clean(t)}) + "\n")
                f.flush()
                print(name, b + len(chunk), "/", len(ii), flush=True)
