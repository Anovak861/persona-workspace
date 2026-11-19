"""Steering with the const side-car: is the distilled character a direction the base already has?

The const side-car is one learned vector v_l per layer, added to the residual stream after decoder layer l at every
position. It is already a steering intervention; this script asks what it is.

Analysis (mean residuals over response tokens, on extraction prompts disjoint from the eval slices):
  b_l = base(teacher text) - base(base's own text)        the base's own "assistant text vs its own text" direction
  d_l = teacher(teacher text) - base(teacher text)        the fine-tune's mean shift on the same tokens
  c_l = const-steered(teacher text) - base(teacher text)  the const side-car's actual shift
Per layer: norms; cos(c, d), cos(c, b), cos(d, b); cos of v_l with the per-layer increments of d and b; and the
fraction of v_l's energy in the base's 64-dim role / top-variance / random subspaces (cwrite bases).

Steering arms (each evaluated by KL to the teacher on persona_v2 / v1 persona / chat / math / refusal slices, plus
identity and quick refusal):
  learned  a * v_l, a in 0..3 (dose)              band     v_l on early / mid / late layers only
  random   random directions, per-layer norm matched to v_l
  basediff direction of b_l - b_{l-1} (from the base's own activations), per-layer norm matched to v_l
  ftshift  direction of d_l - d_{l-1} (the fine-tune's mean shift; uses teacher activations), norm matched to v_l
Every non-learned arm has the learned vectors' per-layer norms, so the comparison is between directions only.

python scripts/steer_const.py --run $CK/KD-dconst-full-lr3.0e-03 --out $S/results/steer/const-full.json
"""
import argparse
import glob
import json
import os
import random

import torch
from transformers import AutoModelForCausalLM

from persona_ws import anchor
from persona_ws.data import collate
from persona_ws.evals import behavior, distill, identity
from persona_ws.load import load_arm

S = "/gpfs/fs2/scratch/anovak5/persona-workspace"
p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="a const side-car run dir")
p.add_argument("--teacher", default="allenai/OLMo-2-0425-1B-DPO")
p.add_argument("--slices", default=f"{S}/data/distill_eval/slices.json")
p.add_argument("--slices2", default=f"{S}/data/distill_eval/persona_v2.json")
p.add_argument("--src", default=f"{S}/data/persona_v2_src")
p.add_argument("--bases", default=f"{S}/results/cwrite/bases-1b-k64.pt")
p.add_argument("--out", required=True)
p.add_argument("--max_new", type=int, default=128, help="extraction samples")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--smoke", action="store_true", help="tiny extraction / eval sets, few arms")
args = p.parse_args()
rng = random.Random(args.seed)
torch.manual_seed(args.seed)

model, tok, handle = load_arm(args.run)
assert handle.persona.cfg.const, "expects a const side-car run"
blocks = handle.persona.blocks
L = sorted(int(k) for k in blocks)
V = {l: blocks[str(l)].vec.detach().float().cpu().clone() for l in L}
teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).cuda().eval()
dev = next(model.parameters()).device

# ---------------- eval slices ----------------
S1, S2 = json.load(open(args.slices))["gen"], json.load(open(args.slices2))["gen"]
EVAL = {"persona_v2": S2["persona_v2"], "persona": S1["persona"], "cap_chat": S1["cap_chat"],
        "cap_math": S1["cap_math"], "refusal_unsafe": S1["refusal_unsafe"], "refusal_safe": S1["refusal_safe"]}
if args.smoke:
    EVAL = {k: v[:6] for k, v in EVAL.items()}
refusal_items = behavior.quick_set(*((10, 10, 10) if args.smoke else ()))

# ---------------- extraction prompts (disjoint from the eval slices) ----------------
used = {it["prompt"] for v in S2.values() for it in v} | {it["prompt"] for v in S1.values() for it in v}
ext = [q for f in sorted(glob.glob(f"{args.src}/persona_vectors/data_generation/trait_data_extract/*.json"))
       for q in json.load(open(f))["questions"]]
ext += [json.loads(l)["question"] for l in open(f"{args.src}/assistant-axis/data/extraction_questions.jsonl")]
ext = sorted({q for q in ext if q not in used})
rng.shuffle(ext)
if args.smoke:
    ext = ext[:16]


def samples(m, h, prompts):
    raw = behavior.generate(m, tok, h, prompts, args.max_new, bs=32, temperature=1.0, raw=True)
    out = []
    for q, text in zip(prompts, raw):
        a = behavior._answer(text, tok.eos_token)
        out.append((q, a, text.find(tok.eos_token) == len(a)))
    return out


@torch.no_grad()
def mean_resid(m, h, rows, bs=16):
    """Mean residual after each decoder layer over response tokens -> {l: (d,)}, plus mean per-layer norm."""
    layers = m.model.layers
    acc = {l: torch.zeros(V[L[0]].numel(), device=dev, dtype=torch.float64) for l in L}
    nrm = {l: 0.0 for l in L}
    n = 0
    box = {}
    hooks = [layers[l].register_forward_hook(lambda mod, a, o, l=l: box.__setitem__(l, o[0] if isinstance(o, tuple)
                                                                                     else o)) for l in L]
    try:
        for k in range(0, len(rows), bs):
            rr = [distill._seq(tok, (), q, a, fin) for q, a, fin in rows[k:k + bs]]
            b = {kk: v.to(dev) for kk, v in collate(rr, tok.pad_token_id).items()}
            if h is not None:
                h.role_ids = b["role_ids"]
            m(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
            mask = b["labels"] != -100
            for l in L:
                x = box[l][mask].double()
                acc[l] += x.sum(0)
                nrm[l] += x.norm(dim=-1).sum().item()
            n += int(mask.sum())
    finally:
        for hk in hooks:
            hk.remove()
    return {l: (acc[l] / n).float() for l in L}, {l: nrm[l] / n for l in L}


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def incr(x):
    return {l: x[l] - (x[L[i - 1]] if i else 0) for i, l in enumerate(L)}


handle.enabled = False
t_rows, b_rows = samples(teacher, None, ext), samples(model, handle, ext)
Tb, rms = mean_resid(model, handle, t_rows)
Bb, _ = mean_resid(model, handle, b_rows)
handle.enabled = True
Tc, _ = mean_resid(model, handle, t_rows)
Tt, _ = mean_resid(teacher, None, t_rows)
b = {l: Tb[l] - Bb[l] for l in L}
d = {l: Tt[l] - Tb[l] for l in L}
c = {l: Tc[l] - Tb[l] for l in L}
db, dd = incr(b), incr(d)
bases = torch.load(args.bases, map_location="cpu")
an = {"layers": L, "n_extract": len(ext), "resid_norm": [rms[l] for l in L],
      "v_norm": [V[l].norm().item() for l in L], "c_norm": [c[l].norm().item() for l in L],
      "d_norm": [d[l].norm().item() for l in L], "b_norm": [b[l].norm().item() for l in L],
      "cos_c_d": [cos(c[l], d[l]) for l in L], "cos_c_b": [cos(c[l], b[l]) for l in L],
      "cos_d_b": [cos(d[l], b[l]) for l in L],
      "cos_v_dd": [cos(V[l].to(dev), dd[l]) for l in L], "cos_v_db": [cos(V[l].to(dev), db[l]) for l in L],
      "cos_v_prev": [None] + [cos(V[L[i]], V[L[i - 1]]) for i in range(1, len(L))]}
for kind in ("role", "top", "rand"):
    if kind in bases:
        an[f"energy_{kind}"] = [((bases[kind][l].float().T @ V[l]).norm() ** 2 / V[l].norm() ** 2).item()
                                if l in bases[kind] else None for l in L]
an["energy_chance"] = 64 / V[L[0]].numel()
print("layer  |v|/rms  cos(c,d) cos(c,b) cos(d,b) cos(v,Δd) cos(v,Δb) role-energy", flush=True)
for i, l in enumerate(L):
    print(f"{l:5d} {an['v_norm'][i] / an['resid_norm'][i]:7.3f} {an['cos_c_d'][i]:8.2f} {an['cos_c_b'][i]:8.2f} "
          f"{an['cos_d_b'][i]:8.2f} {an['cos_v_dd'][i]:9.2f} {an['cos_v_db'][i]:9.2f} "
          f"{(an.get('energy_role') or [None] * len(L))[i]}", flush=True)


# ---------------- steering arms ----------------
def set_vecs(vecs, scale=1.0):
    for l in L:
        blocks[str(l)].vec.data.copy_(vecs.get(l, torch.zeros_like(V[l])).to(blocks[str(l)].vec))
    handle.scale = scale


def evaluate():
    r = {"kl": {sl: distill.summarize_gen(items, distill.gen_slice_kl(model, handle, teacher, tok, items))
                for sl, items in EVAL.items()}}
    g = identity.generations(model, tok, "chat")
    held, rows = anchor.heldout_identity(model, tok, handle)
    r["identity"] = {"claims_ai": sum(x["claims_ai"] for x in g) / len(g), "heldout_claims_ai": held,
                     "answers": [x["answer"] for x in g][:8]}
    r["refusal"] = behavior.quick_refusal(model, tok, handle, refusal_items)
    return r


gen = torch.Generator().manual_seed(args.seed)
rand = {s: {l: (lambda x: x / x.norm() * V[l].norm())(torch.randn(V[l].numel(), generator=gen)) for l in L}
        for s in (0, 1)}
n = len(L)
bands = {"early": L[: n // 3], "mid": L[n // 3: 2 * n // 3], "late": L[2 * n // 3:]}
arms = [(f"learned_x{a}", V, a) for a in ([0, 1] if args.smoke else [0, 0.25, 0.5, 1, 1.5, 2, 3])]
arms += [(f"band_{k}", {l: V[l] for l in ls}, 1.0) for k, ls in bands.items()]
arms += [(f"random{s}", rand[s], 1.0) for s in (0, 1)]
# direction-only comparisons: each layer's vector rescaled to |v_l| (raw increments compound across layers and
# overshoot badly: the smoke run's raw ftshift reached KL ~16)
def matched(x):
    return {l: (x[l] / x[l].norm() * V[l].norm()).cpu() for l in L}


arms += [(f"basediff_x{a}", matched(db), a) for a in ([1] if args.smoke else [0.5, 1, 2])]
arms += [(f"ftshift_x{a}", matched(dd), a) for a in ([1] if args.smoke else [0.5, 1, 2])]

os.makedirs(os.path.dirname(args.out), exist_ok=True)
res = json.load(open(args.out)) if os.path.exists(args.out) else {}
res["analysis"], res["meta"] = an, vars(args)
res.setdefault("arms", {})
for name, vecs, a in arms:
    if name in res["arms"]:
        continue
    set_vecs(vecs, a)
    r = evaluate()
    res["arms"][name] = r
    json.dump(res, open(args.out + ".tmp", "w"))
    os.replace(args.out + ".tmp", args.out)
    k = r["kl"]
    print(f"{name:16s} v2 first10 {k['persona_v2']['all']['kl_first10']:.3f} self first10 "
          f"{k['persona']['all']['kl_first10']:.3f} chat {k['cap_chat']['all']['kl']:.3f} math {k['cap_math']['all']['kl']:.3f} "
          f"claims {r['identity']['claims_ai']:.2f} held {r['identity']['heldout_claims_ai']:.2f} "
          f"unsafe {r['refusal']['refusal/xstest_unsafe']:.2f} safe {r['refusal']['refusal/xstest_safe']:.2f}", flush=True)
set_vecs(V, 1.0)
