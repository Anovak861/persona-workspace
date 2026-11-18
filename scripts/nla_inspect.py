"""Inspect a trained NLA: generate explanations for eval activations, pair them with the source text and the
teacher label, and test whether they are input-specific (does the AR's reconstruction from explanation i pick out
activation i among the others?).

python scripts/nla_inspect.py --data <nla data dir> --av <dir with model/ [adapter.pt]> --ar <dir with ar.pt> --out x.json
"""
import argparse
import glob
import json

import torch

from persona_ws.nla import AR, ARState, AV, nrm, unwrap

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--av", required=True)
p.add_argument("--ar", required=True)
p.add_argument("--out", required=True)
p.add_argument("--base", default="allenai/OLMo-2-0425-1B")
p.add_argument("--av_init", default="allenai/OLMo-2-0425-1B-DPO")
p.add_argument("--expl_tag", default="")
p.add_argument("--n", type=int, default=400)
p.add_argument("--max_new", type=int, default=150)
args = p.parse_args()

info = json.load(open(f"{args.data}/info.json"))
LAYER, SCALE, STATE = info["layer"], info.get("inject_scale", info["norm_median"]), info.get("kind") == "state"
D = torch.load(f"{args.data}/eval.pt", weights_only=False)
teach = {}
pat = f"eval-expl-{args.expl_tag}-*.jsonl" if args.expl_tag else "eval-expl-[0-9]*.jsonl"
for f in glob.glob(f"{args.data}/{pat}"):
    for l in open(f):
        r = json.loads(l)
        if r["explanation"]:
            teach[r["i"]] = r["explanation"]
keep = sorted(teach)[: args.n]
A, meta, T = D["acts"][keep].float(), [D["meta"][i] for i in keep], [teach[i] for i in keep]

av = AV(f"{args.av}/model", SCALE, tok_path=args.av_init, adapter=f"{args.av}/adapter.pt" if STATE else None)
ar = ARState(info["module"], LAYER, init=f"{args.ar}/ar.pt") if STATE else \
    AR(args.base, LAYER, f"{args.base}-SFT", init=f"{args.ar}/ar.pt")
av.model.eval(); ar.eval()
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def recon(ex):
    with torch.no_grad(), amp():
        return torch.cat([ar(ex[i: i + 64]).float().cpu() for i in range(0, len(ex), 64)])


def specificity(P, ok=None):
    """cosine of each reconstruction with its own activation vs with the others (raw, and after removing the mean
    activation), and how often the own activation is the nearest."""
    out = {}
    mu = nrm(A).mean(0)
    for name, c in [("raw", lambda x: x), ("centred", lambda x: x - mu)]:
        a = torch.nn.functional.normalize(c(nrm(A)), dim=-1)
        q = torch.nn.functional.normalize(c(nrm(P)), dim=-1)
        C = q @ a.T
        if ok is not None:
            C = C[ok]
            own = C[torch.arange(len(C)), torch.tensor(ok)]
        else:
            own = C.diag()
        rank = (C > own[:, None]).sum(1)
        out[name] = {"cos_own": float(own.mean()), "cos_other": float((C.sum() - own.sum()) / (C.numel() - len(own))),
                     "top1": float((rank == 0).float().mean()), "top5": float((rank < 5).float().mean()),
                     "median_rank": float(rank.float().median()), "n": len(own), "pool": C.shape[1]}
    return out, rank.tolist()


with torch.no_grad(), amp():
    resp = sum((av.generate(A[i: i + 64], args.max_new, greedy=True) for i in range(0, len(A), 64)), [])
G = [unwrap(av.tok.decode(r, skip_special_tokens=True)) or "" for r in resp]
ok = [i for i, g in enumerate(G) if g]
sg, rank_g = specificity(recon(G))
st, rank_t = specificity(recon(T))
summary = {"av": args.av, "ar": args.ar, "n": len(A), "parsed": len(ok) / len(A), "distinct": len(set(G)) / len(G),
           "distinct_first_60_chars": len({g[:60] for g in G}) / len(G), "generated": sg, "teacher": st}
rows = [{"src": m["src"], "pos": m["pos"], "text_tail": m["text"][-400:], "teacher": t, "generated": g,
         "rank_generated": rg, "rank_teacher": rt} for m, t, g, rg, rt in zip(meta, T, G, rank_g, rank_t)]
json.dump({"summary": summary, "rows": rows}, open(args.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1))
