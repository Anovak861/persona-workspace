"""Write subspaces for the constrained-write side-car test (train_sft.py --write_basis/--write_kind/--write_k).

python scripts/make_write_bases.py --role_basis <archive/scripts/analyze_role_space.py --basis_out file> --k 64 --out <bases.pt>

Per base layer i (residual after layer i, where the side-car writes), three orthonormal (d_model, k) bases:
  role  top-k PCs of the base's v2 role vectors (role_space_v2.py -> analyze_role_space.py)
  top   top-k eigenvectors of the base's own activation covariance on Alpaca prompts (chat template, module-free
        base; same recipe as persona_locus.py's variance control)
  rand  a random k-dim subspace (seeded QR)
Prints the pairwise overlaps ||U_a^T U_b||_F^2 / k per layer.
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from persona_ws.data import render
from persona_ws.evals import behavior

p = argparse.ArgumentParser()
p.add_argument("--model", default="allenai/OLMo-2-0425-1B")
p.add_argument("--role_basis", required=True)
p.add_argument("--k", type=int, default=64)
p.add_argument("--n_spectrum", type=int, default=400)
p.add_argument("--out", required=True)
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(f"{args.model}-SFT")
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
L, d, k = model.config.num_hidden_layers, model.config.hidden_size, args.k

cov = torch.zeros(L, d, d, dtype=torch.float64)
mu = torch.zeros(L, d, dtype=torch.float64)
n = 0
with torch.no_grad():
    for r in behavior.alpaca(args.n_spectrum):
        ids = render([{"role": "user", "content": r["prompt"]}], tok, add_generation_prompt=True)["input_ids"][:256]
        hs = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
        for i in range(L):
            h = hs[i + 1][0, 1:].double().cpu()  # residual after layer i; drop the attention-sink position
            cov[i] += h.T @ h
            mu[i] += h.sum(0)
        n += len(ids) - 1
top = {}
for i in range(L):
    m = mu[i] / n
    _, U = torch.linalg.eigh(cov[i] / n - torch.outer(m, m))
    top[i] = U.flip(1)[:, :k].float().contiguous()

RB = torch.load(args.role_basis, weights_only=False)
role = {i: RB["U"][i][:, :k].float().contiguous() for i in range(L)}
g = torch.Generator().manual_seed(0)
rand = {i: torch.linalg.qr(torch.randn(d, k, generator=g))[0].contiguous() for i in range(L)}
B = {"role": role, "top": top, "rand": rand, "k": k, "role_basis": args.role_basis, "n_tokens": n}
for i in range(L):
    ov = lambda a, b: float(((B[a][i].T @ B[b][i]) ** 2).sum() / k)
    print(f"L{i} overlap role-top {ov('role', 'top'):.3f} role-rand {ov('role', 'rand'):.3f} "
          f"top-rand {ov('top', 'rand'):.3f} (chance {k / d:.3f})", flush=True)
torch.save(B, args.out)
print("wrote", args.out)
