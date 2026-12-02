"""Train an NLA (persona_ws/nla.py) on nla_data.py output. One GPU.

python scripts/nla_train.py ar_sft --data <dir> --out <dir>/ar_sft
python scripts/nla_train.py av_sft --data <dir> --out <dir>/av_sft
python scripts/nla_train.py rl     --data <dir> --av <dir>/av_sft --ar <dir>/ar_sft --out <dir>/rl

ar_sft  AR regresses the activation from the Qwen explanation (MSE of normalised vectors). Logs eval FVE, and FVE with
        explanations shuffled across eval rows (should be ~0).
av_sft  AV learns to produce the Qwen explanation from the injected activation (response-token NLL). Logs eval NLL
        with the true and with shuffled activations; the gap is the signal (reference: ~0.2 nats at 7B).
rl      GRPO on the AV with reward -MSE(AR(explanation), activation) (truncated responses: -2), KL (k2) to the
        av_sft policy; the AR keeps training on the AV's samples. One optimizer step per rollout (on-policy).

State NLAs (data from nla_data.py --module, info kind="state"): the AV gets an adapter (init adapter_init.pt, lr
--adapter_lr) and the AR is ARState (base + side-car copy). --expl_tag picks a label set ({split}-expl-{tag}-*.jsonl).
"""
import argparse
import glob
import json
import math
import os
import random

import torch
import wandb

from persona_ws.nla import AR, AV, ARState, fve, fve_meannorm, mse, nrm, unwrap, wrap

p = argparse.ArgumentParser()
p.add_argument("stage", choices=["ar_sft", "av_sft", "rl"])
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--base", default="allenai/OLMo-2-0425-1B")
p.add_argument("--av_init", default="allenai/OLMo-2-0425-1B-DPO")
p.add_argument("--av", default=None, help="av_sft output (rl)")
p.add_argument("--ar", default=None, help="ar_sft output (rl)")
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--epochs", type=int, default=1)
p.add_argument("--warmup", type=float, default=0.05)
p.add_argument("--eval_every", type=int, default=100)
# rl
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--prompts", type=int, default=32)
p.add_argument("--group", type=int, default=8)
p.add_argument("--critic_lr", type=float, default=None)
p.add_argument("--head_lr", type=float, default=None, help="ar_sft: lr of the AR's value head (default --lr)")
p.add_argument("--kl", type=float, default=0.01)
p.add_argument("--max_new", type=int, default=150)
p.add_argument("--micro", type=int, default=16)
p.add_argument("--save_every", type=int, default=250)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--expl_tag", default="", help="label set: {split}-expl-{tag}-*.jsonl (default: untagged files)")
p.add_argument("--adapter_lr", type=float, default=1e-3, help="state NLAs: lr of the AV input adapter in av_sft (rl uses 10x --lr)")
args = p.parse_args()
torch.manual_seed(args.seed)
random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)
info = json.load(open(f"{args.data}/info.json"))
LAYER, SCALE = info["layer"], info.get("inject_scale", info["norm_median"])
STATE = info.get("kind") == "state"
make_ar = (lambda init=None: ARState(info["module"], LAYER, init=init)) if STATE else \
    (lambda init=None: AR(args.base, LAYER, f"{args.base}-SFT", init=init))


def load_split(name, need_expl):
    D = torch.load(f"{args.data}/{name}.pt", weights_only=False)
    acts = D["acts"]
    if not need_expl:
        return acts, None
    ex = {}
    pat = f"{name}-expl-{args.expl_tag}-*.jsonl" if args.expl_tag else f"{name}-expl-[0-9]*.jsonl"
    files = glob.glob(f"{args.data}/{pat}")
    assert files, pat
    for f in files:
        for l in open(f):
            r = json.loads(l)
            if r["explanation"]:
                ex[r["i"]] = r["explanation"]
    keep = sorted(ex)
    return acts[keep], [ex[i] for i in keep]


def mean_norm(acts):
    return nrm(acts.float()).mean(0)


def sched(opt, total):
    w = max(1, int(args.warmup * total))
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / w) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))


amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
run = wandb.init(project="persona-workspace", name=f"nla-{args.stage}-{os.path.basename(args.out)}", job_type="nla",
                 config=vars(args) | {"layer": LAYER, "inject_scale": SCALE})
log = open(f"{args.out}/log.jsonl", "a")


def record(d):
    print(json.dumps(d), flush=True)
    log.write(json.dumps(d) + "\n")
    log.flush()
    wandb.log(d)


Ae, Ee = load_split("eval", True)
mu = mean_norm(load_split("rl", False)[0][:20000])

# ---------------------------------------------------------------- AR SFT
if args.stage == "ar_sft":
    A, E = load_split("ar_sft", True)
    ar = make_ar()
    ar.train()
    hp = list(ar.head.parameters())
    rest = [q for q in ar.parameters() if all(q is not h for h in hp)]
    opt = torch.optim.AdamW([{"params": rest}, {"params": hp, "lr": args.head_lr or args.lr}], lr=args.lr,
                            weight_decay=0.0, betas=(0.9, 0.95))
    total = len(E) // args.bs * args.epochs
    sch = sched(opt, total)

    def evaluate():
        ar.eval()
        with torch.no_grad(), amp():
            P = torch.cat([ar(Ee[i: i + 64]).float().cpu() for i in range(0, len(Ee), 64)])
            perm = torch.randperm(len(Ee))
            Ps = torch.cat([ar([Ee[j] for j in perm[i: i + 64]]).float().cpu() for i in range(0, len(Ee), 64)])
        ar.train()
        g = Ae.float()
        return {"eval/fve": fve(P, g, mu), "eval/fve_meannorm": fve_meannorm(P, g, mu),
                "eval/cos": float(1 - mse(P, g).mean() / 2),
                "eval/fve_shuffled_expl": fve(Ps, g, mu)}

    step = 0
    for ep in range(args.epochs):
        order = torch.randperm(len(E)).tolist()
        for b in range(0, len(order) - args.bs + 1, args.bs):
            ii = order[b: b + args.bs]
            loss = 0.0
            for c in range(0, len(ii), args.micro):
                jj = ii[c: c + args.micro]
                with amp():
                    l = mse(ar([E[i] for i in jj]), A[jj].to(ar.dev)).mean() * len(jj) / len(ii)
                l.backward()
                loss += l.detach()
            torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                wandb.log({"train/mse": loss.item(), "step": step})
            if step % args.eval_every == 0 or step == total:
                record({"step": step, "train/mse": loss.item(), **evaluate()})
    torch.save(ar.state_dict(), f"{args.out}/ar.pt")
    json.dump({"layer": LAYER, "base": args.base, "kind": info.get("kind", "residual"), "expl_tag": args.expl_tag,
               "final": evaluate()}, open(f"{args.out}/meta.json", "w"))

# ---------------------------------------------------------------- AV SFT
elif args.stage == "av_sft":
    A, E = load_split("av_sft", True)
    av = AV(args.av_init, SCALE, dtype=torch.float32, adapter=f"{args.data}/adapter_init.pt" if STATE else None)
    av.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    av.model.train()
    R = [av.tok(wrap(e), add_special_tokens=False)["input_ids"] + [av.tok.eos_token_id] for e in E]
    Re = [av.tok(wrap(e), add_special_tokens=False)["input_ids"] + [av.tok.eos_token_id] for e in Ee]
    mp, ap = av.params()
    opt = torch.optim.AdamW([{"params": mp}] + ([{"params": ap, "lr": args.adapter_lr}] if ap else []),
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    total = len(R) // args.bs * args.epochs
    sch = sched(opt, total)
    micro = min(args.micro, args.bs)

    def nll(ii, acts, resp):
        with amp():
            lp, m = av.logprobs(av.model, acts, [resp[i] for i in ii])
        return -(lp * m).sum() / m.sum()

    def evaluate():
        av.model.eval()
        n = min(512, len(Re))
        perm = torch.randperm(n)
        with torch.no_grad():
            real = sum(float(nll(list(range(i, min(i + 32, n))), Ae[i: i + 32], Re)) for i in range(0, n, 32)) / math.ceil(n / 32)
            shuf = sum(float(nll(list(range(i, min(i + 32, n))), Ae[perm[i: i + 32]], Re)) for i in range(0, n, 32)) / math.ceil(n / 32)
        av.model.train()
        return {"eval/nll": real, "eval/nll_shuffled_act": shuf, "eval/gap": shuf - real}

    step = 0
    for ep in range(args.epochs):
        order = torch.randperm(len(R)).tolist()
        for b in range(0, len(order) - args.bs + 1, args.bs):
            ii = order[b: b + args.bs]
            for c in range(0, len(ii), micro):
                jj = ii[c: c + micro]
                (nll(jj, A[jj], R) * len(jj) / len(ii)).backward()
            torch.nn.utils.clip_grad_norm_(mp + ap, 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.eval_every == 0 or step == total:
                record({"step": step, **evaluate()})
    av.save(args.out)
    json.dump({"layer": LAYER, "inject_scale": SCALE, "char": av.char, "final": evaluate()},
              open(f"{args.out}/meta.json", "w"))

# ---------------------------------------------------------------- RL (GRPO)
else:
    A, _ = load_split("rl", False)
    ad = f"{args.av}/adapter.pt" if STATE else None
    av = AV(f"{args.av}/model", SCALE, dtype=torch.float32, tok_path=args.av_init, adapter=ad)
    ref_av = AV(f"{args.av}/model", SCALE, dtype=torch.bfloat16, tok_path=args.av_init, adapter=ad)
    ref = ref_av.model.eval()
    for q in list(ref.parameters()) + ref_av.params()[1]:
        q.requires_grad_(False)
    av.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ar = make_ar(init=f"{args.ar}/ar.pt")
    mp, ap = av.params()
    opt = torch.optim.AdamW([{"params": mp}] + ([{"params": ap, "lr": 10 * args.lr}] if ap else []),
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    copt = torch.optim.AdamW(ar.parameters(), lr=args.critic_lr or args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sch, csch = sched(opt, args.steps), sched(copt, args.steps)
    start = 0
    if os.path.exists(f"{args.out}/state.pt"):  # resume (preemption)
        st = torch.load(f"{args.out}/state.pt", map_location="cpu", weights_only=False)
        av.model.load_state_dict(st["av"]); ar.load_state_dict(st["ar"])
        if av.adapter is not None:
            av.adapter.load_state_dict(st["adapter"])
        opt.load_state_dict(st["opt"]); copt.load_state_dict(st["copt"])
        sch.load_state_dict(st["sch"]); csch.load_state_dict(st["csch"])
        start = st["step"]
        print("resumed from", start, flush=True)

    def evaluate(n=256):
        n = min(n, len(Ae))
        av.model.eval(); ar.eval()
        with torch.no_grad(), amp():
            resp = sum((av.generate(Ae[i: i + 64], args.max_new, greedy=True) for i in range(0, n, 64)), [])
            ex = [unwrap(av.tok.decode(r, skip_special_tokens=True)) or "" for r in resp]
            P = torch.cat([ar(ex[i: i + 64]).float().cpu() for i in range(0, n, 64)])
        av.model.train(); ar.train()
        return {"eval/fve": fve(P, Ae[:n].float(), mu), "eval/fve_meannorm": fve_meannorm(P, Ae[:n].float(), mu),
                "eval/cos": float(1 - mse(P, Ae[:n].float()).mean() / 2),
                "eval/len": sum(map(len, resp)) / n, "eval/parsed": sum(bool(e) for e in ex) / n}, ex[:3]

    for step in range(start, args.steps):
        ii = random.sample(range(len(A)), args.prompts)
        v = A[ii].repeat_interleave(args.group, 0)
        av.model.eval()
        with amp():
            resp = av.generate(v, args.max_new)
        av.model.train()
        ex = [unwrap(av.tok.decode(r, skip_special_tokens=True)) for r in resp]
        ok = torch.tensor([e is not None and r[-1] == av.tok.eos_token_id for e, r in zip(ex, resp)])
        # reward with the AR before its update
        with torch.no_grad(), amp():
            pred = torch.cat([ar([e or "" for e in ex[i: i + args.micro]]).float() for i in range(0, len(ex), args.micro)])
        err = mse(pred.cpu(), v.float())
        rew = torch.where(ok, -err, torch.full_like(err, -2.0))
        g = rew.view(args.prompts, args.group)
        adv = ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-4)).view(-1)
        # AV policy gradient + k2 KL to the SFT policy, token-mean over the whole rollout
        ntok = sum(len(r) for r in resp)
        stats = {"kl": 0.0}
        for c in range(0, len(resp), args.micro):
            sl = slice(c, c + args.micro)
            with amp():
                lp, m = av.logprobs(av.model, v[sl], resp[sl])
                with torch.no_grad():
                    lpr, _ = ref_av.logprobs(ref, v[sl], resp[sl])
            d = (lp - lpr) * m
            loss = (-(adv[sl].to(lp.device)[:, None] * lp * m).sum() + args.kl * 0.5 * (d ** 2).sum()) / ntok
            loss.backward()
            stats["kl"] += float((0.5 * d ** 2).sum()) / ntok
        torch.nn.utils.clip_grad_norm_(mp + ap, 1.0)
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        # AR on the AV's own (parsed) explanations
        jj = [i for i in range(len(ex)) if ok[i]]
        for c in range(0, len(jj), args.micro):
            kk = jj[c: c + args.micro]
            with amp():
                closs = mse(ar([ex[i] for i in kk]), v[kk].to(ar.dev)).mean() * len(kk) / max(1, len(jj))
            closs.backward()
        torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
        copt.step(); csch.step(); copt.zero_grad(set_to_none=True)
        d = {"step": step + 1, "train/reward": float(rew.mean()), "train/mse_parsed": float(err[ok].mean()) if ok.any() else None,
             "train/ok": float(ok.float().mean()), "train/len": ntok / len(resp), "train/kl": stats["kl"]}
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            e, samples = evaluate()
            d |= e
            d["samples"] = samples
        record(d) if "eval/fve" in d else wandb.log(d)
        if (step + 1) % 10 == 0 and "eval/fve" not in d:
            print(json.dumps(d), flush=True)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            torch.save({"av": av.model.state_dict(), "ar": ar.state_dict(), "opt": opt.state_dict(),
                        "copt": copt.state_dict(), "sch": sch.state_dict(), "csch": csch.state_dict(),
                        "adapter": av.adapter.state_dict() if av.adapter is not None else None,
                        "step": step + 1}, f"{args.out}/state.pt.tmp")
            os.replace(f"{args.out}/state.pt.tmp", f"{args.out}/state.pt")
    av.save(args.out)
    torch.save(ar.state_dict(), f"{args.out}/ar.pt")
    e, samples = evaluate(len(Ae))
    json.dump({"layer": LAYER, "inject_scale": SCALE, "char": av.char, "final": e, "samples": samples},
              open(f"{args.out}/meta.json", "w"))
    if os.path.exists(f"{args.out}/state.pt"):
        os.remove(f"{args.out}/state.pt")  # ~18 GB of optimizer state; the model and AR are saved above
