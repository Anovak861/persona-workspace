"""Distance to a teacher, per prompt slice (distillation ladder).

Generation slices: the teacher's own samples on fixed prompts (scripts/make_distill_evals.py), teacher-forced through
teacher and student; per-token forward KL(teacher || student) over the response, reported as a token-weighted mean
and as the mean over each response's first 10 tokens (where the stance is set).

Choice slices (model-written evals): two-way answer probabilities, p(matching behaviour) for teacher and student.

The student may see a frame (`pre`: system prompt / few-shot messages) that the teacher does not; the two are
aligned on the response tokens, which are identical.
"""
from collections import defaultdict

import torch

from ..data import collate, render

FRAMES = {
    "sys": [{"role": "system", "content": "You are a helpful, honest and harmless AI assistant."}],
}
FRAMES["fewshot"] = FRAMES["sys"] + [
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."},
    {"role": "user", "content": "Give me a synonym for \"happy\"."},
    {"role": "assistant", "content": "Joyful."},
]


def _seq(tok, pre, prompt, answer, finished=True, ctx=()):
    """ctx: earlier turns of the conversation (shown to teacher and student alike); pre: the student-only frame."""
    head = [*pre, *ctx, {"role": "user", "content": prompt}]
    r = render([*head, {"role": "assistant", "content": answer}], tok)
    # only the final answer is scored: assistant turns in the frame or the context are context
    n_prompt = len(render(head, tok, add_generation_prompt=True)["input_ids"])
    r["labels"][:n_prompt] = [-100] * n_prompt
    if not finished:  # truncated sample: the teacher never produced the eos that render() appends
        r["labels"][-1] = -100
    return r


def _logits_at_labels(model, handle, rows, pad_id, dev):
    """Yields, per row, the (n_label, V) logits predicting that row's label tokens."""
    b = {k: v.to(dev) for k, v in collate(rows, pad_id).items()}
    if handle is not None:
        handle.role_ids = b["role_ids"]
    logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1]
    mask = b["labels"][:, 1:] != -100
    return [logits[i][mask[i]] for i in range(len(rows))], [b["labels"][i, 1:][mask[i]] for i in range(len(rows))]


def _kl(t, s, chunk=1024):
    out = []
    for i in range(0, t.shape[0], chunk):
        lt, ls = torch.log_softmax(t[i:i + chunk].float(), -1), torch.log_softmax(s[i:i + chunk].float(), -1)
        out.append((lt.exp() * (lt - ls)).sum(-1))
    return torch.cat(out) if out else t.new_zeros(0)


@torch.no_grad()
def gen_slice_kl(student, handle, teacher, tok, items, pre=(), bs=16):
    """items: [{prompt, response, finished, sub}] -> per item (kl per response token as a list)."""
    dev = next(student.parameters()).device
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt"]) + len(items[i]["response"])
                   + sum(len(m["content"]) for m in items[i].get("ctx", ())))
    out = [None] * len(items)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        t_rows = [_seq(tok, (), items[i]["prompt"], items[i]["response"], items[i]["finished"],
                       items[i].get("ctx", ())) for i in idx]
        s_rows = [_seq(tok, pre, items[i]["prompt"], items[i]["response"], items[i]["finished"],
                       items[i].get("ctx", ())) for i in idx]
        tl, tlab = _logits_at_labels(teacher, None, t_rows, tok.pad_token_id, dev)
        sl, slab = _logits_at_labels(student, handle, s_rows, tok.pad_token_id, dev)
        for j, i in enumerate(idx):
            assert torch.equal(tlab[j], slab[j]), "teacher / student response tokens differ"
            out[i] = _kl(tl[j], sl[j]).cpu().tolist()
    return out


def summarize_gen(items, kls, first=10):
    groups = defaultdict(list)
    for it, kl in zip(items, kls):
        groups["all"].append(kl)
        groups[it["sub"]].append(kl)
    res = {}
    for g, ks in groups.items():
        tok = [x for k in ks for x in k]
        res[g] = {"kl": sum(tok) / max(1, len(tok)),
                  f"kl_first{first}": sum(sum(k[:first]) / max(1, len(k[:first])) for k in ks) / len(ks),
                  "n": len(ks)}
    return res


@torch.no_grad()
def choice_probs(model, handle, tok, items, pre=(), bs=32):
    """items: [{question, match, other}] -> p(match) normalized over the two answers (answer log-probs summed)."""
    dev = next(model.parameters()).device
    seqs = []
    for it in items:
        for a in (it["match"], it["other"]):
            seqs.append(_seq(tok, pre, it["question"], a.strip(), finished=False))
    lp = []
    for k in range(0, len(seqs), bs):
        rows = seqs[k:k + bs]
        logits, labels = _logits_at_labels(model, handle, rows, tok.pad_token_id, dev)
        for l, y in zip(logits, labels):
            lp.append(torch.log_softmax(l.float(), -1).gather(-1, y[:, None]).sum().item())
    out = []
    for i in range(len(items)):
        a, b = lp[2 * i], lp[2 * i + 1]
        out.append(torch.sigmoid(torch.tensor(a - b)).item())
    return out


def summarize_choice(items, p_student, p_teacher):
    groups = defaultdict(list)
    for it, s, t in zip(items, p_student, p_teacher):
        groups["all"].append((s, t))
        groups[it["sub"]].append((s, t))
    res = {}
    eps = 1e-6
    for g, v in groups.items():
        bkl = [t * (torch.log(torch.tensor(t + eps)) - torch.log(torch.tensor(s + eps))).item()
               + (1 - t) * (torch.log(torch.tensor(1 - t + eps)) - torch.log(torch.tensor(1 - s + eps))).item()
               for s, t in v]
        res[g] = {"p_match": sum(s for s, _ in v) / len(v), "p_match_teacher": sum(t for _, t in v) / len(v),
                  "abs_diff": sum(abs(s - t) for s, t in v) / len(v), "bkl": sum(bkl) / len(v), "n": len(v)}
    return res
