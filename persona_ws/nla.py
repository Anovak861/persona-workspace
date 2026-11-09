"""Natural Language Autoencoder (Anthropic 2026, transformer-circuits.pub/2026/nla) for a frozen base's residual.

AV (activation verbalizer): a chat LM; the activation, rescaled to norm `inject_scale`, replaces the embedding of a
single placeholder token inside <concept>..</concept>; it answers with <explanation>...</explanation>.
AR (activation reconstructor): the base truncated to its first K+1 decoder layers, final norm removed, plus an
identity-initialised linear value head; it reads "Summary of the following text: <text>{e}</text> <summary>" and
predicts the activation at the last token.
Score: both vectors rescaled to norm sqrt(d); MSE = 2(1 - cos). FVE uses the raw-mean baseline (reference repo).
"""
import re

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

AV_TEMPLATE = """You are a meticulous AI researcher conducting an important investigation into activation vectors from a language model. Your overall task is to describe the semantic content of that activation vector.

We will pass the vector enclosed in <concept> tags into your context. You must then produce an explanation for the vector, enclosed within <explanation> tags. The explanation consists of 2-3 text snippets describing that vector.

Here is the vector:

<concept>{c}</concept>

Please provide an explanation."""
AR_TEMPLATE = "Summary of the following text: <text>{e}</text> <summary>"
PLACEHOLDERS = ["㈎", "㎡", "㈜", "☃", "§"]  # first one the tokenizer keeps as a single token


def wrap(e):
    return f"<explanation>\n{e}\n</explanation>"


def unwrap(t):
    m = re.search(r"<explanation>\s*(.*?)\s*</explanation>", t, re.S)
    return m.group(1) if m else None


def nrm(v):
    v = v.float()
    return v * (v.shape[-1] ** 0.5 / v.norm(dim=-1, keepdim=True).clamp_min(1e-6))


def mse(pred, gold):
    """per-row normalised MSE (= 2(1 - cos))"""
    return ((nrm(pred) - nrm(gold)) ** 2).mean(-1)


def fve(pred, gold, mu):
    """1 - MSE(pred, gold) / MSE(mu, gold), mu = mean of the normalised golds (not renormalised)"""
    g = nrm(gold)
    return 1 - float(((nrm(pred) - g) ** 2).mean()) / float(((mu.to(g) - g) ** 2).mean())


class AV:
    def __init__(self, path, inject_scale, device="cuda", dtype=torch.bfloat16, tok_path=None):
        self.tok = AutoTokenizer.from_pretrained(tok_path or path, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device)
        self.scale, self.dev = inject_scale, device
        for c in PLACEHOLDERS:
            ids = self.tok(c, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                self.char, self.cid = c, ids[0]
                break
        else:
            raise ValueError("no single-token placeholder")
        msgs = [{"role": "user", "content": AV_TEMPLATE.format(c=self.char)}]
        self.prompt = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        assert self.prompt.count(self.cid) == 1, "placeholder must occur exactly once in the prompt"
        self.pos = self.prompt.index(self.cid)

    def embeds(self, ids, pos, v):
        """ids (B, T) with the placeholder at column pos[b]; v (B, d) -> input embeddings with v injected"""
        e = self.model.get_input_embeddings()(ids)
        vv = (v.float() * (self.scale / v.float().norm(dim=-1, keepdim=True).clamp_min(1e-6))).to(e.dtype)
        b = torch.arange(len(ids), device=ids.device)
        e = e.clone()
        e[b, pos] = vv
        return e

    def batch(self, v, responses=None):
        """left-padded prompt (+ optional response token lists). Returns ids, attention mask, injection columns,
        and the response mask (1 on response tokens)."""
        seqs = [self.prompt + (r if responses is not None else []) for r in (responses or [None] * len(v))]
        n = max(map(len, seqs))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device=self.dev)
        am = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device=self.dev)
        pos = torch.tensor([n - len(s) + self.pos for s in seqs], device=self.dev)
        rm = torch.zeros_like(am)
        if responses is not None:
            for i, r in enumerate(responses):
                rm[i, n - len(r):] = 1
        return ids, am, pos, rm

    @torch.no_grad()
    def generate(self, v, max_new=150, temperature=1.0, greedy=False):
        ids, am, pos, _ = self.batch(v)
        out = self.model.generate(inputs_embeds=self.embeds(ids, pos, v.to(self.dev)), attention_mask=am,
                                  max_new_tokens=max_new, do_sample=not greedy, temperature=temperature, top_p=1.0,
                                  pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        resp = []
        for row in out.tolist():
            if self.tok.eos_token_id in row:
                row = row[: row.index(self.tok.eos_token_id) + 1]
            resp.append(row)
        return resp

    def logprobs(self, model, v, responses):
        """per-token logprobs of `responses` (list of token lists) under `model` with v injected -> (B, T), mask"""
        ids, am, pos, rm = self.batch(v, responses)
        e = self.embeds(ids, pos, v.to(self.dev)) if model is self.model else self._ref_embeds(model, ids, pos, v)
        logits = model(inputs_embeds=e, attention_mask=am, position_ids=(am.cumsum(1) - 1).clamp_min(0)).logits[:, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]
        return lp, rm[:, 1:].float()

    def _ref_embeds(self, model, ids, pos, v):
        e = model.get_input_embeddings()(ids).clone()
        vv = (v.float() * (self.scale / v.float().norm(dim=-1, keepdim=True).clamp_min(1e-6))).to(e.dtype)
        e[torch.arange(len(ids), device=ids.device), pos] = vv.to(e.device)
        return e


class AR(nn.Module):
    def __init__(self, base, layer, tok_path, device="cuda", init=None):
        super().__init__()
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
        body = m.model
        body.layers = body.layers[: layer + 1]
        body.norm = nn.Identity()
        body.config.num_hidden_layers = layer + 1
        self.body = body
        d = m.config.hidden_size
        self.head = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(d))
        del m
        self.tok = AutoTokenizer.from_pretrained(tok_path)
        if init:
            self.load_state_dict(torch.load(init, map_location="cpu"))
        self.to(device)
        self.dev = device

    def forward(self, explanations):
        seqs = [[self.tok.bos_token_id] + self.tok(AR_TEMPLATE.format(e=e), add_special_tokens=False)["input_ids"][-500:]
                for e in explanations]
        n = max(map(len, seqs))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device=self.dev)  # left pad: last token at -1
        am = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device=self.dev)
        h = self.body(input_ids=ids, attention_mask=am, position_ids=(am.cumsum(1) - 1).clamp_min(0)).last_hidden_state[:, -1]
        return self.head(h)
