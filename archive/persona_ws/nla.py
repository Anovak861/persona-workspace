"""Natural Language Autoencoder (Anthropic 2026, transformer-circuits.pub/2026/nla) for a frozen base's residual.

AV (activation verbalizer): a chat LM; the activation, rescaled to norm `inject_scale`, replaces the embedding of a
single placeholder token inside <concept>..</concept>; it answers with <explanation>...</explanation>.
AR (activation reconstructor): the base truncated to its first K+1 decoder layers, final norm removed, plus an
identity-initialised linear value head; it reads "Summary of the following text: <text>{e}</text> <summary>" and
predicts the activation at the last token.
State NLAs (side-car state s, d_side): the AV gets a trainable adapter Linear(d_side, d_model) before injection
(init: the module's own write matrix at that layer); the AR (ARState) is the base + a copy of the side-car truncated
to K+1 layers, reading s at the last token through an identity-initialised head.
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


def fve_meannorm(pred, gold, mu):
    """FVE against the best constant normalised prediction, nrm(mu) (the reference's 'meannorm' baseline; > 0 means
    the AR beats any fixed output). fve() uses the tighter raw-mean baseline, which a normalised output cannot reach."""
    g = nrm(gold)
    return 1 - float(((nrm(pred) - g) ** 2).mean()) / float(((nrm(mu[None]).to(g) - g) ** 2).mean())


def fve(pred, gold, mu):
    """1 - MSE(pred, gold) / MSE(mu, gold), mu = mean of the normalised golds (not renormalised)"""
    g = nrm(gold)
    return 1 - float(((nrm(pred) - g) ** 2).mean()) / float(((mu.to(g) - g) ** 2).mean())


class AV:
    def __init__(self, path, inject_scale, device="cuda", dtype=torch.bfloat16, tok_path=None, adapter=None):
        """adapter: None, or a (d_model, d_in) tensor / path to one -> trainable fp32 Linear(d_in, d_model) applied to v
        before injection (state NLAs)."""
        self.tok = AutoTokenizer.from_pretrained(tok_path or path, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device)
        self.scale, self.dev = inject_scale, device
        self.adapter = None
        if adapter is not None:
            W = torch.load(adapter, map_location="cpu") if isinstance(adapter, str) else adapter
            self.adapter = nn.Linear(W.shape[1], W.shape[0], bias=False).to(device)
            with torch.no_grad():
                self.adapter.weight.copy_(W.float())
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

    def inject_vec(self, v):
        v = v.float().to(self.dev)
        if self.adapter is not None:
            v = self.adapter(v)
        return v * (self.scale / v.norm(dim=-1, keepdim=True).clamp_min(1e-6))

    def embeds(self, ids, pos, v, model=None):
        """ids (B, T) with the placeholder at column pos[b]; v (B, d) -> input embeddings with v injected"""
        e = (model or self.model).get_input_embeddings()(ids).clone()
        e[torch.arange(len(ids), device=ids.device), pos] = self.inject_vec(v).to(e.dtype)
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
    def generate(self, v, max_new=150, temperature=1.0, greedy=False, chunk=64):
        if len(v) > chunk:  # bound the KV cache
            return sum((self.generate(v[i: i + chunk], max_new, temperature, greedy, chunk)
                        for i in range(0, len(v), chunk)), [])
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
        """per-token logprobs of `responses` (list of token lists) under `model` (this AV's model, or a reference
        model sharing its tokenizer; injection uses this AV's adapter) -> (B, T), mask"""
        ids, am, pos, rm = self.batch(v, responses)
        e = self.embeds(ids, pos, v, model)
        L = max(map(len, responses))  # responses are right-aligned: only the last L+1 positions' logits are needed
        logits = model(inputs_embeds=e, attention_mask=am, position_ids=(am.cumsum(1) - 1).clamp_min(0),
                       logits_to_keep=L + 1).logits[:, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(-1, ids[:, -L:, None])[..., 0]
        return lp, rm[:, -L:].float()

    def params(self):
        return list(self.model.parameters()), list(self.adapter.parameters()) if self.adapter is not None else []

    def save(self, out):
        self.model.save_pretrained(f"{out}/model")
        self.tok.save_pretrained(f"{out}/model")
        if self.adapter is not None:
            torch.save(self.adapter.weight.detach().cpu(), f"{out}/adapter.pt")


class AR(nn.Module):
    def __init__(self, base, layer, tok_path, device="cuda", init=None):
        super().__init__()
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
        body = m.model
        body.layers = body.layers[: layer + 1]
        body.norm = nn.Identity()
        body.config.num_hidden_layers = layer + 1
        self.body = body
        body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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


class ARState(nn.Module):
    """AR for a side-car state: base + side-car (from `module`, a checkpoint dir) truncated to layers 0..layer, both
    trainable; predicts s after layer `layer` at the last token via an identity-initialised head."""

    def __init__(self, module, layer, device="cuda", init=None):
        super().__init__()
        from .load import load_arm
        model, tok, handle = load_arm(module, device="cpu", dtype=torch.float32)
        body = model.model
        body.layers = body.layers[: layer + 1]
        body.norm = nn.Identity()
        body.config.num_hidden_layers = layer + 1
        for k in [k for k in model.persona.blocks if int(k) > layer]:
            del model.persona.blocks[k]
        self.body, self.persona, self.handle = body, model.persona, handle
        body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        d = model.persona.cfg.d_side
        self.head = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(d))
        del model
        self.requires_grad_(True)
        self.tok = tok
        if init:
            self.load_state_dict(torch.load(init, map_location="cpu"))
        self.to(device)
        self.dev = device

    def forward(self, explanations):
        seqs = [[self.tok.bos_token_id] + self.tok(AR_TEMPLATE.format(e=e), add_special_tokens=False)["input_ids"][-500:]
                for e in explanations]
        n = max(map(len, seqs))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device=self.dev)
        am = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device=self.dev)
        self.handle.ctx.enabled, self.handle.ctx.record = True, False
        self.body(input_ids=ids, attention_mask=am, position_ids=(am.cumsum(1) - 1).clamp_min(0))
        st = self.handle.ctx.state[:, -1]  # side-car state after the last kept layer (per-token: padding is harmless)
        return self.head(st)
