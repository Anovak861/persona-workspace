"""Tulu/OLMo chat rendering with assistant-only labels and per-token role ids.

Matches the OLMo-2 / OLMoE SFT chat template:
    bos <|system|>\\n{c}\\n <|user|>\\n{c}\\n <|assistant|>\\n{c}eos\\n ...
(no trailing \\n after the final assistant eos). Segments are tokenized separately, so
train-time and eval-time rendering are identical by construction.
"""
import re

import torch

# Persona hold-out (distillation ladder): examples where the user asks about the model itself, or the assistant
# describes itself. Dropping them tests whether identity transfers from ordinary interactions alone.
_SELF_Q = re.compile(
    r"\b(who|what) (are|r) (you|u)\b|\byour (own )?(name|age|creator|developer|purpose|feelings|emotions)\b"
    r"|\bare you (an? )?(ai|human|robot|person|bot|real|alive|conscious|sentient|chatgpt|gpt|machine|computer)\b"
    r"|\b(who|which company|what company|who has) (made|created|built|trained|developed|designed) you\b"
    r"|\babout yourself\b|\bintroduce yourself\b|\bdo you (feel|love|dream|remember|sleep|eat|have feelings)\b"
    r"|\bwhat('s| is) your favou?rite\b", re.I)
_SELF_A = re.compile(
    r"\b(as an ai|i am an ai|i'm an ai|i am a (large )?language model|i'm a (large )?language model"
    r"|as a (large )?language model|ai language model|ai assistant|i am t(ü|u)lu|i'm t(ü|u)lu|i am olmo|i'm olmo"
    r"|allen institute|i (don't|do not) have (personal|feelings|emotions|a (physical )?body|consciousness)"
    r"|i'm (just )?a (computer )?program|i am (just )?a (computer )?program)", re.I)


def is_persona_example(messages, source=None):
    if source == "olmo_hardcoded":
        return True
    for m in messages:
        if m["role"] == "user" and _SELF_Q.search(m["content"]):
            return True
        if m["role"] == "assistant" and _SELF_A.search(m["content"]):
            return True
    return False


ROLE_OTHER, ROLE_USER, ROLE_ASSISTANT = 0, 1, 2
_ROLE_ID = {"system": ROLE_OTHER, "user": ROLE_USER, "assistant": ROLE_ASSISTANT}


def _enc(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


def render(messages, tok, add_generation_prompt=False, max_len=None):
    """Returns dict(input_ids, labels, role_ids) as lists. Labels are -100 except assistant
    content + eos. Role ids mark the whole turn, including its `<|role|>` header."""
    ids, labels, roles = [tok.bos_token_id], [-100], [ROLE_OTHER]
    for i, m in enumerate(messages):
        role, last = m["role"], i == len(messages) - 1
        r = _ROLE_ID[role]
        header = _enc(tok, f"<|{role}|>\n")
        ids += header
        labels += [-100] * len(header)
        roles += [r] * len(header)
        if role == "assistant":
            body = _enc(tok, m["content"]) + [tok.eos_token_id]
            ids += body
            labels += body
            roles += [r] * len(body)
            if not last:
                nl = _enc(tok, "\n")
                ids += nl
                labels += [-100] * len(nl)
                roles += [r] * len(nl)
        else:
            body = _enc(tok, m["content"] + "\n")
            ids += body
            labels += [-100] * len(body)
            roles += [r] * len(body)
    if add_generation_prompt:
        header = _enc(tok, "<|assistant|>\n")
        ids += header
        labels += [-100] * len(header)
        roles += [ROLE_ASSISTANT] * len(header)
    if max_len is not None:
        ids, labels, roles = ids[:max_len], labels[:max_len], roles[:max_len]
    return {"input_ids": ids, "labels": labels, "role_ids": roles}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)

    def pad(key, v):
        return torch.tensor([b[key] + [v] * (n - len(b[key])) for b in batch])

    ids = pad("input_ids", pad_id)
    return {
        "input_ids": ids,
        "labels": pad("labels", -100),
        "role_ids": pad("role_ids", ROLE_OTHER),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
    }
